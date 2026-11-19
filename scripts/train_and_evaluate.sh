#!/bin/bash
# Full pipeline for one input modality: SFT -> merge -> GRPO -> merge -> inference -> scoring.
#
#   BASE_MODEL=<Qwen2.5-Omni-7B folder> bash scripts/train_and_evaluate.sh av
#
# Run from the repository root. Modalities: av, a, v. The paper used 3 GPUs per training with
# a batch of 15 (1 clip per GPU x 5 accumulation steps); with another GPU count, set GRAD_ACCUM
# so that NUM_GPUS x GRAD_ACCUM = 15. Each stage is skipped if its output already exists.
#
# Environment variables (defaults in brackets):
#   BASE_MODEL   base Qwen2.5-Omni-7B checkpoint (required)
#   NUM_GPUS     GPUs for training [3]          GRAD_ACCUM   accumulation steps [5]
#   RUNS         folder of checkpoints [runs]   OUTPUT       folder of predictions [output]
#   GRPO_CONFIG  GRPO config [training/configs/grpo_7b_<modality>.yaml]
#   NAME         name of the GRPO run [grpo_7b_<modality>]
set -euo pipefail

MOD="${1:?usage: BASE_MODEL=<path> bash scripts/train_and_evaluate.sh av|a|v}"
case "${MOD}" in av|a|v) ;; *) echo "modality must be av, a or v" >&2; exit 1 ;; esac
BASE_MODEL="${BASE_MODEL:?set BASE_MODEL to the Qwen2.5-Omni-7B checkpoint folder}"
NUM_GPUS="${NUM_GPUS:-3}"
GRAD_ACCUM="${GRAD_ACCUM:-5}"
RUNS="${RUNS:-runs}"
OUTPUT="${OUTPUT:-output}"
GRPO_CONFIG="${GRPO_CONFIG:-training/configs/grpo_7b_${MOD}.yaml}"
NAME="${NAME:-grpo_7b_${MOD}}"
SFT="${RUNS}/sft_7b_${MOD}"
GRPO="${RUNS}/${NAME}"
LAUNCH=(torchrun --nproc_per_node="${NUM_GPUS}")

if (( NUM_GPUS * GRAD_ACCUM != 15 )); then
    echo "Note: batch = ${NUM_GPUS} x ${GRAD_ACCUM} = $((NUM_GPUS * GRAD_ACCUM)) (paper: 15)." >&2
fi

step() { echo; echo "=== $1 ($(date '+%F %T'))"; }

step "SFT -> ${SFT}"
[[ -f "${SFT}/adapter_config.json" ]] || "${LAUNCH[@]}" training/sft/train.py \
    "training/configs/sft_7b_${MOD}.yaml" --model_name_or_path "${BASE_MODEL}" \
    --output_dir "${SFT}" --gradient_accumulation_steps "${GRAD_ACCUM}"

step "merge SFT -> ${SFT}_merged"
[[ -f "${SFT}_merged/config.json" ]] || python training/merge_lora.py \
    --adapter_path "${SFT}" --base_path "${BASE_MODEL}" --output_path "${SFT}_merged"

step "GRPO -> ${GRPO}"
[[ -f "${GRPO}/adapter_config.json" ]] || "${LAUNCH[@]}" training/grpo/train.py \
    "${GRPO_CONFIG}" --model_name_or_path "${SFT}_merged" \
    --output_dir "${GRPO}" --gradient_accumulation_steps "${GRAD_ACCUM}"

step "merge GRPO -> ${GRPO}_merged"
[[ -f "${GRPO}_merged/config.json" ]] || python training/merge_lora.py \
    --adapter_path "${GRPO}" --base_path "${SFT}_merged" --output_path "${GRPO}_merged"

for run in "sft_7b_${MOD}" "${NAME}"; do
    step "inference and scoring: ${run}"
    python inference/run_qwen25omni.py --model_path "${RUNS}/${run}_merged" --modality "${MOD}" \
        --gt_dir data/medinstructbench/test --video_dir data/videos --frames_dir data/frames \
        --output_dir "${OUTPUT}/${run}"
    python eval/score.py --gt_dir data/medinstructbench/test --pred_dir "${OUTPUT}/${run}" \
        --output "${OUTPUT}/${run}.json"
done
