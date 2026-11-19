# Training

Two stages per input modality, both with LoRA on Qwen2.5-Omni-7B:

1. **SFT** ([`sft/train.py`](sft/train.py)): the model learns to produce the ground-truth steps
   of MedInstruct10K (JSON, clip-relative timestamps). The adapter is then merged into the base
   model.
2. **GRPO** ([`grpo/train.py`](grpo/train.py), [`grpo/trainer.py`](grpo/trainer.py)): a new
   LoRA adapter on the merged SFT model, which is also the reference model of the KL term.
   The rewards are in [`rewards.py`](rewards.py): temporal IoU with a boundary penalty (weight
   0.7), caption similarity with ROUGE-L (0.2) and step count (0.1). Merged into the SFT model
   afterwards, it gives the evaluated model.

[`scripts/train_and_evaluate.sh`](../scripts/train_and_evaluate.sh) runs both stages, the merges,
inference and scoring for one modality:

```bash
BASE_MODEL=<Qwen2.5-Omni-7B folder> bash scripts/train_and_evaluate.sh av
```

Each stage can also be run on its own, as in the header of each config file:

```bash
torchrun --nproc_per_node=3 training/sft/train.py training/configs/sft_7b_av.yaml \
    --model_name_or_path <Qwen2.5-Omni-7B folder> --output_dir runs/sft_7b_av
python training/merge_lora.py --adapter_path runs/sft_7b_av \
    --base_path <Qwen2.5-Omni-7B folder> --output_path runs/sft_7b_av_merged
torchrun --nproc_per_node=3 training/grpo/train.py training/configs/grpo_7b_av.yaml \
    --model_name_or_path runs/sft_7b_av_merged --output_dir runs/grpo_7b_av
python training/merge_lora.py --adapter_path runs/grpo_7b_av \
    --base_path runs/sft_7b_av_merged --output_path runs/grpo_7b_av_merged
```

A YAML file given as first argument provides all arguments; arguments after it override them.
The scripts need the annotations, the videos in `data/videos/` and the frames extracted at
0.2 fps in `data/frames/` *(download and extraction scripts coming with the preprocessing)*.

## Configurations

| Config | Run | Supplementary |
| --- | --- | --- |
| `sft_7b_av.yaml`, `sft_7b_a.yaml`, `sft_7b_v.yaml` | SFT, input A+V, A, V | Table E.2 |
| `grpo_7b_av.yaml`, `grpo_7b_a.yaml`, `grpo_7b_v.yaml` | GRPO, input A+V, A, V | Table E.3 |
| `grpo_7b_av_iou-only.yaml` | GRPO A+V with the IoU reward only | Section F.2 |
| `zero2.json` | DeepSpeed ZeRO-2, gradient clipping 1.0 | |

The configs hold the arguments of the paper's runs. For the six SFT and GRPO runs, the parsed
arguments are identical to those of the original launch commands, except that the evaluation
during SFT is off (see below); the ablation differs from `grpo_7b_av.yaml` only in its reward
weights.

- **Hardware.** The paper's runs used 3 NVIDIA H100 GPUs (80 GB) per training, with 1 clip per
  GPU and 5 accumulation steps (batch 15). With another number of GPUs, keep
  GPUs × `gradient_accumulation_steps` = 15. Training times on 3 H100: SFT 14.8 h (A+V), 4.6 h
  (A), 11.4 h (V); GRPO 71.7 h (A+V), 59.9 h (A), 67.4 h (V).
- **Seed.** 42 for all runs. Results also depend on the GPUs and library versions.
- **Evaluation during SFT.** The paper's SFT runs logged a loss on held-out clips after each
  epoch. It does not affect training (no early stopping; the last checkpoint is used), so it is
  off in the configs.

## Notes on the data pipeline

- Clips whose ground truth ends up to 2 s after the end of the audio track (whole-second rounding
  in the annotations) are cut at the track end, together with their steps. Clips without usable
  audio are skipped for the inputs with audio.
- GRPO skips clips with a single ground-truth step (`min_gt_steps: 2`), clips longer than 300 s
  for A+V and V (`max_segment_duration`), and inputs longer than 12,288 tokens
  (`max_prompt_len`). SFT skips inputs longer than 32,768 tokens.
- With pre-extracted frames, the audio of A+V clips is given to the model as a separate input
  block. In SFT this block follows the prompt text; in GRPO and inference it precedes it, as in
  the paper's runs.
- Video files are only read when a clip has no extracted frames.
