# Baselines

Wrappers that run the compared models zero-shot on the test clips and write predictions in the
format of the scorer. All baselines are scored with `eval/score.py`, like our models; their
outputs in the paper are in [`results/predictions/`](../results/README.md).

| Baseline | Input | Prompt (paper) | Wrapper | Environment | Paper's run |
| --- | --- | --- | --- | --- | --- |
| ASR + LLM cascade, Qwen2.5-7B-Instruct | transcript | ours (`v4`, transcript) | `cascade/` | `.venv-whisperx` (stage 1), main environment (stage 2) | RTX 4090 |
| ASR + LLM cascade, Qwen3-32B | transcript | ours (`v4`, transcript) | `cascade/` | same | H100 |
| TRACE `trace-ft-youcook2` | video | `native_question` | `trace/` | `.venv-trace` | RTX 4090 |
| ChronusOmni | audio + video | `native` | `chronus/` | `.venv-chronus` | RTX 4090 |
| TimeChat-Captioner-GRPO-7B | audio + video | `native` | `timechat_captioner/` | `.venv-timechatcap` | H100 |
| MedGRPO (uAI-NEXUS-MedVLM-1.0a-7B-RL) | video | ours (`v4`, video) | `medgrpo/` | `.venv-timechatcap` | RTX 4090 |

The zero-shot Qwen2.5-Omni models run with [`inference/run_qwen25omni.py`](../inference/README.md)
on the base checkpoint.

For each baseline with its own prompt format, the prompt was chosen on the same 100 random test
clips (`--max-samples 100 --subset-seed 0`) among `native` (the model's own instruction),
`native_question` (the question, then the native instruction) and `v4` (our prompt), by IoU. The
outputs of this selection are not part of the release; Suppl. Sec. E.4 reports it.

## 1. Original code (`third_party/`)

The wrappers import the authors' code from these clones, used without changes:

```bash
mkdir -p third_party && cd third_party
git clone https://github.com/gyxxyg/TRACE.git               && git -C TRACE checkout fba1e40
git clone https://github.com/YJCX330/Chronus.git            && git -C Chronus checkout f9730d2
git clone https://github.com/yaolinli/TimeChat-Captioner.git && git -C TimeChat-Captioner checkout 9014445
cd ..
```

Chronus has no licence file: it is used as an evaluation baseline only, and its code is not
redistributed here.

## 2. Python environments

Each baseline pins a different torch / transformers stack, so each has its own virtual environment
in the repository root. The exact package lists (`pip freeze`) are in [`envs/`](envs/); they include
the PyTorch wheel index and, where needed, the prebuilt flash-attn wheel.

| Environment | Python | Key versions |
| --- | --- | --- |
| `.venv-whisperx` | 3.11 | torch 2.8.0+cu128, whisperx 3.8.6 |
| `.venv-trace` | 3.11 | torch 2.1.2+cu121, transformers 4.40.1 |
| `.venv-chronus` | 3.10 | torch 2.3.0+cu118, flash-attn 2.6.0, transformers 4.49.0 |
| `.venv-timechatcap` | 3.11 | torch 2.8.0+cu128, flash-attn 2.8.3, transformers 4.57.1 |

```bash
python3 -m venv .venv-tools && .venv-tools/bin/pip install uv   # uv provides Python 3.10
UV=.venv-tools/bin/uv
$UV venv --python 3.11 .venv-whisperx    && $UV pip install --python .venv-whisperx/bin/python    -r baselines/envs/whisperx.txt
$UV venv --python 3.11 .venv-trace       && $UV pip install --python .venv-trace/bin/python       -r baselines/envs/trace.txt
$UV venv --python 3.10 .venv-chronus     && $UV pip install --python .venv-chronus/bin/python     -r baselines/envs/chronus.txt
$UV venv --python 3.11 .venv-timechatcap && $UV pip install --python .venv-timechatcap/bin/python -r baselines/envs/timechatcap.txt
```

- The flash-attn wheels are built for one Python / torch / CUDA combination: keep the versions
  above together.
- `.venv-chronus` uses `setuptools==59.5.0` (in its package list); uv creates environments
  without setuptools.
- If faster-whisper cannot find cuDNN (`libcudnn_ops.so.9`), add the environment's
  `site-packages/nvidia/cudnn/lib` and `site-packages/nvidia/cublas/lib` to `LD_LIBRARY_PATH`.
- Stage 2 of the cascade runs in the environment of the training and inference code
  ([`docker/Dockerfile`](../docker/Dockerfile)).

## 3. Model weights (`hf_weights/`)

The revisions used for the paper:

| Model | Hugging Face repository | Revision |
| --- | --- | --- |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Qwen3-32B | `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` |
| TRACE | `Yongxin-Guo/trace-ft-youcook2` | `cc37c15f8e1a1f974fb57270b2a7bff782f68bfd` |
| CLIP vision encoder of TRACE | `openai/clip-vit-large-patch14-336` | `ce19dc912ca5cd21c8a653c79e251e808ccabcd1` |
| ChronusOmni (includes its Whisper and BEATs encoders) | `mxxxxxxxxxxxxxxxxx/ChronusOmni` | `7ffb0916d49ae31d5d381d58dd7d0a40d6776d01` |
| TimeChat-Captioner | `yaolily/TimeChat-Captioner-GRPO-7B` | `46ca41be720031a2fd0959b4902147a71c22fc10` |
| MedGRPO | `UII-AI/uAI-NEXUS-MedVLM-1.0a-7B-RL` | `c312e33de794bd305977574286940d184d798581` |
| Qwen2.5-Omni-7B (zero-shot and fine-tuned models) | `Qwen/Qwen2.5-Omni-7B` | `ae9e1690543ffd5c0221dc27f79834d0294cba00` |

```bash
dl() { hf download "$1" --revision "$2" --local-dir "hf_weights/$3"; }
dl Yongxin-Guo/trace-ft-youcook2 cc37c15f8e1a1f974fb57270b2a7bff782f68bfd trace-ft-youcook2
# ... same for the other rows
```

WhisperX downloads Whisper large-v3 and its alignment model on first use.

## 4. Run

Common inputs: the test annotations in `data/medinstructbench/test`, the videos in `data/videos`
and, for the baselines reading videos with decord or torchvision (TRACE, ChronusOmni,
TimeChat-Captioner, MedGRPO), the H.264 copies made by `preprocessing/reencode_videos.py` in
`data/videos_h264` (these readers cannot decode AV1). All wrappers skip clips whose output exists
(`--overwrite` to redo them); smoke-test with `--max-samples 20` first.

```bash
# ASR + LLM cascade. Stage 1: transcribe every test video once (or unzip data/transcripts_whisperx.zip)
.venv-whisperx/bin/python baselines/cascade/transcribe_whisperx.py \
    --gt-dir data/medinstructbench/test --video-base-dir data/videos --output-dir data/transcripts_whisperx
# Stage 2: the LLM on the transcript of each clip (Qwen3-32B in bf16 needs an 80 GB GPU)
python baselines/cascade/run_cascade_inference.py --gt-dir data/medinstructbench/test \
    --transcripts-dir data/transcripts_whisperx --model-path hf_weights/Qwen2.5-7B-Instruct \
    --batch-size 8 --output-dir output/cascade_qwen2.5-7b

# TRACE (video)
.venv-trace/bin/python baselines/trace/run_trace_inference.py --gt-dir data/medinstructbench/test \
    --video-base-dir data/videos_h264 --model-path hf_weights/trace-ft-youcook2 \
    --vision-tower hf_weights/clip-vit-large-patch14-336 --prompt-variant native_question \
    --output-dir output/trace

# ChronusOmni (audio + video; peak 21.8 GB on the longest clips)
.venv-chronus/bin/python baselines/chronus/run_chronus_inference.py --gt-dir data/medinstructbench/test \
    --video-base-dir data/videos_h264 --model-path hf_weights/ChronusOmni --prompt-variant native \
    --output-dir output/chronusomni

# TimeChat-Captioner (audio + video; the longest clips need more than 24 GB)
.venv-timechatcap/bin/python baselines/timechat_captioner/run_timechat_captioner_inference.py \
    --gt-dir data/medinstructbench/test --video-base-dir data/videos_h264 \
    --model-path hf_weights/TimeChat-Captioner-GRPO-7B --prompt-variant native \
    --output-dir output/timechat-captioner

# MedGRPO (video; about 4 s per clip, 17 GB)
.venv-timechatcap/bin/python baselines/medgrpo/run_medgrpo_inference.py --gt-dir data/medinstructbench/test \
    --video-base-dir data/videos_h264 --model-path hf_weights/uAI-NEXUS-MedVLM-1.0a-7B-RL \
    --prompt-variant v4 --output-dir output/medgrpo

python eval/score.py --gt_dir data/medinstructbench/test --pred_dir output/trace --output trace.json
```

Notes:
- The paper's TimeChat-Captioner run used H100 GPUs with the training image and transformers
  4.57.1; its greedy outputs differ slightly in wording between software stacks, so run all clips
  in one environment.
- MedGRPO's `--reparse-only` rebuilds the steps from the saved raw outputs.
- Without a system slot under our control (TRACE, ChronusOmni), the system part of our prompt is
  prepended to the instruction; MedGRPO receives the user part only.
