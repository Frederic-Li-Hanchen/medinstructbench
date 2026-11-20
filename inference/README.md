# Inference with Qwen2.5-Omni

`run_qwen25omni.py` runs a Qwen2.5-Omni model on the test clips and writes one prediction per clip
in the format of the scorer.

```bash
python inference/run_qwen25omni.py --model_path <checkpoint> --modality av \
    --gt_dir data/medinstructbench/test --video_dir data/videos --frames_dir data/frames \
    --output_dir output/grpo_7b_av
python eval/score.py --gt_dir data/medinstructbench/test --pred_dir output/grpo_7b_av \
    --output grpo_7b_av.json
```

- `--model_path`: a full checkpoint, either the base model (zero-shot runs) or a fine-tuned model
  merged with its LoRA adapters ([`training/merge_lora.py`](../training/merge_lora.py)).
- `--modality`: `av` (audio and video), `a` (audio only) or `v` (video only). It selects the
  prompt variant of [`training/prompts.py`](../training/prompts.py) and the model inputs.
- `--frames_dir`: frames extracted at 0.2 fps with
  [`preprocessing/extract_frames.py`](../preprocessing/README.md). Clips without extracted
  frames are read from the video file at `--fps`.
- `--sample_ids`: run only some clips; existing outputs are kept unless `--overwrite` is given.

The paper's settings are the defaults:
- system and user prompt of `training/prompts.py`, with clip-relative bounds (`00:00` to the clip
  duration); the predicted timestamps are shifted back to video time after parsing;
- greedy decoding, repetition penalty 1.2, at most 2,048 new tokens;
- FlashAttention 2;
- inputs longer than 32,768 tokens are rejected (no test clip reaches this limit);
- clips longer than 300 s are rejected (the longest test clip is 298 s).

A clip that cannot be run gets a `sample_<id>_error.json` file, which the scorer ignores (the clip
scores 0). An answer that is not valid JSON is kept as raw text with a `structuring_error` field,
and also scores 0.

## Reproducibility

The outputs of the paper were generated on NVIDIA H100 GPUs. Greedy decoding is deterministic on a
given GPU and software setup, but small numerical differences between GPUs or library versions
can change the generated text. On an RTX 4090, 2 of 9 test outputs of the zero-shot 7B model were
identical to the released ones, 3 had the same step timings with different captions, and 4
differed more (other steps, or an unparsable answer). The
released outputs in [`results/predictions/`](../results/README.md) are the reference for the
paper's numbers.
