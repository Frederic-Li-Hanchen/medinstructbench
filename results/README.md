# Released results

- `predictions/<run>.zip`: the outputs of each evaluated run on the 1,974 test clips, one file
  per clip (`<run>/sample_<id>_output.json`) in the format the scorer reads.
- `metrics/<run>.json`: the scorer's results for each run (default tokenization), with the
  per-clip scores.

Rebuild all result tables of the paper and the supplementary from the metric files:

```bash
python analysis/make_tables.py --output tables.tex
```

Re-score a run from its outputs:

```bash
unzip results/predictions/grpo_7b_av.zip -d /tmp/predictions
python eval/score.py --gt_dir data/medinstructbench/test --pred_dir /tmp/predictions/grpo_7b_av \
    --output grpo_7b_av.json
```

The result equals `metrics/grpo_7b_av.json` (apart from the recorded package versions).

Inspect outputs clip by clip with `analysis/view_samples.py` (HTML page with the ground truth and
predicted steps) or `analysis/plot_timelines.py` (vector figure of the ground truth and several
models' steps on a timeline, as in the qualitative examples of the supplementary):

```bash
python analysis/plot_timelines.py --clips 1823 1632 2351 \
    --rows Base=/tmp/predictions/base_7b_av SFT=/tmp/predictions/sft_7b_av \
           SFT+GRPO=/tmp/predictions/grpo_7b_av --output timelines.pdf
```

## Runs

| Run | Model | Input | Prompt | Paper |
| --- | --- | --- | --- | --- |
| `base_7b_av` | Qwen2.5-Omni-7B, zero-shot | A+V | ours | Table 2, F.1, D.3, D.4 |
| `base_7b_a` | Qwen2.5-Omni-7B, zero-shot | A | ours (audio) | F.1 |
| `base_7b_v` | Qwen2.5-Omni-7B, zero-shot | V | ours (video) | F.1 |
| `sft_7b_av` | Qwen2.5-Omni-7B, SFT | A+V | ours | Table 2, F.1, D.3, D.4 |
| `sft_7b_a` | Qwen2.5-Omni-7B, SFT | A | ours (audio) | F.1 |
| `sft_7b_v` | Qwen2.5-Omni-7B, SFT | V | ours (video) | F.1 |
| `grpo_7b_av` | Qwen2.5-Omni-7B, SFT + GRPO | A+V | ours | Table 2, F.1, D.3, D.4 |
| `grpo_7b_a` | Qwen2.5-Omni-7B, SFT + GRPO | A | ours (audio) | F.1 |
| `grpo_7b_v` | Qwen2.5-Omni-7B, SFT + GRPO | V | ours (video) | F.1 |
| `grpo_7b_av_iou-only` | Qwen2.5-Omni-7B, SFT + GRPO with the temporal reward only | A+V | ours | F.2 |
| `cascade_qwen2.5-7b` | WhisperX large-v3 + Qwen2.5-7B-Instruct | T | ours (transcript) | Table 2, D.3, D.4 |
| `cascade_qwen3-32b` | WhisperX large-v3 + Qwen3-32B | T | ours (transcript) | Table 2, D.3, D.4 |
| `trace` | TRACE, checkpoint trace-ft-youcook2 | V | native + question | Table 2, D.3, D.4 |
| `chronusomni` | ChronusOmni | A+V | native | Table 2, D.3, D.4 |
| `timechat-captioner` | TimeChat-Captioner-GRPO-7B | A+V | native | Table 2, D.3, D.4 |
| `medgrpo` | MedGRPO (uAI-NEXUS-MedVLM-1.0a-7B-RL) | V | ours | Table 2, D.3, D.4 |
| `base_3b_av` | Qwen2.5-Omni-3B, zero-shot | A+V | ours | Table 2 |
| `sft_3b_av` | Qwen2.5-Omni-3B, SFT | A+V | ours | Table 2 |
| `grpo_3b_av` | Qwen2.5-Omni-3B, SFT + GRPO | A+V | ours | Table 2 |

The metric files `trivial_single_step`, `trivial_uniform_k4` and `trivial_uniform_oracle` hold the
trivial baselines of Suppl. D.2 (one step per clip; 4 equal steps; as many equal steps as the
ground truth, all with a generic caption), built by `analysis/trivial_baselines.py`; they have no
prediction archive, since their boundaries are fractional seconds.

The 3B rows of Table 2 in the submitted paper were scored with the standard BERTScore tokenization
(`--tokenization standard`, see [`eval/README.md`](../eval/README.md)), the other rows with the
default one. The metric files here all use the default, so their 3B values differ from the
printed ones by up to 0.011 on IoU, BLEU-4, ROUGE-L and BERTScore; mIoU, J₁, J₃, Δ and Δa are
identical. Rescoring with `--tokenization standard` reproduces the printed 3B values.
