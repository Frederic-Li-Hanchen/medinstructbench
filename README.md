# MedInstructBench

Code and data for **MedInstructBench: Vision-Audio-Language Benchmark Towards Procedural Step
Segmentation and Captioning in Medical Instructional Videos**.

## Task

Given a health question and its answer clip from a medical instructional video, a model segments
the clip into atomic instructional steps. Each step has a start time, an end time and an imperative
caption. A step may be shown on screen, spoken in the narration or written as on-screen text, and it
starts at its first appearance in any of these modalities.

## Data

| Set | Use | Question–clip pairs | Source videos |
| --- | --- | --- | --- |
| MedInstructBench | test | 1,974 (from 737 videos) | MedVidQA |
| MedInstruct10K | training | 10,441 | HealthVidQA |

The annotations are in [`data/`](data/README.md), one JSON file per question–clip pair. The videos
are not redistributed: [`preprocessing/`](preprocessing/README.md) downloads them from YouTube and
extracts the frames used by the models. [`construction/`](construction/README.md) holds the code
that built both sets: the human-anchored pipeline of the test set and the generation and judging
of the training annotations.

## Evaluation

The scorer compares predicted steps with the ground truth on temporal grounding, annotation
granularity and caption quality. It only needs the packages of `eval/requirements.txt`:

```bash
pip install -r eval/requirements.txt
python eval/score.py --gt_dir data/medinstructbench/test --pred_dir <predictions> --output results.json
```

The prediction format, the metrics and their settings are described in
[`eval/README.md`](eval/README.md).

## Training and inference

- [`training/`](training/README.md): SFT and GRPO of Qwen2.5-Omni-7B with LoRA, one config file
  per run of the paper, and the merge of the adapters.
- [`inference/`](inference/README.md): inference of zero-shot and fine-tuned Qwen2.5-Omni models.
- `scripts/train_and_evaluate.sh`: SFT, GRPO, inference and scoring for one input modality.

## Released results and models

- [`results/`](results/README.md): the outputs of every evaluated model on the test set (one zip
  archive per run) and their metric files. `python analysis/make_tables.py` rebuilds the result
  tables of the paper and the supplementary from the metric files.
- `data/transcripts_whisperx.zip`: the WhisperX large-v3 transcripts of the 737 test videos, used
  by the ASR + LLM cascade baselines.
- The fine-tuned Qwen2.5-Omni models, as LoRA adapters on Hugging Face. Each repository holds the
  SFT adapter (`sft/`, to merge into the base Qwen2.5-Omni model) and the GRPO adapter (`grpo/`, to
  merge into the merged SFT model); merged with `training/merge_lora.py`, they give exactly the
  models evaluated in the paper. Usage is described in each model card.

  | Model | Input | Repository |
  | --- | --- | --- |
  | 7B | A+V | [`medinstructbench/medinstructbench-omni-7b-av`](https://huggingface.co/medinstructbench/medinstructbench-omni-7b-av) |
  | 7B | A | [`medinstructbench/medinstructbench-omni-7b-a`](https://huggingface.co/medinstructbench/medinstructbench-omni-7b-a) |
  | 7B | V | [`medinstructbench/medinstructbench-omni-7b-v`](https://huggingface.co/medinstructbench/medinstructbench-omni-7b-v) |
  | 3B | A+V | [`medinstructbench/medinstructbench-omni-3b-av`](https://huggingface.co/medinstructbench/medinstructbench-omni-3b-av) |
  | 7B, temporal reward only (reward ablation) | A+V | [`medinstructbench/medinstructbench-omni-7b-av-iou-only`](https://huggingface.co/medinstructbench/medinstructbench-omni-7b-av-iou-only) |

## Repository layout

| Folder | Content |
| --- | --- |
| `data/` | Annotations of MedInstructBench and MedInstruct10K, transcripts, video list |
| `construction/` | Code that built the annotations of MedInstructBench and MedInstruct10K |
| `results/` | Model outputs and metric files |
| `eval/` | Standalone scorer |
| `preprocessing/` | Video download, re-encoding, frame extraction, audio checks |
| `training/` | Prompts, supervised fine-tuning, GRPO, run configurations |
| `inference/` | Qwen2.5-Omni inference |
| `baselines/` | Wrappers and environments of the compared models |
| `analysis/` | Scripts that rebuild the tables of the paper and the supplementary |
| `docker/` | Container image of the training and inference environment |
| `scripts/` | Launch scripts for each stage |
| `tests/` | Unit tests |

## Environment

[`docker/Dockerfile`](docker/Dockerfile) builds the environment of the paper's training and
inference runs, with every Python package pinned to the version used. The scorer only needs the
packages of `eval/requirements.txt`, and each baseline has its own environment
([`baselines/`](baselines/README.md)).

## Licence

| Content | Licence |
| --- | --- |
| Code | [Apache 2.0](LICENSE); adapted third-party code is listed in [`NOTICE`](NOTICE) |
| Annotations (`data/`), individual human annotations (`construction/benchmark/data/`, `construction/benchmark/split_by_annotator_count/`) and model outputs (`results/`) | [CC BY-NC 4.0](data/LICENSE) |
| WhisperX transcripts (`data/transcripts_whisperx.zip`) | CC BY-NC 4.0 for our contribution only; the speech belongs to the creators of the videos (see [`data/README.md`](data/README.md#licence)) |
| 7B model adapters (Hugging Face) | Apache 2.0, as Qwen2.5-Omni-7B |
| 3B model adapters (Hugging Face) | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE) (non-commercial), as Qwen2.5-Omni-3B. Built with Qwen. |

The videos are not redistributed. The baselines use third-party code and models, which keep their
own licences.
