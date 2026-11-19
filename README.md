# MedInstructBench

Code and data for **MedInstructBench: Vision-Audio-Language Benchmark Towards Procedural Step
Segmentation and Captioning in Medical Instructional Videos**.

> This repository is being assembled for the review of the paper. Sections marked *(coming)* are
> not filled yet.

## Task

Given a health question and its answer clip from a medical instructional video, a model segments
the clip into atomic instructional steps. Each step has a start time, an end time and an imperative
caption. A step may be shown on screen, spoken in the narration or written as on-screen text, and it
starts at its first appearance in any of these modalities.

## Data

| Set | Use | Question–clip pairs | Source videos |
| --- | --- | --- | --- |
| MedInstructBench | test | 1,974 (from 737 videos) | MedVidQA |
| MedInstruct10k | training | 10,441 | HealthVidQA |

The videos are not redistributed. `data/` will hold the annotations, the list of YouTube video IDs
and the scripts to download and prepare the videos *(coming)*.

## Evaluation

A standalone scorer compares predicted steps with the ground truth on temporal grounding,
annotation granularity and caption quality *(coming)*.

## Released models and results

The fine-tuned Qwen2.5-Omni adapters, the outputs of every evaluated model, the metric files and the
WhisperX transcripts will be published as Hugging Face repositories *(coming)*.

## Repository layout

| Folder | Content |
| --- | --- |
| `data/` | Annotations of MedInstructBench and MedInstruct10k, video list |
| `eval/` | Standalone scorer |
| `preprocessing/` | Video download, re-encoding, frame extraction, audio checks |
| `training/` | Prompts, supervised fine-tuning, GRPO, run configurations |
| `inference/` | Qwen2.5-Omni inference |
| `baselines/` | Wrappers and environments of the compared models |
| `analysis/` | Scripts that rebuild the tables of the paper and the supplementary |
| `docker/` | Container definitions of the training and transcription environments |
| `scripts/` | Launch scripts for each stage |
| `tests/` | Unit tests |

Folders appear as their content is added.

## Licence

To be announced.
