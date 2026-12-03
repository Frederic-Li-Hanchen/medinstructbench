# Annotations

| Folder | Set | Clips | Steps | Source videos |
| --- | --- | --- | --- | --- |
| `medinstructbench/test/` | MedInstructBench (test) | 1,974 | 9,542 | MedVidQA |
| `medinstruct10k/train/` | MedInstruct10K (training) | 10,441 | 39,796 | HealthVidQA |

One JSON file per question–clip pair, `sample_<sample_id>.json`:

```json
{
  "sample_id": 1,
  "question": "How to perform epley maneuver for vertigo?",
  "video_id": "lbPbM8018CE",
  "segment_start": "00:12",
  "segment_end": "01:48",
  "tier": "A",
  "n_annotators": 3,
  "video_length": 121,
  "steps_list": [
    {"step_caption": "Turn the patient's head 45 degrees toward the affected side with 20 degrees of extension.",
     "step_caption_start": "00:12", "step_caption_end": "00:19"}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `sample_id` | Identifier of the question–clip pair; predictions are matched to it. |
| `question` | Health question answered by the clip. |
| `video_id` | YouTube ID of the source video. |
| `segment_start`, `segment_end` | Clip bounds, `MM:SS` in the time of the full video. |
| `steps_list` | Ground-truth steps in temporal order: imperative caption, start and end (`MM:SS`, video time). |
| `video_length` | Duration of the full video in seconds, as recorded at annotation time. |
| `tier` | Test set only: annotation tier, A to D (see the supplementary material, Section B). |
| `n_annotators` | Test set only: number of human annotations behind the clip. |

The videos themselves are not redistributed; [`preprocessing/`](../preprocessing/README.md)
downloads and prepares them. `availability.csv` lists which videos were still public on YouTube
on 2026-11-20 (13 of the 737 test videos and 68 of the 3,548 training videos were not).

**Note:** GitHub's file browser shows only the first 1,000 files of a folder; clone the repository
or download it as a ZIP to get all of them.

## Licence

- **Annotations** (`medinstructbench/`, `medinstruct10k/`), `videos.csv` and `availability.csv`:
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (full text in
  [`LICENSE`](LICENSE)). The licence covers our own contribution. The questions and clip boundaries
  originate from MedVidQA (test set) and HealthVidQA (training set); any rights of their authors
  are not affected.
- **Transcripts** (`transcripts_whisperx.zip`): automatic transcriptions of the speech of the
  videos, provided for non-commercial research so that the cascade baselines can be reproduced.
  CC BY-NC 4.0 applies only to our own contribution (e.g. the segmentation and the timestamps). The
  transcribed speech remains the property of the creators of the videos, and no right to it is
  granted here.
- **Videos**: not redistributed. They are referenced by their YouTube identifiers and clip
  boundaries, and remain subject to the rights of their creators and the terms of YouTube.

**Provenance.** The annotations were produced in part with commercial models, including Claude Opus
5.5 and Gemini 3.1 Pro for the test set, and Gemini 3 Flash, Gemini 3.1 Pro and GPT-4o for the
training set, and partly reviewed by humans. Users are responsible for complying with any provider
terms that apply to them.

Rights holders who want a video's transcript or annotations removed can open an issue in the repository.
