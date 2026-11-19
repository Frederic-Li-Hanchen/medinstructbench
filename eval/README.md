# Scorer

`score.py` scores step predictions against the MedInstructBench ground truth. It reproduces the
numbers of the paper exactly from the released model outputs.

```bash
pip install -r eval/requirements.txt
python eval/score.py --gt_dir data/medinstructbench/test --pred_dir <predictions> --output <results.json>
```

BERTScore downloads RoBERTa-large (1.4 GB) on first use. A GPU is optional: the 1,974 test clips
take about 25 s on a GPU.

## Prediction format

One JSON file per clip, with the clip's `sample_id` from the ground truth:

```json
{
  "sample_id": 1,
  "model_output": [
    {"step_caption": "Turn the patient's head 45 degrees toward the affected side.",
     "step_caption_start": "00:12", "step_caption_end": "00:20"},
    {"step_caption": "Lie the patient back quickly with the head hanging over the edge.",
     "step_caption_start": "00:20", "step_caption_end": "00:41"}
  ]
}
```

- Timestamps are `MM:SS` in the time of the full video, like the clip bounds `segment_start` and
  `segment_end` of the ground truth. Minutes may exceed 59.
- A step whose timestamps are missing or not `MM:SS` is dropped.
- A clip without a prediction file, or whose `model_output` is not a list (for example an output
  that could not be parsed), scores 0 on every metric, with Δ = −m. With `--ignore_missing`,
  clips without a prediction file are left out instead; results on the full test set must not use
  this option.
- Files named `*_error.json` are ignored, and other fields are not read.

## Metrics

Per clip, with n predicted steps and m ground-truth steps; each reported value is the mean over
the clips.

| Key | Paper | Definition |
| --- | --- | --- |
| `iou` | IoU | Steps matched one to one by caption similarity (Hungarian assignment on BERTScore F1, min(n, m) pairs); mean temporal IoU of the pairs. |
| `iou_time_matched` | time-matched IoU | Same, with the assignment maximising temporal IoU instead. |
| `merged_iou` | mIoU | The finer partition's steps are grouped in temporal order into one contiguous group per step of the coarser partition; mean IoU of the best grouping. |
| `boundary_jaccard_1s`, `boundary_jaccard_3s` | J₁, J₃ | Jaccard index of the two boundary sets (first start, then each step end), boundaries matching when at most 1 s or 3 s apart. |
| `step_count_diff` | Δ | n − m. |
| `abs_step_count_diff` | Δa | \|n − m\|. |
| `bleu4`, `rougeL`, `bert_score` | BLEU-4, ROUGE-L, BERTScore | Caption similarity over the caption-matched pairs. |
| `*_time_matched` | | The same caption metrics over the time-matched pairs. |

Fixed settings: BERTScore F1 with RoBERTa-large, layer 17, no IDF weighting and no baseline
rescaling; captions are cut to 100 words and empty captions replaced by `(empty)` for BERTScore
only. BLEU-4 uses lower-cased whitespace tokens with NLTK smoothing method 1. ROUGE-L is the
F-measure of `rouge-score` without stemming.

### Caption tokenization for BERTScore

For RoBERTa, bert-score asks the tokenizer to add a leading space to each sentence, so that its
first word is tokenized like the others. transformers 5 ignores that request, and the paper's
numbers were computed that way: the first word is split differently ("W" + "ash" for "Wash").
`--tokenization` selects the variant explicitly, whatever transformers version is installed:

- `paper` (default): reproduces the paper's numbers exactly.
- `standard`: bert-score's intended behaviour, as with transformers 4.x. BERTScore is about 0.01
  lower for every model, and IoU changes by up to 0.01 through the caption matching. The
  time-matched IoU, mIoU, J₁, J₃, Δ and Δa do not depend on it.

Among the 15 runs of the paper, only models whose scores were less than 0.003 apart change
order between the two variants.

## Output

```json
{
  "num_samples": 1974,
  "missing_predictions": [],
  "scorer": {"bertscore_model": "roberta-large", "bertscore_layer": 17, "packages": {"...": "..."}},
  "average_metrics": {"iou": "...", "...": "..."},
  "std_metrics": {"iou": "...", "...": "..."},
  "samples": [{"sample_id": 1, "video_id": "...", "n_gt": "...", "n_pred": "...", "iou": "...",
               "caption_pairs": [[0, 0], [1, 1]], "time_pairs": [[0, 0], [1, 1]]}]
}
```

Values are rounded to 4 decimals. `caption_pairs` and `time_pairs` list the matched
(ground-truth step, predicted step) indices. `--details` also stores each clip's BERTScore
similarity matrix.
