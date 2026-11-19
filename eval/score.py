"""Score step predictions against the MedInstructBench ground truth.

Usage:
    python eval/score.py --gt_dir data/medinstructbench/test --pred_dir <predictions> \
        --output <results.json>

Inputs: one JSON file per clip in each folder, matched by "sample_id".
    ground truth: {"sample_id": 1, "video_id": "...", "steps_list": [step, ...], ...}
    prediction:   {"sample_id": 1, "model_output": [step, ...]}
    step:         {"step_caption": "...", "step_caption_start": "MM:SS", "step_caption_end": "MM:SS"}
Timestamps are in the time of the full video. Files named *_error.json are ignored. A clip without
a prediction, or whose "model_output" is not a list, scores 0 on every metric (Delta = -m), unless
--ignore_missing is given, which leaves missing clips out.

Output: the mean and standard deviation of each metric over the clips, the per-clip scores, and
the versions of the scoring packages. See eval/README.md.
"""

import argparse
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from metrics import (BERTSCORE_LAYER, BERTSCORE_MODEL, METRICS, TOKENIZATIONS, score_clip,
                     use_tokenization)


def load_dir(folder: str, skip_errors: bool = False) -> dict:
    """{sample_id: content} of the *.json files of a folder (sorted by name; the last file
    wins if two share a sample_id)."""
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        if skip_errors and path.name.endswith("_error.json"):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("sample_id") is not None:
            out[data["sample_id"]] = data
    return out


def package_versions() -> dict:
    out = {}
    for pkg in ("bert-score", "torch", "transformers", "nltk", "rouge-score", "scipy", "numpy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def round_floats(obj):
    if isinstance(obj, dict):
        return {k: round_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 4)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt_dir", required=True, help="Folder of ground-truth JSON files.")
    p.add_argument("--pred_dir", required=True, help="Folder of prediction JSON files.")
    p.add_argument("--output", required=True, help="Result JSON file to write.")
    p.add_argument("--ignore_missing", action="store_true",
                   help="Leave out clips without a prediction (default: they score 0).")
    p.add_argument("--details", action="store_true",
                   help="Also store each clip's BERTScore similarity matrix.")
    p.add_argument("--tokenization", choices=TOKENIZATIONS, default="paper",
                   help="RoBERTa tokenization of the captions for BERTScore: 'paper' (default) "
                        "reproduces the paper; 'standard' is bert-score's intended behaviour "
                        "(leading space added). See eval/README.md.")
    p.add_argument("--device", default=None, help="Device for BERTScore (default: cuda if available).")
    args = p.parse_args()

    gt = load_dir(args.gt_dir)
    pred = load_dir(args.pred_dir, skip_errors=True)
    if not gt:
        print(f"No ground-truth files with a sample_id in {args.gt_dir}.", file=sys.stderr)
        return 1
    missing = sorted(set(gt) - set(pred))
    print(f"{len(gt)} ground-truth clips, {len(pred)} predictions, {len(missing)} clips without "
          f"a prediction ({'left out' if args.ignore_missing else 'scored 0'}).")

    import bert_score  # loaded late: slow import
    import transformers
    transformers.logging.set_verbosity_error()
    use_tokenization(args.tokenization)
    scorer = bert_score.BERTScorer(model_type=BERTSCORE_MODEL, num_layers=BERTSCORE_LAYER,
                                   device=args.device)

    samples = []
    for k, sid in enumerate(sorted(gt)):
        entry = gt[sid]
        if not entry.get("steps_list"):
            print(f"  sample {sid}: no ground-truth steps, left out.")
            continue
        if sid in missing and args.ignore_missing:
            continue
        pred_steps = pred[sid].get("model_output", []) if sid in pred else []
        result = {"sample_id": sid, "video_id": entry.get("video_id", "")}
        result.update(score_clip(entry["steps_list"], pred_steps, scorer, details=args.details))
        samples.append(result)
        if (k + 1) % 250 == 0:
            print(f"  {k + 1}/{len(gt)} clips scored")

    mean = {m: round(float(np.mean([s[m] for s in samples])), 4) for m in METRICS}
    std = {m: round(float(np.std([s[m] for s in samples])), 4) for m in METRICS}
    output = {
        "num_samples": len(samples),
        "missing_predictions": [] if args.ignore_missing else missing,
        "scorer": {"bertscore_model": BERTSCORE_MODEL, "bertscore_layer": BERTSCORE_LAYER,
                   "tokenization": args.tokenization, "packages": package_versions()},
        "average_metrics": mean,
        "std_metrics": std,
        "samples": round_floats(samples),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    width = max(len(m) for m in METRICS)
    print(f"\n{len(samples)} clips")
    for m in METRICS:
        print(f"  {m:<{width}}  {mean[m]:8.4f} ± {std[m]:.4f}")
    print(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
