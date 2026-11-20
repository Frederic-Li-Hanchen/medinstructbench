"""Trivial baselines of Suppl. D.2: predictions built from the clip duration only.

  single_step     one step covering the whole clip
  uniform_k       k equal-length steps, k = rounded mean number of steps of the training set (4)
  uniform_oracle  m equal-length steps, m = number of ground-truth steps of the clip
All steps carry the generic caption "Perform the next step of the procedure.". Boundaries are
fractional seconds, so the predictions are scored directly (eval/metrics.score_segments) rather
than through MM:SS prediction files. Results are written in the format of eval/score.py.

    python analysis/trivial_baselines.py --output_dir results/metrics
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from metrics import (BERTSCORE_LAYER, BERTSCORE_MODEL, METRICS, TOKENIZATIONS,  # noqa: E402
                     score_segments, steps_to_segments, use_tokenization)
from score import package_versions, round_floats  # noqa: E402

GENERIC_CAPTION = "Perform the next step of the procedure."


def load(gt_dir: str) -> dict:
    out = {}
    for path in sorted(glob.glob(os.path.join(gt_dir, "*.json"))):
        with open(path) as f:
            gt = json.load(f)
        segs = sorted(steps_to_segments(gt.get("steps_list", [])), key=lambda s: s["t_start"])
        if segs:
            out[gt["sample_id"]] = (gt.get("video_id", ""), segs)
    return out


def uniform(start: float, end: float, n: int) -> list:
    edges = np.linspace(start, end, n + 1)
    return [{"caption": GENERIC_CAPTION, "t_start": float(edges[i]), "t_end": float(edges[i + 1])}
            for i in range(n)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt_dir", default="data/medinstructbench/test")
    p.add_argument("--train_gt_dir", default="data/medinstruct10k/train",
                   help="Sets k of uniform_k (rounded mean number of steps).")
    p.add_argument("--output_dir", default="results/metrics")
    p.add_argument("--tokenization", choices=TOKENIZATIONS, default="paper")
    args = p.parse_args()

    test = load(args.gt_dir)
    train_counts = [len(s) for _, s in load(args.train_gt_dir).values()]
    k = max(1, int(round(float(np.mean(train_counts)))))
    print(f"{len(test)} test clips; k = {k} (mean steps per training clip {np.mean(train_counts):.2f})")

    import bert_score
    import transformers
    transformers.logging.set_verbosity_error()
    use_tokenization(args.tokenization)
    scorer = bert_score.BERTScorer(model_type=BERTSCORE_MODEL, num_layers=BERTSCORE_LAYER)

    builders = {
        "trivial_single_step": lambda segs: [{"caption": GENERIC_CAPTION, "t_start": segs[0]["t_start"],
                                              "t_end": segs[-1]["t_end"]}],
        f"trivial_uniform_k{k}": lambda segs: uniform(segs[0]["t_start"], segs[-1]["t_end"], k),
        "trivial_uniform_oracle": lambda segs: uniform(segs[0]["t_start"], segs[-1]["t_end"], len(segs)),
    }
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    for name, build in builders.items():
        samples = []
        for sid, (vid, segs) in sorted(test.items()):
            result = {"sample_id": sid, "video_id": vid}
            result.update(score_segments(segs, build(segs), scorer))
            samples.append(result)
        mean = {m: round(float(np.mean([s[m] for s in samples])), 4) for m in METRICS}
        std = {m: round(float(np.std([s[m] for s in samples])), 4) for m in METRICS}
        out = {"num_samples": len(samples), "missing_predictions": [],
               "scorer": {"bertscore_model": BERTSCORE_MODEL, "bertscore_layer": BERTSCORE_LAYER,
                          "tokenization": args.tokenization, "packages": package_versions()},
               "baseline": {"name": name, "k": k, "caption": GENERIC_CAPTION},
               "average_metrics": mean, "std_metrics": std, "samples": round_floats(samples)}
        with open(Path(args.output_dir) / f"{name}.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"{name}: " + ", ".join(f"{m} {mean[m]:.4f}" for m in
                                      ("iou", "merged_iou", "boundary_jaccard_1s", "step_count_diff",
                                       "abs_step_count_diff", "rougeL", "bert_score")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
