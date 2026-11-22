"""Timelines of the ground truth and of several models' predictions for a few clips (vector figure).

One panel per clip, one row per model. Each ground-truth step has its own colour; each predicted
step takes the colour of the ground-truth step it overlaps most, so merged and split steps are
visible. Dashed lines mark the ground-truth boundaries. Captions are written inside the segments
when they fit, otherwise the step number. On the right: number of steps and IoU of each row
(computed with eval/score.py's metrics; --no_scores to skip, which avoids loading BERTScore).

    python analysis/plot_timelines.py --clips 1823 1632 2351 \
        --titles "(a) Clear improvement of GRPO over SFT" "(b) Typical case" "(c) Under-segmentation" \
        --rows Base=output/base_7b_av SFT=output/sft_7b_av SFT+GRPO=output/grpo_7b_av \
        --output timelines.pdf

Prediction folders hold sample_<id>_output.json files, e.g. extracted from results/predictions/.
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Colour-blind-safe qualitative palette (Okabe-Ito, lightened for black text)
PALETTE = ["#9fd2f0", "#f6c27a", "#8fd3b8", "#f4a3a3", "#c9b3e6", "#f0e68c", "#b8c4cc"]
UNMATCHED = "#e6e6e6"


def sec(ts: str) -> int:
    m, s = ts.strip().split(":")
    return int(m) * 60 + int(s)


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def to_rel(steps, off):
    out = []
    for s in steps if isinstance(steps, list) else []:
        try:
            out.append((sec(s["step_caption_start"]) - off, sec(s["step_caption_end"]) - off,
                        s.get("step_caption") or ""))
        except (KeyError, ValueError, AttributeError):
            continue
    return out


def fit_text(text, width_data, data_per_inch, fontsize):
    """Caption wrapped to two lines and cut to fit width_data, or None if not even a word fits."""
    chars_per_inch = 72 / (fontsize * 0.56)           # average glyph width ~0.56 em, with margin
    max_chars = int(width_data / data_per_inch * chars_per_inch) - 1
    if max_chars < 7:
        return None
    lines = textwrap.wrap(text.rstrip("."), max_chars, break_long_words=False)
    if not lines or max(len(l) for l in lines) > max_chars:
        return None
    if len(lines) > 2:
        lines = lines[:2]
        lines[1] = lines[1][: max(0, max_chars - 1)].rstrip() + "…"
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--clips", type=int, nargs="+", required=True, help="sample_id of each panel.")
    p.add_argument("--titles", nargs="*", default=None, help="Panel titles (default: clip IDs).")
    p.add_argument("--rows", nargs="+", required=True,
                   help="LABEL=prediction_folder pairs, in display order (the GT row comes first).")
    p.add_argument("--gt_dir", default="data/medinstructbench/test")
    p.add_argument("--output", default="timelines.pdf", help="PDF (a PNG preview is saved next to it).")
    p.add_argument("--width", type=float, default=6.9, help="Figure width in inches (6.9 = CVPR page).")
    p.add_argument("--no_scores", action="store_true", help="Do not compute and show the IoU.")
    p.add_argument("--time_matched", action="store_true",
                   help="Also show the time-matched IoU (IoU_t), next to the caption-matched IoU.")
    args = p.parse_args()
    if args.titles and len(args.titles) != len(args.clips):
        p.error("--titles needs one title per clip")
    rows = [("GT", None)] + [tuple(r.split("=", 1)) for r in args.rows]

    scorer = None
    if not args.no_scores:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
        import bert_score
        import transformers
        from metrics import BERTSCORE_LAYER, BERTSCORE_MODEL, score_clip, use_tokenization
        transformers.logging.set_verbosity_error()
        use_tokenization("paper")
        scorer = bert_score.BERTScorer(model_type=BERTSCORE_MODEL, num_layers=BERTSCORE_LAYER)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman",
                         "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42})
    row_h, gap, fs = 0.62, 0.38, 5.6
    n = len(rows)
    panel_h = 1.18 * n / 4
    fig, axes = plt.subplots(len(args.clips), 1, squeeze=False,
                             figsize=(args.width, panel_h * len(args.clips) + 0.15))
    for i, (ax, sid) in enumerate(zip(axes[:, 0], args.clips)):
        gt = json.load(open(Path(args.gt_dir) / f"sample_{sid}.json"))
        off, dur = sec(gt["segment_start"]), sec(gt["segment_end"]) - sec(gt["segment_start"])
        gt_steps = to_rel(gt["steps_list"], off)
        colour = {j: PALETTE[j % len(PALETTE)] for j in range(len(gt_steps))}
        ax.set_xlim(0, dur)
        ax.set_ylim(-0.15, n * (row_h + gap) - gap + 0.15)
        data_per_inch = dur / (args.width * 0.79)
        for r, (label, folder) in enumerate(rows):
            y = (n - 1 - r) * (row_h + gap)
            ax.text(-0.012 * dur, y + row_h / 2, label, ha="right", va="center", fontsize=6.6,
                    fontweight="bold" if r in (0, n - 1) else "normal")
            plural = lambda k: f"{k} step" + ("" if k == 1 else "s")
            if folder is None:
                steps, right = gt_steps, plural(len(gt_steps))
            else:
                path = Path(folder) / f"sample_{sid}_output.json"
                pred = json.load(open(path)).get("model_output", []) if path.exists() else []
                steps = to_rel(pred, off)
                right = plural(len(steps))
                if scorer is not None:
                    sc = score_clip(gt["steps_list"], pred, scorer)
                    right += f", IoU {sc['iou']:.2f}"
                    if args.time_matched:
                        right += f", IoU$_t$ {sc['iou_time_matched']:.2f}"
            if not steps:
                ax.text(dur / 2, y + row_h / 2, "(no valid output)", ha="center", va="center",
                        fontsize=fs, style="italic", color="#666666")
            for j, (s, e, cap) in enumerate(steps):
                if folder is None:
                    c = colour[j]
                else:
                    ov = [overlap((s, e), (g[0], g[1])) for g in gt_steps]
                    c = colour[max(range(len(ov)), key=lambda k: ov[k])] if ov and max(ov) > 0 else UNMATCHED
                ax.add_patch(Rectangle((s, y), max(e - s, 0.25), row_h, facecolor=c,
                                       edgecolor="white", linewidth=1.0))
                txt = fit_text(cap, e - s, data_per_inch, fs)
                ax.text((s + e) / 2, y + row_h / 2, txt if txt else str(j + 1), ha="center",
                        va="center", fontsize=fs if txt else fs - 0.4, linespacing=0.95,
                        color="#1a1a1a")
            ax.text(1.012 * dur, y + row_h / 2, right, ha="left", va="center", fontsize=6.0)
        for g in gt_steps[1:]:
            ax.axvline(g[0], color="#555555", linestyle=(0, (2, 2)), linewidth=0.6, zorder=0)
        title = args.titles[i] if args.titles else f"Clip {sid}"
        ax.set_title(f"{title}: “{gt['question']}” ({dur} s)", fontsize=7.2, loc="left", pad=3)
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=6, length=2, pad=1)
        ax.set_xlabel("Time from the clip start (s)", fontsize=6, labelpad=1)
    fig.subplots_adjust(left=0.09, right=0.83 if args.time_matched else 0.88, top=0.95, bottom=0.07,
                        hspace=0.62)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(Path(args.output).with_suffix(".png"), dpi=200)
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
