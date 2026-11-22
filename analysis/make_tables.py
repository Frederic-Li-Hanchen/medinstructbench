"""Rebuild the result tables of the paper and the supplementary from results/metrics/.

Usage:
    python analysis/make_tables.py [--metrics_dir results/metrics] [--output tables.tex]

Writes LaTeX for Table 2 (main results), the modality ablation (Suppl. F.1), the reward ablation
(Suppl. F.2), the trivial
baselines (Suppl. D.2; metric files from analysis/trivial_baselines.py), the time-matched IoU
(Suppl. D.3) and the granularity-weighted captioning metrics (Suppl. D.4). Runs whose metric file
is missing are shown as "--". Best values are in bold (for Delta: closest to 0).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

# Table 2 rows: (label, input, run).
MAIN_ROWS = [
    [("Qwen2.5-Omni-3B (zero-shot)", "A+V", "base_3b_av"),
     ("Qwen2.5-Omni-7B (zero-shot)", "A+V", "base_7b_av")],
    [("Cascade ASR + Qwen2.5-7B-Instruct", "T", "cascade_qwen2.5-7b"),
     ("Cascade ASR + Qwen3-32B", "T", "cascade_qwen3-32b"),
     ("TRACE (7B)", "V", "trace"),
     ("ChronusOmni (7B)", "A+V", "chronusomni"),
     ("TimeChat-Captioner (7B)", "A+V", "timechat-captioner"),
     ("MedGRPO (7B)", "V", "medgrpo")],
    [("Qwen2.5-Omni-3B SFT (Ours)", "A+V", "sft_3b_av"),
     ("Qwen2.5-Omni-3B SFT + GRPO (Ours)", "A+V", "grpo_3b_av"),
     ("Qwen2.5-Omni-7B SFT (Ours)", "A+V", "sft_7b_av"),
     ("Qwen2.5-Omni-7B SFT + GRPO (Ours)", "A+V", "grpo_7b_av")],
]
# Supplementary F.1 rows: (training, input, run).
MODALITY_ROWS = [
    [(t, i, f"{r}_7b_{m}") for i, m in (("V", "v"), ("A", "a"), ("A+V", "av"))]
    for t, r in (("Base", "base"), ("SFT", "sft"), ("SFT+GRPO", "grpo"))
]
# Supplementary F.2 rows (Qwen2.5-Omni-7B, A+V): (training, rewards, run).
REWARD_ROWS = [
    [("SFT", "--", "sft_7b_av")],
    [("SFT+GRPO", r"$r_{temp}$, $r_{sem}$, $r_{step}$", "grpo_7b_av"),
     ("SFT+GRPO", r"$r_{temp}$ only", "grpo_7b_av_iou-only")],
]
# Supplementary D.3 and D.4 rows: (label, input, run); "Ours" rows are not baselines.
SUPP_ROWS = [
    [("Qwen2.5-Omni-7B (base)", "A+V", "base_7b_av"),
     ("Cascade Qwen2.5-7B", "T", "cascade_qwen2.5-7b"),
     ("Cascade Qwen3-32B", "T", "cascade_qwen3-32b"),
     ("TRACE", "V", "trace"),
     ("ChronusOmni", "A+V", "chronusomni"),
     ("TimeChat-Captioner", "A+V", "timechat-captioner"),
     ("MedGRPO", "V", "medgrpo")],
    [("Ours SFT 7B", "A+V", "sft_7b_av"),
     ("Ours SFT+GRPO 7B", "A+V", "grpo_7b_av")],
]

# Columns of Table 2 and F.1: (metric key, header, best = "max" | "min" | "zero").
COLUMNS = [
    ("iou", r"IoU $\uparrow$", "max"), ("merged_iou", r"mIoU $\uparrow$", "max"),
    ("boundary_jaccard_1s", r"$J_{1}$ $\uparrow$", "max"),
    ("boundary_jaccard_3s", r"$J_{3}$ $\uparrow$", "max"),
    ("step_count_diff", r"$\Delta$ $\rightarrow 0$", "zero"),
    ("abs_step_count_diff", r"$\Delta_a$ $\downarrow$", "min"),
    ("bleu4", r"BLEU-4 $\uparrow$", "max"), ("rougeL", r"ROUGE-L $\uparrow$", "max"),
    ("bert_score", r"BERTScore $\uparrow$", "max"),
]
GROUP_HEADER = (r" & \multicolumn{4}{c}{Temporal} & \multicolumn{2}{c}{Granularity} & "
                r"\multicolumn{3}{c}{Captioning} \\")


def load(metrics_dir: Path) -> dict:
    return {p.stem: json.load(open(p)) for p in sorted(metrics_dir.glob("*.json"))}


def granularity(samples: list) -> dict:
    """Granularity ratio w = min(n, m) / max(n, m) per clip (0 for empty predictions) and the
    weighted caption metrics of Suppl. D.4."""
    n = np.array([s["n_pred"] for s in samples], float)
    m = np.array([s["n_gt"] for s in samples], float)
    w = np.where((n > 0) & (m > 0), np.minimum(n, m) / np.maximum(np.maximum(n, m), 1), 0.0)
    g = lambda k: np.array([s[k] for s in samples], float)
    return {"w": w.mean(), "rougeL_w": (g("rougeL") * w).mean(),
            "bleu4_w": (g("bleu4") * w).mean(), "bert_score_w": (g("bert_score") * w).mean()}


def best_value(values, mode):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"max": max, "min": min, "zero": lambda x: min(x, key=abs)}[mode](vals)


def fmt(v, digits=4, signed=False, bold=False):
    if v is None:
        return "--"
    s = f"{abs(v):.{digits}f}"
    s = ("$-$" + s) if v < 0 else (("+" + s) if signed and v > 0 else s)
    return rf"\textbf{{{s}}}" if bold else s


def metric_table(groups, data, lead_headers, signed_delta):
    """Rows of Table 2 / F.1: groups of (lead cells..., run)."""
    runs = [row[-1] for grp in groups for row in grp]
    avg = {r: data[r]["average_metrics"] if r in data else None for r in runs}
    best = {k: best_value([avg[r][k] if avg[r] else None for r in runs], mode)
            for k, _, mode in COLUMNS}
    lines = [" & ".join(lead_headers + [h for _, h, _ in COLUMNS]) + r" \\", r"\midrule"]
    for gi, grp in enumerate(groups):
        if gi:
            lines.append(r"\midrule")
        for row in grp:
            *lead, run = row
            cells = []
            for k, _, _ in COLUMNS:
                v = avg[run][k] if avg[run] else None
                cells.append(fmt(v, signed=signed_delta and k == "step_count_diff",
                                 bold=v is not None and v == best[k]))
            lines.append(" & ".join(list(lead) + cells) + r" \\")
    return lines


def ranked_table(groups, data, columns):
    """Rows of D.3 / D.4: each column (key, header, digits, ranked)."""
    runs = [row[-1] for grp in groups for row in grp]
    vals = {}
    for r in runs:
        if r not in data:
            vals[r] = None
            continue
        # Means of the per-clip scores, not the 4-decimal averages: shown with 3 decimals,
        # rounding twice could shift the last digit.
        samples = data[r]["samples"]
        v = {k: float(np.mean([s[k] for s in samples])) for k in data[r]["average_metrics"]}
        v.update(granularity(samples))
        vals[r] = v
    present = [r for r in runs if vals[r]]
    ranks = {k: {r: i + 1 for i, r in enumerate(sorted(present, key=lambda r: -vals[r][k]))}
             for k, _, _, ranked in columns if ranked}
    best = {k: max(vals[r][k] for r in present) if present else None for k, _, _, _ in columns}
    lines = [" & ".join(["Method", "Input"] + [h for _, h, _, _ in columns]) + r" \\", r"\midrule"]
    for gi, grp in enumerate(groups):
        if gi:
            lines.append(r"\midrule")
        for label, inp, run in grp:
            cells = []
            for k, _, digits, ranked in columns:
                if not vals[run]:
                    cells.append("--")
                    continue
                s = fmt(vals[run][k], digits, bold=vals[run][k] == best[k])
                cells.append(f"{s} ({ranks[k][run]})" if ranked else s)
            lines.append(" & ".join([label, inp] + cells) + r" \\")
    return lines, vals


TRIVIAL_ROWS = [
    [("Single step", "trivial_single_step"), (r"Uniform, $k=4$", "trivial_uniform_k4"),
     (r"Uniform, $k=m_v$ (oracle)", "trivial_uniform_oracle")],
    [("Ours (SFT+GRPO 7B)", "grpo_7b_av")],
]


def trivial_table(data):
    """Rows of Suppl. D.2: 3 decimals, 2 for Delta and Delta_a; means of the per-clip scores."""
    runs = [run for grp in TRIVIAL_ROWS for _, run in grp]
    vals = {r: {k: float(np.mean([s[k] for s in data[r]["samples"]])) for k, _, _ in COLUMNS}
            if r in data else None for r in runs}
    best = {k: best_value([vals[r][k] if vals[r] else None for r in runs], mode)
            for k, _, mode in COLUMNS}
    lines = [" & ".join(["Prediction"] + [h for _, h, _ in COLUMNS]) + r" \\", r"\midrule"]
    for gi, grp in enumerate(TRIVIAL_ROWS):
        if gi:
            lines.append(r"\midrule")
        for label, run in grp:
            cells = []
            for k, _, _ in COLUMNS:
                v = vals[run][k] if vals[run] else None
                digits = 2 if k in ("step_count_diff", "abs_step_count_diff") else 3
                # compare at the printed precision, so that ties (e.g. 0.00) are all bold
                bold = v is not None and round(v, digits) == round(best[k], digits)
                cells.append(fmt(None if v is None else (0.0 if round(v, digits) == 0 else v),
                                 digits, bold=bold))
            lines.append(" & ".join([label] + cells) + r" \\")
    return lines


def wrap(caption_comment, spec, header_lines, body):
    return ([f"% {caption_comment}", rf"\begin{{tabular}}{{{spec}}}", r"\toprule"] + header_lines
            + body + [r"\bottomrule", r"\end{tabular}", ""])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--metrics_dir", default="results/metrics")
    p.add_argument("--output", default=None, help="Also write the tables to this file.")
    args = p.parse_args()
    data = load(Path(args.metrics_dir))
    known = {row[-1] for groups in (MAIN_ROWS, MODALITY_ROWS, REWARD_ROWS, SUPP_ROWS, TRIVIAL_ROWS)
             for g in groups for row in g}
    missing = sorted(known - set(data))

    out = []
    out += wrap("Table 2: results on MedInstructBench", "lc cccc cc ccc",
                [GROUP_HEADER, r"\cmidrule(lr){3-6} \cmidrule(lr){7-8} \cmidrule(lr){9-11}"],
                metric_table(MAIN_ROWS, data, ["Method", "Input"], signed_delta=True))
    out += wrap("Suppl. F.1: modality ablation, Qwen2.5-Omni-7B", "llc cccc cc ccc",
                [" &" + GROUP_HEADER, r"\cmidrule(lr){4-7} \cmidrule(lr){8-9} \cmidrule(lr){10-12}"],
                metric_table([[(t, i, "", run) for t, i, run in g] for g in MODALITY_ROWS],
                             data, ["Training", "Input", ""], signed_delta=False))
    out += wrap("Suppl. F.2: reward ablation, Qwen2.5-Omni-7B, A+V", "llc cccc cc ccc",
                [" &" + GROUP_HEADER, r"\cmidrule(lr){4-7} \cmidrule(lr){8-9} \cmidrule(lr){10-12}"],
                metric_table([[(t, r, "", run) for t, r, run in g] for g in REWARD_ROWS],
                             data, ["Training", "Rewards", ""], signed_delta=True))
    d3, v3 = ranked_table(SUPP_ROWS, data, [("iou", r"IoU $\uparrow$", 3, True),
                                            ("iou_time_matched", r"IoU$_t$ $\uparrow$", 3, True)])
    out += wrap("Suppl. D.3: caption-matched and time-matched IoU (rank)", "lc cc", [], d3)
    d4, _ = ranked_table(SUPP_ROWS, data, [
        ("w", r"$\bar w$ $\uparrow$", 3, False), ("rougeL", r"ROUGE-L $\uparrow$", 3, True),
        ("rougeL_w", r"ROUGE-L$^{(w)}$ $\uparrow$", 3, True),
        ("bleu4_w", r"BLEU-4$^{(w)}$ $\uparrow$", 3, True),
        ("bert_score_w", r"BERTScore$^{(w)}$ $\uparrow$", 3, True)])
    out += wrap("Suppl. D.4: captioning metrics with granularity weighting (rank)",
                "lc c cccc", [], d4)

    out += wrap("Suppl. D.2: trivial baselines (analysis/trivial_baselines.py) and our model",
                "l cccc cc ccc",
                [r" & \multicolumn{4}{c}{Temporal grounding} & \multicolumn{2}{c}{Granularity} & "
                 r"\multicolumn{3}{c}{Captioning} \\",
                 r"\cmidrule(lr){2-5} \cmidrule(lr){6-7} \cmidrule(lr){8-10}"],
                trivial_table(data))

    base = [r for _, _, r in SUPP_ROWS[0] if v3[r]]
    if len(base) > 2:
        rho = spearmanr([v3[r]["iou"] for r in base], [v3[r]["iou_time_matched"] for r in base])[0]
        out.append(f"% Suppl. D.3: Spearman rho between IoU and IoU_t over the {len(base)} "
                   f"baselines: {rho:.2f}")
    if missing:
        out.append("% Missing metric files (shown as --): " + ", ".join(missing))
    text = "\n".join(out)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
