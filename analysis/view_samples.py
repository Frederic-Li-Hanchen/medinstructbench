#!/usr/bin/env python3
"""
Generate a self-contained HTML comparison of GT vs predicted step segmentations.

Opens in any browser: each sample shows the YouTube link at the right timestamp,
ground-truth steps, and predicted steps side by side.

Usage:
    # 10 random clips of a run (outputs extracted from results/predictions/<run>.zip)
    python analysis/view_samples.py --gt-dir data/medinstructbench/test \
        --est-dir /tmp/predictions/grpo_7b_av --eval-file results/metrics/grpo_7b_av.json \
        --random 10 --output sample_comparison.html

    # Given clips, or clips with an IoU in a range (needs --eval-file)
    python analysis/view_samples.py ... --sample-ids 286 1420 2187
    python analysis/view_samples.py ... --iou-range 0.2 0.5 --random 10
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ts_to_sec(ts: str) -> float:
    ts = str(ts).strip()
    if ":" in ts:
        parts = ts.split(":", 1)
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def load_gt(gt_dir: str, sample_id: int) -> dict | None:
    return load_json(Path(gt_dir) / f"sample_{sample_id}.json")


def load_est(est_dir: str, sample_id: int) -> dict | None:
    return load_json(Path(est_dir) / f"sample_{sample_id}_output.json")


# ---------------------------------------------------------------------------
# HTML generation
# ---------------------------------------------------------------------------

def escape(s: str) -> str:
    return (str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


def steps_table(steps: list, start_key: str, end_key: str, cap_key: str) -> str:
    if not steps:
        return '<p class="empty">— no steps —</p>'
    rows = "".join(
        f'<tr><td class="num">{i}</td>'
        f'<td class="ts">{escape(s.get(start_key, "?"))}</td>'
        f'<td class="ts">{escape(s.get(end_key, "?"))}</td>'
        f'<td class="cap">{escape(s.get(cap_key, ""))}</td></tr>'
        for i, s in enumerate(steps, 1)
    )
    return (
        '<table class="steps">'
        "<thead><tr><th>#</th><th>Start</th><th>End</th><th>Caption</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def iou_badge(iou: float | None) -> str:
    if iou is None:
        return ""
    if iou >= 0.6:
        cls = "iou-good"
    elif iou >= 0.3:
        cls = "iou-mid"
    else:
        cls = "iou-bad"
    return f'<span class="badge {cls}">IoU {iou:.3f}</span>'


def sample_card(sample_id: int, gt: dict, est: dict | None, iou: float | None) -> str:
    video_id  = escape(gt.get("video_id", "?"))
    question  = escape(gt.get("question", ""))
    seg_start = gt.get("segment_start", "00:00")
    seg_end   = gt.get("segment_end",   "00:00")
    t_sec     = int(ts_to_sec(seg_start))
    yt_url    = f"https://www.youtube.com/watch?v={video_id}&t={t_sec}s"

    gt_steps  = gt.get("steps_list", [])
    est_steps = (est or {}).get("model_output", []) if est else []
    n_gt      = len(gt_steps)
    n_est     = len(est_steps)

    gt_html  = steps_table(gt_steps,  "step_caption_start", "step_caption_end",   "step_caption")
    est_html = steps_table(est_steps, "step_caption_start", "step_caption_end",   "step_caption") \
               if est else '<p class="empty">No output file</p>'

    count_delta = n_est - n_gt
    delta_str   = f"+{count_delta}" if count_delta > 0 else str(count_delta)
    delta_cls   = "delta-pos" if count_delta > 0 else ("delta-neg" if count_delta < 0 else "delta-zero")

    return f"""
<div class="card">
  <div class="card-header">
    <div class="card-title-row">
      <span class="sid">#{sample_id}</span>
      <code class="vid">{video_id}</code>
      {iou_badge(iou)}
      <a class="yt-btn" href="{yt_url}" target="_blank" rel="noopener">▶ YouTube @ {escape(seg_start)}</a>
    </div>
    <p class="question">{question}</p>
    <div class="card-meta">
      <span>Segment: <b>{escape(seg_start)}</b> → <b>{escape(seg_end)}</b></span>
      <span class="sep">·</span>
      <span>GT steps: <b>{n_gt}</b></span>
      <span class="sep">·</span>
      <span>Pred steps: <b>{n_est}</b>
        <span class="{delta_cls}">({delta_str})</span>
      </span>
    </div>
  </div>
  <div class="card-body">
    <div class="col col-gt">
      <div class="col-label">Ground Truth</div>
      {gt_html}
    </div>
    <div class="col col-pred">
      <div class="col-label">Predicted</div>
      {est_html}
    </div>
  </div>
</div>"""


def build_html(cards_html: str, title: str, n: int) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<style>
/* ── Tokens ─────────────────────────────────────────────────────────────── */
:root {{
  --bg:          #F2F4F8;
  --surface:     #FFFFFF;
  --border:      #D8DCE8;
  --text:        #1A2035;
  --muted:       #64748B;
  --gt-head:     #EFF4FF;
  --gt-accent:   #2563EB;
  --pred-head:   #FFFBEB;
  --pred-accent: #B45309;
  --iou-good-bg: #DCFCE7; --iou-good-fg: #166534;
  --iou-mid-bg:  #FEF9C3; --iou-mid-fg:  #854D0E;
  --iou-bad-bg:  #FEE2E2; --iou-bad-fg:  #991B1B;
  --delta-pos:   #DC2626;
  --delta-neg:   #2563EB;
  --delta-zero:  #64748B;
  --mono: ui-monospace,"Cascadia Code","Fira Code",monospace;
  --sans: system-ui,-apple-system,sans-serif;
  --radius: 8px;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg:          #0D1424;
    --surface:     #162038;
    --border:      #253050;
    --text:        #DDE4F0;
    --muted:       #8899B8;
    --gt-head:     #1A2D52;
    --gt-accent:   #60A5FA;
    --pred-head:   #2A1F00;
    --pred-accent: #FBB45C;
    --iou-good-bg: #052E16; --iou-good-fg: #86EFAC;
    --iou-mid-bg:  #1C1400; --iou-mid-fg:  #FDE68A;
    --iou-bad-bg:  #1C0A0A; --iou-bad-fg:  #FCA5A5;
    --delta-pos:   #F87171;
    --delta-neg:   #93C5FD;
    --delta-zero:  #8899B8;
  }}
}}
:root[data-theme="light"] {{
  --bg:#F2F4F8; --surface:#FFFFFF; --border:#D8DCE8; --text:#1A2035; --muted:#64748B;
  --gt-head:#EFF4FF; --gt-accent:#2563EB; --pred-head:#FFFBEB; --pred-accent:#B45309;
  --iou-good-bg:#DCFCE7; --iou-good-fg:#166534;
  --iou-mid-bg:#FEF9C3;  --iou-mid-fg:#854D0E;
  --iou-bad-bg:#FEE2E2;  --iou-bad-fg:#991B1B;
  --delta-pos:#DC2626; --delta-neg:#2563EB; --delta-zero:#64748B;
}}
:root[data-theme="dark"] {{
  --bg:#0D1424; --surface:#162038; --border:#253050; --text:#DDE4F0; --muted:#8899B8;
  --gt-head:#1A2D52; --gt-accent:#60A5FA; --pred-head:#2A1F00; --pred-accent:#FBB45C;
  --iou-good-bg:#052E16; --iou-good-fg:#86EFAC;
  --iou-mid-bg:#1C1400;  --iou-mid-fg:#FDE68A;
  --iou-bad-bg:#1C0A0A;  --iou-bad-fg:#FCA5A5;
  --delta-pos:#F87171; --delta-neg:#93C5FD; --delta-zero:#8899B8;
}}

/* ── Reset ───────────────────────────────────────────────────────────────── */
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 13.5px;
  line-height: 1.5;
  padding: 24px 16px 48px;
}}

/* ── Page header ─────────────────────────────────────────────────────────── */
.page-header {{
  max-width: 1100px;
  margin: 0 auto 28px;
  display: flex;
  align-items: baseline;
  gap: 16px;
  flex-wrap: wrap;
}}
.page-title {{
  font-size: 16px;
  font-weight: 700;
  letter-spacing: .02em;
  color: var(--text);
}}
.page-sub {{
  font-size: 12px;
  color: var(--muted);
  font-family: var(--mono);
}}

/* ── Cards ───────────────────────────────────────────────────────────────── */
.cards {{
  max-width: 1100px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 20px;
}}
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
}}

/* ── Card header ─────────────────────────────────────────────────────────── */
.card-header {{
  padding: 14px 16px 12px;
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 6px;
}}
.card-title-row {{
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}}
.sid {{
  font-family: var(--mono);
  font-size: 13px;
  font-weight: 700;
  color: var(--text);
}}
.vid {{
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--muted);
  background: var(--bg);
  padding: 1px 6px;
  border-radius: 4px;
}}
.badge {{
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}}
.iou-good {{ background: var(--iou-good-bg); color: var(--iou-good-fg); }}
.iou-mid  {{ background: var(--iou-mid-bg);  color: var(--iou-mid-fg);  }}
.iou-bad  {{ background: var(--iou-bad-bg);  color: var(--iou-bad-fg);  }}

.yt-btn {{
  margin-left: auto;
  font-size: 12px;
  font-weight: 600;
  color: var(--gt-accent);
  text-decoration: none;
  padding: 3px 10px;
  border: 1px solid var(--gt-accent);
  border-radius: 5px;
  white-space: nowrap;
}}
.yt-btn:hover {{ opacity: .75; }}

.question {{
  font-size: 12.5px;
  color: var(--muted);
  max-width: 80ch;
}}
.card-meta {{
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--muted);
  font-family: var(--mono);
}}
.card-meta b {{ color: var(--text); }}
.sep {{ opacity: .4; }}
.delta-pos  {{ color: var(--delta-pos);  }}
.delta-neg  {{ color: var(--delta-neg);  }}
.delta-zero {{ color: var(--delta-zero); }}

/* ── Card body — two columns ─────────────────────────────────────────────── */
.card-body {{
  display: grid;
  grid-template-columns: 1fr 1fr;
}}
@media (max-width: 680px) {{
  .card-body {{ grid-template-columns: 1fr; }}
}}
.col {{
  padding: 0;
  overflow: hidden;
}}
.col + .col {{
  border-left: 1px solid var(--border);
}}
.col-label {{
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: .08em;
  text-transform: uppercase;
  padding: 8px 14px 6px;
  border-bottom: 1px solid var(--border);
}}
.col-gt   .col-label {{ background: var(--gt-head);   color: var(--gt-accent);   }}
.col-pred .col-label {{ background: var(--pred-head);  color: var(--pred-accent); }}

/* ── Steps table ─────────────────────────────────────────────────────────── */
.steps-wrap {{ overflow-x: auto; }}
.steps {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}}
.steps thead tr {{
  background: var(--bg);
  border-bottom: 1px solid var(--border);
}}
.steps thead th {{
  padding: 5px 10px;
  text-align: left;
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: .05em;
  text-transform: uppercase;
  color: var(--muted);
}}
.steps tbody tr:hover {{ background: var(--bg); }}
.steps tbody tr + tr {{ border-top: 1px solid var(--border); }}
.steps td {{
  padding: 7px 10px;
  vertical-align: top;
}}
td.num {{
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
  width: 24px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}}
td.ts {{
  font-family: var(--mono);
  font-size: 11.5px;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
  width: 52px;
}}
td.cap {{ color: var(--text); line-height: 1.45; }}

.empty {{
  padding: 16px 14px;
  color: var(--muted);
  font-size: 12px;
  font-style: italic;
}}
</style>
</head>
<body>
<div class="page-header">
  <span class="page-title">Step segmentation comparison</span>
  <span class="page-sub">{n} sample{"s" if n != 1 else ""} · {escape(title)}</span>
</div>
<div class="cards">
{cards_html}
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an HTML side-by-side comparison of GT vs predicted steps."
    )
    parser.add_argument("--gt-dir",  required=True,
                        help="Directory of per-sample GT JSON files.")
    parser.add_argument("--est-dir", required=True,
                        help="Directory of per-sample output JSON files (inference results).")
    parser.add_argument("--eval-file", default=None,
                        help="Per-sample evaluation JSON (from compute_evaluation_metrics.py). "
                             "Used for IoU display and --iou-range / --random filtering.")
    parser.add_argument("--sample-ids", nargs="+", type=int, default=None,
                        help="Explicit sample IDs to include.")
    parser.add_argument("--random", type=int, default=None, metavar="N",
                        help="Pick N samples at random (from --eval-file pool if provided, "
                             "else from all GT files in --gt-dir).")
    parser.add_argument("--iou-range", nargs=2, type=float, default=None, metavar=("LOW", "HIGH"),
                        help="Filter to samples with IoU in [LOW, HIGH). Requires --eval-file.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for --random (default: 42).")
    parser.add_argument("--output", default="sample_comparison.html",
                        help="Output HTML file path (default: sample_comparison.html).")
    args = parser.parse_args()

    # ── Load eval file ──────────────────────────────────────────────────────
    iou_map: dict[int, float] = {}
    eval_sample_ids: list[int] = []
    if args.eval_file:
        data = json.loads(Path(args.eval_file).read_text())
        for s in data.get("samples", []):
            sid = int(s["sample_id"])
            iou_map[sid] = float(s["iou"])
            eval_sample_ids.append(sid)

    # ── Determine sample pool ───────────────────────────────────────────────
    if args.sample_ids:
        pool = args.sample_ids
    elif eval_sample_ids:
        pool = eval_sample_ids
    else:
        pool = [
            int(p.stem.split("_")[1])
            for p in sorted(Path(args.gt_dir).glob("sample_*.json"))
        ]

    # ── Filter by IoU range ─────────────────────────────────────────────────
    if args.iou_range:
        lo, hi = args.iou_range
        if not iou_map:
            parser.error("--iou-range requires --eval-file")
        pool = [sid for sid in pool if lo <= iou_map.get(sid, -1) < hi]
        print(f"After IoU filter [{lo}, {hi}): {len(pool)} samples")

    # ── Random subset ───────────────────────────────────────────────────────
    if args.random is not None:
        random.seed(args.seed)
        pool = random.sample(pool, min(args.random, len(pool)))
        pool.sort()

    if not pool:
        print("No samples to display.")
        return

    # ── Build HTML cards ────────────────────────────────────────────────────
    cards: list[str] = []
    missing_gt = missing_est = 0
    for sid in pool:
        gt = load_gt(args.gt_dir, sid)
        if gt is None:
            missing_gt += 1
            print(f"[WARN] GT not found for sample {sid} — skipping.")
            continue
        est = load_est(args.est_dir, sid)
        if est is None:
            missing_est += 1
        cards.append(sample_card(sid, gt, est, iou_map.get(sid)))

    if missing_gt:
        print(f"[WARN] {missing_gt} GT file(s) not found.")
    if missing_est:
        print(f"[WARN] {missing_est} sample(s) have no output file (shown as empty).")

    label = Path(args.eval_file).stem if args.eval_file else Path(args.est_dir).parts[-2]
    html = build_html("\n".join(cards), label, len(cards))

    out = Path(args.output)
    out.write_text(html)
    print(f"Written {len(cards)} sample(s) → {out}")


if __name__ == "__main__":
    main()
