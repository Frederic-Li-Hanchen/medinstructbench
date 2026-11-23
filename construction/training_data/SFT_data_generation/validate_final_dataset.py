"""
Structural + consistency validator for the FINAL HealthVidQA dataset
(absolute-timeline records). Catches the classes of defect a content-quality
judge can miss: coverage gaps, continuity breaks, degenerate steps, empty/
missing fields, duplicates, meta mismatches, and content-sanity flags.

Reports every issue grouped by type. Nothing is mutated; this is read-only.
Use --strict-style to also flag non-imperative captions (softer signal).

Usage:
    python validate_final_dataset.py \\
        --dataset SFT_data_generation/final_train_dataset/ground_truth_absolute.json \\
        --meta share/HealthVidQA_accepted.json
"""
import argparse, json, re
from collections import Counter, defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="ground_truth_absolute.json (absolute-time records).")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--tolerance", type=int, default=2,
                    help="±seconds tolerance for boundary/coverage checks.")
    ap.add_argument("--strict-style", action="store_true",
                    help="Also flag captions that don't look imperative.")
    ap.add_argument("--out", default=None,
                    help="Write detailed issues JSON here (default: alongside dataset).")
    args = ap.parse_args()

    recs = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    meta = {str(m["sample_id"]): m
            for m in json.loads(Path(args.meta).read_text(encoding="utf-8"))}

    issues = defaultdict(list)   # issue_type -> [sample_id, ...] (with detail)
    tol = args.tolerance

    seen_ids = Counter()
    step_counts = []

    for rec in recs:
        sid = str(rec.get("sample_id"))
        seen_ids[sid] += 1
        steps = rec.get("steps_list", [])
        step_counts.append(len(steps))

        # ---- field integrity ----
        for f in ("video_id", "video_url", "question",
                  "answer_start_second", "answer_end_second"):
            if rec.get(f) in (None, ""):
                issues["missing_field"].append({"sample_id": sid, "field": f})

        a_start = rec.get("answer_start_second")
        a_end = rec.get("answer_end_second")
        if isinstance(a_start, (int, float)) and isinstance(a_end, (int, float)):
            if a_start >= a_end:
                issues["degenerate_segment"].append(
                    {"sample_id": sid, "start": a_start, "end": a_end})

        # meta cross-check
        m = meta.get(sid)
        if m is None:
            issues["not_in_meta"].append({"sample_id": sid})
        else:
            if a_start != m.get("answer_start_second") or \
               a_end != m.get("answer_end_second"):
                issues["meta_answer_mismatch"].append(
                    {"sample_id": sid, "record": [a_start, a_end],
                     "meta": [m.get("answer_start_second"),
                              m.get("answer_end_second")]})

        # ---- steps present ----
        if not steps:
            issues["empty_steps_list"].append({"sample_id": sid})
            continue
        if len(steps) == 1:
            issues["single_step"].append({"sample_id": sid})

        # gather numeric bounds (absolute seconds)
        def sec(st, *names):
            for n in names:
                if st.get(n) is not None:
                    return st[n]
            return None

        captions = []
        norm = []
        ok_numeric = True
        for i, st in enumerate(steps):
            cap = st.get("step_caption")
            if not cap or not str(cap).strip():
                issues["empty_caption"].append({"sample_id": sid, "index": i})
            captions.append((cap or "").strip().lower())
            s = sec(st, "step_start_second")
            e = sec(st, "step_end_second")
            if s is None or e is None:
                issues["step_missing_times"].append(
                    {"sample_id": sid, "index": i, "keys": list(st.keys())})
                ok_numeric = False
                continue
            if e <= s:
                issues["nonpositive_duration"].append(
                    {"sample_id": sid, "index": i, "start": s, "end": e})
            norm.append((s, e))

        if not ok_numeric or not norm:
            continue

        # ---- timeline integrity (absolute) ----
        # first step should start at the segment start
        if abs(norm[0][0] - a_start) > tol:
            issues["first_step_not_segment_start"].append(
                {"sample_id": sid, "first_start": norm[0][0],
                 "segment_start": a_start})
        # last step should end at the segment end (the 24002 class)
        if abs(norm[-1][1] - a_end) > tol:
            issues["coverage_gap_at_end"].append(
                {"sample_id": sid, "last_end": norm[-1][1],
                 "segment_end": a_end,
                 "uncovered_seconds": a_end - norm[-1][1]})
        # continuity: each start == previous end
        for i in range(1, len(norm)):
            gap = norm[i][0] - norm[i-1][1]
            if gap > tol:
                issues["gap_between_steps"].append(
                    {"sample_id": sid, "between": [i-1, i], "gap_seconds": gap})
            elif gap < -tol:
                issues["overlap_between_steps"].append(
                    {"sample_id": sid, "between": [i-1, i],
                     "overlap_seconds": -gap})
        # steps outside the segment
        for i, (s, e) in enumerate(norm):
            if s < a_start - tol or e > a_end + tol:
                issues["step_outside_segment"].append(
                    {"sample_id": sid, "index": i, "step": [s, e],
                     "segment": [a_start, a_end]})

        # ---- content sanity ----
        dup = [c for c, n in Counter(captions).items() if c and n > 1]
        if dup:
            issues["duplicate_captions_within_sample"].append(
                {"sample_id": sid, "n_dupes": len(dup)})

        if args.strict_style:
            # crude imperative check: first word is a lowercase verb-ish token,
            # not "how", "the", "a", etc.
            for i, st in enumerate(steps):
                cap = (st.get("step_caption") or "").strip()
                first = cap.split()[0].lower() if cap else ""
                if first in ("how", "the", "a", "an", "this", "it", "there"):
                    issues["caption_not_imperative"].append(
                        {"sample_id": sid, "index": i, "caption": cap[:60]})

    # duplicate sample ids
    for sid, n in seen_ids.items():
        if n > 1:
            issues["duplicate_sample_id"].append({"sample_id": sid, "count": n})

    # ---- report ----
    print(f"validated {len(recs)} samples")
    print(f"step-count: min={min(step_counts)} max={max(step_counts)} "
          f"mean={sum(step_counts)/len(step_counts):.2f}")
    print(f"unique sample_ids: {len(seen_ids)}")
    print("\nISSUES (by type):")
    if not issues:
        print("   none — dataset is structurally clean ✅")
    else:
        for k in sorted(issues, key=lambda x: -len(issues[x])):
            print(f"   {k}: {len(issues[k])}")

    out = Path(args.out) if args.out else \
        Path(args.dataset).with_name("validation_issues.json")
    out.write_text(json.dumps(issues, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\ndetailed issues -> {out}")
    # surface a few examples of the most common issue
    if issues:
        worst = max(issues, key=lambda x: len(issues[x]))
        print(f"\nexamples of '{worst}':")
        for ex in issues[worst][:8]:
            print("  ", json.dumps(ex, ensure_ascii=False))


if __name__ == "__main__":
    main()