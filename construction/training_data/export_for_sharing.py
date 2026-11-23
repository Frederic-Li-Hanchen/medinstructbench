"""Export accepted HealthVidQA samples and clips for sharing.

Reads the judge's merged log, filters to accepted samples, and produces:
    1. {share-dir}/HealthVidQA_accepted.json  — core fields, original
       sample_ids preserved, both original and final question included.
    2. {share-dir}/clips/{sample_id}.mp4      — copies of accepted clips,
       filenames aligned with sample_ids in the JSON.

Idempotent: re-running skips clips that already exist at the destination
with matching size, and rewrites the JSON each time.

Usage:
    python export_for_sharing.py \\
        --input HealthVidQA_refined.json \\
        --judge-log judge_output/judge_log.json \\
        --clips-dir clips \\
        --share-dir share \\
        --workers 8

    # Dry run — report what would be exported without copying anything:
    python export_for_sharing.py ... --dry-run
"""

import argparse
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


_print_lock = threading.Lock()
def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


def copy_one(sample_id, src_path, dst_path):
    """Copy a single clip. Skip if dst already exists with same size.

    Returns ("copied" | "skipped_exists" | "missing_source" | "failed", info).
    """
    if not src_path.exists():
        return "missing_source", str(src_path)

    if dst_path.exists():
        # Same-size check is a cheap way to detect partial copies from
        # an interrupted previous run. Not cryptographically safe, but
        # good enough for "did this file finish copying."
        try:
            if dst_path.stat().st_size == src_path.stat().st_size:
                return "skipped_exists", None
        except Exception:
            pass
        # Size mismatch — re-copy.
        try: dst_path.unlink()
        except Exception: pass

    # Copy via .partial to avoid leaving half-written files if interrupted.
    tmp_path = dst_path.with_name(dst_path.stem + ".partial" + dst_path.suffix)
    try:
        shutil.copy2(src_path, tmp_path)
        tmp_path.replace(dst_path)
        return "copied", dst_path.stat().st_size
    except Exception as exc:
        try: tmp_path.unlink()
        except Exception: pass
        return "failed", str(exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="HealthVidQA_refined.json (source of input metadata).")
    ap.add_argument("--judge-log", required=True,
                    help="Merged judge_log.json from the judge run.")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing {sample_id}.mp4 clips.")
    ap.add_argument("--share-dir", required=True,
                    help="Destination directory. JSON + clips/ written here.")
    ap.add_argument("--workers", type=int, default=8,
                    help="Concurrent copy workers. Default 8.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Report what would be exported; don't copy or write.")
    args = ap.parse_args()

    input_path = Path(args.input)
    judge_log_path = Path(args.judge_log)
    clips_dir = Path(args.clips_dir)
    share_dir = Path(args.share_dir)
    share_clips_dir = share_dir / "clips"
    share_json_path = share_dir / "HealthVidQA_accepted.json"

    # Load original metadata for the core fields (video_url, video_length).
    print(f"Loading input metadata: {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        input_samples = json.load(f)
    by_id = {s["sample_id"]: s for s in input_samples}
    print(f"   {len(input_samples)} samples in input.")

    # Load judge log and filter to accepted samples.
    print(f"Loading judge log: {judge_log_path}")
    with judge_log_path.open("r", encoding="utf-8") as f:
        judge_log = json.load(f)
    accepted = [r for r in judge_log if r.get("verdict") == "accept"]
    print(f"   {len(accepted)} accepted out of {len(judge_log)} judged.")

    # Build export records and check clip availability.
    export_records = []
    missing_metadata = []
    missing_clip = []
    for rec in accepted:
        sid = rec["sample_id"]
        meta = by_id.get(sid)
        if meta is None:
            missing_metadata.append(sid)
            continue
        clip_path = clips_dir / f"{sid}.mp4"
        if not clip_path.exists():
            missing_clip.append(sid)
            continue

        export_records.append({
            "sample_id":           sid,                       # original id
            "video_id":            meta["video_id"],
            "video_url":           meta.get("video_url"),
            "question_original":   rec.get("question_original"),
            "question_final":      rec.get("question_final"),
            "question_was_rewritten": rec.get("question_was_rewritten"),
            "answer_start_second": meta["answer_start_second"],
            "answer_end_second":   meta["answer_end_second"],
            "video_length":        meta.get("video_length"),
        })

    # Keep the JSON sorted by original sample_id for human readability.
    export_records.sort(key=lambda r: r["sample_id"])

    n_rewritten = sum(1 for r in export_records if r["question_was_rewritten"])
    print(f"\nExport plan:")
    print(f"   accepted samples:               {len(accepted)}")
    print(f"   accepted with both meta & clip: {len(export_records)}")
    print(f"     of which question rewritten:  {n_rewritten}")
    print(f"   accepted but metadata missing:  {len(missing_metadata)}")
    print(f"   accepted but clip missing:      {len(missing_clip)}")
    if missing_clip[:5]:
        print(f"     (first few missing-clip ids: {missing_clip[:5]})")

    if args.dry_run:
        # Show the projected total disk usage so the user can plan.
        total_bytes = 0
        for r in export_records[:1000]:  # sample first 1000 for an estimate
            p = clips_dir / f"{r['sample_id']}.mp4"
            try: total_bytes += p.stat().st_size
            except Exception: pass
        n = min(1000, len(export_records))
        est_total_gb = (total_bytes / max(1, n)) * len(export_records) / (1024**3)
        print(f"\nDry run only. No files written.")
        print(f"   Estimated total clip size: ~{est_total_gb:.1f} GB "
              f"(extrapolated from first {n} samples).")
        return

    if not export_records:
        sys.exit("Nothing to export.")

    share_dir.mkdir(parents=True, exist_ok=True)
    share_clips_dir.mkdir(parents=True, exist_ok=True)

    # Write JSON first so even if copy is interrupted you have the index.
    tmp_json = share_json_path.with_suffix(".json.tmp")
    with tmp_json.open("w", encoding="utf-8") as f:
        json.dump(export_records, f, indent=2, ensure_ascii=False)
    tmp_json.replace(share_json_path)
    print(f"\nWrote {share_json_path}  ({len(export_records)} records)")

    # Copy clips in parallel.
    print(f"\nCopying clips with {args.workers} workers...")
    n_copied = n_skipped = n_failed = 0
    total_bytes_copied = 0
    start_time = time.time()
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for r in export_records:
            sid = r["sample_id"]
            src = clips_dir / f"{sid}.mp4"
            dst = share_clips_dir / f"{sid}.mp4"
            futures[pool.submit(copy_one, sid, src, dst)] = sid

        completed = 0
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                status, info = fut.result()
            except Exception as exc:
                status, info = "failed", str(exc)
            completed += 1

            if status == "copied":
                n_copied += 1
                if isinstance(info, int):
                    total_bytes_copied += info
            elif status == "skipped_exists":
                n_skipped += 1
            else:
                n_failed += 1
                failures.append({"sample_id": sid,
                                 "error_type": status,
                                 "error_message": str(info)[:200]})
                safe_print(f"   FAIL sample={sid} [{status}] {str(info)[:80]}")

            if completed % 500 == 0:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                safe_print(f"   [progress] {completed}/{len(export_records)} "
                           f"copied={n_copied} skipped={n_skipped} "
                           f"failed={n_failed}  ({rate:.0f}/s)")

    elapsed = time.time() - start_time

    # Write a small report.
    if failures:
        report_path = share_dir / "export_failures.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(failures, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"Done. Wall time: {elapsed/60:.1f} min")
    print(f"   newly copied:     {n_copied}")
    print(f"   already existed:  {n_skipped}")
    print(f"   failed:           {n_failed}")
    print(f"   bytes copied:     {total_bytes_copied / (1024**3):.2f} GB")
    print(f"\n   JSON:   {share_json_path}")
    print(f"   Clips:  {share_clips_dir}/")
    if failures:
        print(f"   Failure report: {share_dir / 'export_failures.json'}")
    print("=" * 60)

    # Quick sanity: total share size.
    try:
        total = sum(p.stat().st_size for p in share_clips_dir.glob("*.mp4"))
        print(f"\nTotal share folder size: {total / (1024**3):.2f} GB "
              f"({len(list(share_clips_dir.glob('*.mp4')))} clips)")
    except Exception:
        pass


if __name__ == "__main__":
    main()