"""Targeted re-trim for the 123 upload_failed samples.

Reads judge_output/failed_samples.json, picks out the upload_failed entries,
and re-trims each one from source video at low concurrency (workers=2 by
default) to avoid the I/O/memory pressure that produced corrupted output
in the bulk retrim run.

Includes a strict ffprobe-based decode check — not just metadata, but
actually trying to read frames — to catch the NAL-corruption pattern
that our previous lenient verifier missed.

Pipeline position: optional cleanup step. Run after the main judge pass
has settled. After this script: re-run judge_healthvidqa.py to pick up
the recovered clips.

Usage:
    python retrim_failed_uploads.py \\
        --input HealthVidQA_refined.json \\
        --videos-dir videos \\
        --clips-dir clips \\
        --failed-log judge_output/failed_samples.json \\
        --workers 2
"""

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


_print_lock = threading.Lock()
def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


# --------------------------------------------------------------------------- #
# Strict verify: not just metadata, but actually try to decode frames.
# --------------------------------------------------------------------------- #

def verify_decodes(clip_path):
    """Run ffmpeg in null-output mode to actually decode the clip.

    Catches NAL-level corruption that ffprobe with metadata-only flags
    misses. Slower (~1-3s per clip) but reliable.

    Returns (ok, error_message).
    """
    if not clip_path.exists() or clip_path.stat().st_size == 0:
        return False, "missing or empty"

    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin",
             "-i", str(clip_path), "-f", "null", "-"],
            capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "ffmpeg verify timed out"
    except Exception as exc:
        return False, f"verify exception: {exc}"

    if result.returncode != 0:
        msg = (result.stderr or "").strip().splitlines()
        return False, msg[0] if msg else f"ffmpeg exit {result.returncode}"

    # Look for real corruption indicators in stderr. We tolerate a couple
    # of benign warnings (like the `mmco: unref short failure` we saw
    # earlier — that's noise on otherwise-valid clips).
    stderr = result.stderr or ""
    bad_markers = [
        "Invalid NAL unit size",
        "Error splitting the input into NAL units",
        "non-existing PPS",
        "sps_id",
        "slice type",
        "decode_slice_header error",
        "missing picture in access unit",
    ]
    for marker in bad_markers:
        if marker in stderr:
            # Find the first line containing the marker for the report.
            for line in stderr.splitlines():
                if marker in line:
                    return False, line.strip()[:160]

    return True, ""


# --------------------------------------------------------------------------- #
# Retrim
# --------------------------------------------------------------------------- #

def build_accurate_cmd(src, dst, start, end, max_height):
    vf = (
        f"scale='min({max_height},iw)':'min({max_height},ih)':"
        f"force_original_aspect_ratio=decrease,"
        f"scale='trunc(iw/2)*2:trunc(ih/2)*2'"
    )
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(src),
        "-ss", f"{start:.3f}",
        "-to", f"{end:.3f}",
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        "-f", "mp4",
        str(dst),
    ]


def retrim_one(sample_id, video_id, src_path, dst_path,
               start, end, max_height):
    """Re-trim + strict decode-verify. Returns dict with status.

    Workflow:
      1. Delete the broken clip if present.
      2. ffmpeg into .partial.
      3. STRICT VERIFY (actual decode, not just metadata).
      4. Atomic rename .partial -> final.
    """
    if not src_path.exists():
        return {
            "sample_id": sample_id, "video_id": video_id,
            "status": "failed",
            "error_type": "source_missing",
            "error_message": str(src_path),
        }

    if dst_path.exists():
        try:
            dst_path.unlink()
        except Exception as exc:
            return {
                "sample_id": sample_id, "video_id": video_id,
                "status": "failed",
                "error_type": "unlink_failed",
                "error_message": str(exc),
            }

    tmp_path = dst_path.with_name(dst_path.stem + ".partial" + dst_path.suffix)
    if tmp_path.exists():
        try: tmp_path.unlink()
        except Exception: pass

    try:
        cmd = build_accurate_cmd(src_path, tmp_path, start, end, max_height)
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=600,
        )

        if result.returncode != 0:
            err = (result.stderr or result.stdout or "").strip()
            return {
                "sample_id": sample_id, "video_id": video_id,
                "status": "failed",
                "error_type": "ffmpeg_failed",
                "error_message": (err[:300] or f"exit {result.returncode}"),
            }

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            return {
                "sample_id": sample_id, "video_id": video_id,
                "status": "failed",
                "error_type": "ffmpeg_failed",
                "error_message": "ffmpeg returned 0 but output is empty",
            }

        # STRICT verify — actually decode frames.
        ok, verify_msg = verify_decodes(tmp_path)
        if not ok:
            try: tmp_path.unlink()
            except Exception: pass
            return {
                "sample_id": sample_id, "video_id": video_id,
                "status": "failed",
                "error_type": "verify_failed",
                "error_message": f"decode verify failed: {verify_msg}",
            }

        tmp_path.replace(dst_path)
        return {
            "sample_id": sample_id, "video_id": video_id,
            "status": "ok",
            "size_mb": dst_path.stat().st_size / (1024 ** 2),
            "duration_sec": end - start,
        }

    except subprocess.TimeoutExpired:
        return {
            "sample_id": sample_id, "video_id": video_id,
            "status": "failed",
            "error_type": "timeout",
            "error_message": "ffmpeg timed out (10min)",
        }
    except Exception as exc:
        return {
            "sample_id": sample_id, "video_id": video_id,
            "status": "failed",
            "error_type": "exception",
            "error_message": str(exc)[:300],
        }
    finally:
        if tmp_path.exists():
            try: tmp_path.unlink()
            except Exception: pass


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="HealthVidQA_refined.json")
    ap.add_argument("--videos-dir", required=True,
                    help="Directory containing {video_id}.mp4 source videos.")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing existing {sample_id}.mp4 clips.")
    ap.add_argument("--failed-log", required=True,
                    help="Path to judge_output/failed_samples.json.")
    ap.add_argument("--max-height", type=int, default=720)
    ap.add_argument("--workers", type=int, default=2,
                    help="Concurrent ffmpeg processes. Keep LOW (2-3) — "
                         "high concurrency is what produced the corruption "
                         "in the first place.")
    ap.add_argument("--also-delete-cached-judge", action="store_true",
                    help="If set, also delete the per-sample judge JSON for "
                         "recovered samples, so the judge re-runs them. "
                         "Required if the previous judge pass cached a "
                         "verdict for these (it shouldn't have — they "
                         "should be in failed_samples.json, not "
                         "judge_outputs/ — but use this flag if you find "
                         "stale cache entries).")
    args = ap.parse_args()

    input_path = Path(args.input)
    videos_dir = Path(args.videos_dir)
    clips_dir = Path(args.clips_dir)
    failed_log_path = Path(args.failed_log)
    judge_outputs_dir = failed_log_path.parent / "judge_outputs"

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        sys.exit("ffmpeg/ffprobe not on PATH.")

    # Load HealthVidQA metadata.
    print(f"Loading {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        samples = json.load(f)
    by_id = {s["sample_id"]: s for s in samples}

    # Load the failed log and pick out upload_failed entries.
    print(f"Loading {failed_log_path}")
    with failed_log_path.open("r", encoding="utf-8") as f:
        failed = json.load(f)

    upload_failed_ids = [r["sample_id"] for r in failed
                         if r.get("error_type") == "upload_failed"]
    print(f"   {len(upload_failed_ids)} samples with error_type=upload_failed")

    # Build queue.
    pending = []
    missing_source = 0
    missing_metadata = 0
    for sid in upload_failed_ids:
        meta = by_id.get(sid)
        if meta is None:
            missing_metadata += 1
            continue
        vid = meta.get("video_id")
        start = meta.get("answer_start_second")
        end = meta.get("answer_end_second")
        if vid is None or start is None or end is None or end <= start:
            missing_metadata += 1
            continue
        src_path = videos_dir / f"{vid}.mp4"
        dst_path = clips_dir / f"{sid}.mp4"
        if not src_path.exists():
            missing_source += 1
            continue
        pending.append((sid, vid, src_path, dst_path,
                        float(start), float(end)))

    print(f"   source video missing:   {missing_source}")
    print(f"   metadata missing:       {missing_metadata}")
    print(f"   queued for re-trim:     {len(pending)}")
    if not pending:
        return

    # Optionally clear stale judge cache so the judge re-processes these.
    if args.also_delete_cached_judge:
        cleared = 0
        for sid, *_ in pending:
            p = judge_outputs_dir / f"sample_{sid}.json"
            if p.exists():
                p.unlink()
                cleared += 1
        print(f"   cleared {cleared} stale per-sample judge JSONs")

    print(f"\nRe-trimming with {args.workers} workers (low concurrency to "
          f"avoid corruption), strict decode-verify on each output...\n")

    results = []
    n_ok = n_fail = 0
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(retrim_one, sid, vid, src, dst, st, en,
                        args.max_height): sid
            for (sid, vid, src, dst, st, en) in pending
        }
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                result = {
                    "sample_id": sid, "status": "failed",
                    "error_type": "exception",
                    "error_message": str(exc)[:300],
                }
            results.append(result)
            if result["status"] == "ok":
                n_ok += 1
                safe_print(f"   OK    sample={sid:>6} "
                           f"({result.get('duration_sec', 0):.1f}s, "
                           f"{result.get('size_mb', 0):.1f} MB)")
            else:
                n_fail += 1
                safe_print(f"   FAIL  sample={sid:>6} "
                           f"[{result.get('error_type')}] "
                           f"{result.get('error_message', '')[:80]}")

    elapsed = time.time() - start_time

    # Write a small report.
    report_path = clips_dir / "retrim_failed_uploads_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"Done. Wall time: {elapsed/60:.1f} min")
    print(f"   recovered (OK):    {n_ok}")
    print(f"   still failing:     {n_fail}")
    if n_fail:
        by_type = {}
        for r in results:
            if r["status"] != "ok":
                t = r.get("error_type", "unknown")
                by_type[t] = by_type.get(t, 0) + 1
        print("   failure breakdown:")
        for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
            print(f"      {t}: {c}")
    print(f"   report: {report_path}")
    print("=" * 60)

    if n_ok > 0:
        print("\nNext: re-run judge_healthvidqa.py to pick up the recovered "
              f"clips. The judge will skip samples already in its cache and "
              f"only judge the {n_ok} newly-valid ones.")


if __name__ == "__main__":
    main()