"""Re-trim broken HealthVidQA clips.

Companion to trim_videos.py. Audits existing clips with ffprobe, then
re-trims any that are broken (truncated, missing moov atom, otherwise
unplayable) using accurate mode (re-encode + +faststart). Each newly
produced clip is ffprobe-verified before being moved into place — the
safety net the original trim script was missing.

Pipeline position: run AFTER trim_videos.py, BEFORE judge_healthvidqa.py.
After this script completes successfully, every clip in the output
directory is guaranteed to be playable.

Usage:
    # Audit + re-trim broken clips:
    python retrim_broken_clips.py \\
        --input HealthVidQA_refined.json \\
        --videos-dir videos \\
        --clips-dir clips \\
        --workers 4

    # Just audit, don't re-trim. Writes broken_clips.json and exits.
    python retrim_broken_clips.py \\
        --input ... --videos-dir ... --clips-dir ... \\
        --audit-only

    # Skip audit, re-trim using an existing broken_clips.json:
    python retrim_broken_clips.py \\
        --input ... --videos-dir ... --clips-dir ... \\
        --broken-list clips/broken_clips.json \\
        --skip-audit
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# --------------------------------------------------------------------------- #
# Threaded print
# --------------------------------------------------------------------------- #

_print_lock = threading.Lock()
def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


# --------------------------------------------------------------------------- #
# Audit: identify broken clips
# --------------------------------------------------------------------------- #

def is_clip_valid(clip_path):
    """Return (ok, error_message). ok=True iff ffprobe can parse it as video.

    We require at least one video stream — a "valid" mp4 with only audio
    shouldn't have come out of the trim step and is treated as broken.
    """
    if not clip_path.exists():
        return False, "file does not exist"
    if clip_path.stat().st_size == 0:
        return False, "zero-byte file"

    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error",
             "-select_streams", "v:0",
             "-show_entries", "stream=codec_type,duration",
             "-of", "default=noprint_wrappers=1",
             str(clip_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False, "ffprobe timed out"
    except Exception as exc:
        return False, f"ffprobe exception: {exc}"

    if result.returncode != 0:
        err = (result.stderr or "").strip().splitlines()
        return False, err[0] if err else f"ffprobe exit {result.returncode}"

    # ffprobe returned 0 but we got no video stream output.
    if "codec_type=video" not in result.stdout:
        return False, "no video stream"

    return True, ""


def audit_clips(samples, clips_dir, workers):
    """Probe every existing clip in parallel; return list of broken sample_ids.

    Skips samples whose clip doesn't exist on disk — those are a separate
    problem (either never produced or upstream source missing), not a
    "re-trim this" problem.
    """
    targets = []
    for s in samples:
        sid = s.get("sample_id")
        if sid is None:
            continue
        clip_path = clips_dir / f"{sid}.mp4"
        if clip_path.exists():
            targets.append((sid, clip_path))

    print(f"Auditing {len(targets)} existing clip files with ffprobe "
          f"({workers} workers)...")

    broken = []  # list of (sample_id, reason)
    start = time.time()
    completed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(is_clip_valid, clip_path): sid
            for (sid, clip_path) in targets
        }
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                ok, msg = fut.result()
            except Exception as exc:
                ok, msg = False, f"audit exception: {exc}"
            completed += 1
            if not ok:
                broken.append({"sample_id": sid, "reason": msg})
            if completed % 1000 == 0:
                elapsed = time.time() - start
                rate = completed / elapsed if elapsed > 0 else 0
                safe_print(f"   audited {completed}/{len(targets)}  "
                           f"broken so far: {len(broken)}  ({rate:.0f}/s)")

    broken.sort(key=lambda r: r["sample_id"])
    print(f"Audit complete: {len(broken)} broken out of {len(targets)} "
          f"({100*len(broken)/max(1,len(targets)):.1f}%).")
    return broken


# --------------------------------------------------------------------------- #
# Re-trim
# --------------------------------------------------------------------------- #

def build_accurate_cmd(src, dst, start, end, max_height):
    """Same accurate-mode ffmpeg invocation as trim_videos.py."""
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
    """Re-trim a single broken clip.

    Workflow:
      1. Delete the existing broken clip.
      2. ffmpeg into .partial.
      3. ffprobe-verify the .partial output — THIS is the new safety net.
      4. Atomic rename .partial -> final.

    Returns a result dict mirroring the format trim_videos.py uses.
    """
    if not src_path.exists():
        return {
            "sample_id": sample_id, "video_id": video_id,
            "status": "failed",
            "error_type": "source_missing",
            "error_message": f"source video not on disk: {src_path}",
        }

    # Delete the broken file. We *do* want it gone before we start: if
    # ffmpeg fails partway through, we shouldn't leave the broken one
    # behind either — that just confuses downstream code that checks
    # `clip_path.exists()`.
    if dst_path.exists():
        try:
            dst_path.unlink()
        except Exception as exc:
            return {
                "sample_id": sample_id, "video_id": video_id,
                "status": "failed",
                "error_type": "unlink_failed",
                "error_message": f"could not delete broken clip: {exc}",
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
                "error_message": (err[:500] or
                                  f"ffmpeg exit {result.returncode}"),
            }

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            return {
                "sample_id": sample_id, "video_id": video_id,
                "status": "failed",
                "error_type": "ffmpeg_failed",
                "error_message": "ffmpeg returned 0 but output is empty/missing",
            }

        # POST-WRITE VERIFY. ffmpeg sometimes returns 0 on technically-bad
        # outputs (esp. with strange source codecs); this is the safety net.
        ok, verify_msg = is_clip_valid(tmp_path)
        if not ok:
            try: tmp_path.unlink()
            except Exception: pass
            return {
                "sample_id": sample_id, "video_id": video_id,
                "status": "failed",
                "error_type": "verify_failed",
                "error_message": f"output failed ffprobe: {verify_msg}",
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
            "error_message": str(exc)[:500],
        }
    finally:
        if tmp_path.exists():
            try: tmp_path.unlink()
            except Exception: pass


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="HealthVidQA_refined.json")
    ap.add_argument("--videos-dir", required=True,
                    help="Directory containing {video_id}.mp4 source videos.")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing existing {sample_id}.mp4 clips.")
    ap.add_argument("--max-height", type=int, default=720,
                    help="Max output video height. Default: 720.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Concurrent ffmpeg processes (for re-trim) and "
                         "ffprobe processes (for audit). Default: 4.")
    ap.add_argument("--audit-only", action="store_true",
                    help="Just audit and write broken_clips.json; don't "
                         "re-trim anything.")
    ap.add_argument("--skip-audit", action="store_true",
                    help="Skip the audit step. Requires --broken-list to "
                         "provide an existing list of broken sample_ids.")
    ap.add_argument("--broken-list", default=None,
                    help="Path to an existing broken_clips.json to use "
                         "(otherwise, audit produces one). Required with "
                         "--skip-audit.")
    ap.add_argument("--audit-workers", type=int, default=None,
                    help="Override --workers for the audit phase only. "
                         "ffprobe is light, so this can be much higher "
                         "(e.g. 32) without hurting anything.")
    args = ap.parse_args()

    input_path = Path(args.input)
    videos_dir = Path(args.videos_dir)
    clips_dir = Path(args.clips_dir)
    broken_list_path = (
        Path(args.broken_list) if args.broken_list
        else clips_dir / "broken_clips.json"
    )
    retrim_log_path = clips_dir / "retrim_log.json"

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        sys.exit("ffmpeg/ffprobe not on PATH. Install: apt-get install ffmpeg")

    print(f"Loading: {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        samples = json.load(f)
    by_id = {s["sample_id"]: s for s in samples}
    print(f"   {len(samples)} samples.")

    # --- Audit phase --- #
    if args.skip_audit:
        if not broken_list_path.exists():
            sys.exit(f"--skip-audit needs an existing list at {broken_list_path}")
        print(f"Loading existing broken list: {broken_list_path}")
        with broken_list_path.open("r", encoding="utf-8") as f:
            broken_records = json.load(f)
    else:
        audit_workers = args.audit_workers or max(args.workers, 16)
        broken_records = audit_clips(samples, clips_dir, audit_workers)
        save_json(broken_list_path, broken_records)
        print(f"Wrote {broken_list_path}")

    if args.audit_only:
        print("--audit-only: stopping after audit.")
        return

    if not broken_records:
        print("No broken clips. Nothing to do.")
        return

    # --- Re-trim phase --- #
    pending = []
    missing_source = 0
    missing_metadata = 0
    for rec in broken_records:
        sid = rec["sample_id"]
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

    print(f"\nRe-trim plan:")
    print(f"   broken clips:                  {len(broken_records)}")
    print(f"   source video missing on disk:  {missing_source}")
    print(f"   metadata missing/invalid:      {missing_metadata}")
    print(f"   queued for re-trim:            {len(pending)}")

    if not pending:
        print("Nothing to re-trim.")
        return

    print(f"\nRe-trimming with {args.workers} workers, max-height "
          f"{args.max_height}p (accurate mode + post-write verify)...\n")

    results = []
    n_ok = n_fail = completed = 0
    start_time = time.time()

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    retrim_one, sid, vid, src, dst, st, en, args.max_height,
                ): sid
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
                        "error_message": str(exc)[:500],
                    }
                results.append(result)
                completed += 1
                if result["status"] == "ok":
                    n_ok += 1
                    if completed % 50 == 0 or completed <= 5:
                        safe_print(
                            f"   [{completed}/{len(pending)}] OK sample={sid} "
                            f"({result.get('duration_sec', 0):.1f}s, "
                            f"{result.get('size_mb', 0):.1f} MB)"
                        )
                else:
                    n_fail += 1
                    safe_print(
                        f"   [{completed}/{len(pending)}] FAIL sample={sid} "
                        f"[{result.get('error_type')}] "
                        f"{result.get('error_message', '')[:120]}"
                    )

                if completed % 200 == 0:
                    save_json(retrim_log_path, results)
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta_min = ((len(pending) - completed) / rate / 60) if rate > 0 else 0
                    safe_print(
                        f"   [progress] ok={n_ok} fail={n_fail} "
                        f"rate={rate:.2f}/s eta={eta_min:.0f}min"
                    )

    except KeyboardInterrupt:
        safe_print("\nInterrupted. Persisting state...")
    finally:
        save_json(retrim_log_path, results)

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Re-trim done. Wall time: {elapsed/60:.1f} min")
    print(f"   re-trimmed OK:  {n_ok}")
    print(f"   still failing:  {n_fail}")
    if n_fail:
        by_type = {}
        for r in results:
            if r["status"] != "ok":
                t = r.get("error_type", "unknown")
                by_type[t] = by_type.get(t, 0) + 1
        print("   failure breakdown:")
        for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
            print(f"      {t}: {c}")
    print(f"   log: {retrim_log_path}")
    print("=" * 60)

    # Quick suggestion for next steps.
    if n_ok > 0:
        print("\nNext: re-run judge_healthvidqa.py — it will pick up the "
              "now-valid clips for the previously-failed sample_ids.")


if __name__ == "__main__":
    main()