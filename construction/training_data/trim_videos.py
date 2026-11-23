"""Trim downloaded HealthVidQA videos into per-sample clips using ffmpeg.

For each sample in HealthVidQA_refined.json, cut the source video from
answer_start_second to answer_end_second and write it as
clips/{sample_id}.mp4.

Design:
  - Skip samples whose source video isn't downloaded (only process the
    videos we have on disk).
  - Skip samples whose clip already exists (resume safely).
  - Atomic write: ffmpeg writes to a .partial file, then we rename to the
    final name only on success.  Crash mid-clip leaves no half-finished
    files that look complete.
  - Three trim modes:
      * accurate  — re-encode (frame-accurate, ~10-30s per clip).  Default.
      * fast_padded — stream copy with padding on each side (fast,
        boundaries shifted outward; guarantees the requested range is
        included but adds 1-2 sec of context).
      * fast      — stream copy, no padding (fastest; cuts land on the
        nearest keyframe, which can drift several seconds in EITHER
        direction).
  - Parallel workers (ffmpeg releases the GIL via subprocess; CPU-bound
    work runs concurrently).
  - Failure tracking with categorized errors persisted to failed_clips.json.

Usage:
  python trim_videos.py \
    --input HealthVidQA_refined.json \
    --videos-dir ./videos \
    --output-dir ./clips \
    --workers 4

  # Fast mode with 1-second padding on each side:
  python trim_videos.py ... --mode fast_padded --pad 1.0

  # Test on a small subset:
  python trim_videos.py ... --limit 10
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


# --------------------------------------------------------------------------- #
# Error classification
# --------------------------------------------------------------------------- #

ERROR_PATTERNS = [
    ("source_missing",  ("source video missing",)),
    ("invalid_range",   ("invalid time range", "non-positive duration")),
    ("source_corrupt",  ("invalid data", "moov atom not found",
                         "could not find codec", "no such file")),
    ("ffmpeg_failed",   ("ffmpeg",)),
    ("network",         ("connection", "timeout")),  # unlikely for local files
]


def classify_error(msg):
    m = msg.lower()
    for label, markers in ERROR_PATTERNS:
        for marker in markers:
            if marker in m:
                return label
    return "other"


# --------------------------------------------------------------------------- #
# Trimming
# --------------------------------------------------------------------------- #

_print_lock = threading.Lock()
def safe_print(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


def build_ffmpeg_cmd(src, dst, start, end, mode, pad, max_height):
    """Build the ffmpeg command for a single trim.

    Common flags:
      -y                  overwrite output
      -hide_banner        suppress version header
      -loglevel error     only print actual errors
      -nostdin            don't try to read stdin (matters with subprocess)
    """
    base = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin"]

    if mode == "fast":
        # Stream copy. -ss BEFORE -i is fast seek (uses index, lands on
        # nearest keyframe). Cuts can drift up to several seconds.
        return base + [
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-i", str(src),
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            "-f", "mp4",
            str(dst),
        ]

    if mode == "fast_padded":
        # Stream copy with padding outward — the requested [start, end]
        # window is guaranteed to be inside the output, plus up to `pad`
        # seconds of extra content on each side.
        padded_start = max(0.0, start - pad)
        padded_end = end + pad
        return base + [
            "-ss", f"{padded_start:.3f}",
            "-to", f"{padded_end:.3f}",
            "-i", str(src),
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            "-f", "mp4",
            str(dst),
        ]

    if mode == "accurate":
        # Re-encode for frame-accurate cuts.  -ss AFTER -i forces ffmpeg
        # to decode up to `start` and discard, then encode from there.
        # This is the only way to get an exact start time.
        #
        # H.264 + AAC in mp4 is the broadest-compatibility output.
        # CRF 23 is visually transparent for most content; bump lower
        # for higher quality, higher for smaller files.
        #
        # Scale filter:
        #   1) First scale: cap so neither dim exceeds max_height, preserve
        #      aspect ratio, NEVER upscale (force_original_aspect_ratio=
        #      decrease + the min(...) bounds).  We use a square bounding
        #      box (max_height x max_height) so a portrait 9:16 video at
        #      max_height=720 ends up 405x720, NOT 1280x720.
        #   2) Second scale: round both dims to a multiple of 2.  libx264
        #      requires both dims to be even (chroma subsampling).  Without
        #      this, a 405-wide portrait clip causes "width not divisible
        #      by 2" and the encode aborts.
        vf = (
            f"scale='min({max_height},iw)':'min({max_height},ih)':"
            f"force_original_aspect_ratio=decrease,"
            f"scale='trunc(iw/2)*2:trunc(ih/2)*2'"
        )
        return base + [
            "-i", str(src),
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",  # broadest compatibility
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",  # web-friendly; metadata at front
            "-f", "mp4",
            str(dst),
        ]
        return base + [
            "-i", str(src),
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",  # broadest compatibility
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",  # web-friendly; metadata at front
            "-f", "mp4",
            str(dst),
        ]
        return base + [
            "-i", str(src),
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",  # broadest compatibility
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",  # web-friendly; metadata at front
            "-f", "mp4",
            str(dst),
        ]

    raise ValueError(f"unknown mode: {mode}")


def trim_one(sample_id, video_id, src_path, dst_path, start, end,
             mode, pad, max_height):
    """Trim one sample. Returns dict with status info."""
    if dst_path.exists():
        return {"sample_id": sample_id, "status": "skipped_exists"}

    if not src_path.exists():
        return {
            "sample_id": sample_id,
            "video_id": video_id,
            "status": "skipped_no_source",
        }

    if end <= start:
        return {
            "sample_id": sample_id,
            "video_id": video_id,
            "status": "failed",
            "error_type": "invalid_range",
            "error_message": f"non-positive duration: start={start}, end={end}",
        }

    # Atomic write: build into a temp file, rename on success.
    # We keep `.mp4` as the FINAL extension because ffmpeg auto-detects
    # output format from the trailing extension. Earlier versions used
    # `<id>.mp4.partial` which made ffmpeg fail with "Unable to choose an
    # output format for ...partial".
    tmp_path = dst_path.with_name(dst_path.stem + ".partial" + dst_path.suffix)
    if tmp_path.exists():
        try:
            tmp_path.unlink()
        except Exception:
            pass

    try:
        cmd = build_ffmpeg_cmd(
            src_path, tmp_path, start, end, mode, pad, max_height
        )
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,  # 10 min cap per clip
        )

        if result.returncode != 0:
            err = (result.stderr or result.stdout or "").strip()
            if not err:
                err = f"ffmpeg exit code {result.returncode}"
            return {
                "sample_id": sample_id,
                "video_id": video_id,
                "status": "failed",
                "error_type": classify_error(err),
                "error_message": err[:500],
            }

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            return {
                "sample_id": sample_id,
                "video_id": video_id,
                "status": "failed",
                "error_type": "ffmpeg_failed",
                "error_message": "ffmpeg returned 0 but output is empty/missing",
            }

        # Atomic move into place.
        tmp_path.replace(dst_path)
        return {
            "sample_id": sample_id,
            "video_id": video_id,
            "status": "ok",
            "size_mb": dst_path.stat().st_size / (1024 ** 2),
            "duration_sec": end - start,
        }

    except subprocess.TimeoutExpired:
        return {
            "sample_id": sample_id,
            "video_id": video_id,
            "status": "failed",
            "error_type": "timeout",
            "error_message": "ffmpeg timed out (10min)",
        }
    except Exception as exc:
        return {
            "sample_id": sample_id,
            "video_id": video_id,
            "status": "failed",
            "error_type": classify_error(str(exc)),
            "error_message": str(exc)[:500],
        }
    finally:
        # Clean up partial file if it still exists.
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def save_failures(failed_path, failures):
    failed_path.parent.mkdir(parents=True, exist_ok=True)
    with failed_path.open("w", encoding="utf-8") as f:
        json.dump(list(failures.values()), f, indent=2, ensure_ascii=False)


def load_existing_failures(failed_path):
    if not failed_path.exists():
        return {}
    try:
        with failed_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        # sample_id is the unique key.
        return {r["sample_id"]: r for r in data if "sample_id" in r}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="HealthVidQA_refined.json")
    ap.add_argument("--videos-dir", required=True,
                    help="Directory containing {video_id}.mp4 source videos.")
    ap.add_argument("--output-dir", required=True,
                    help="Directory to write {sample_id}.mp4 clips into.")
    ap.add_argument("--mode", choices=["accurate", "fast_padded", "fast"],
                    default="accurate",
                    help="Trim mode. 'accurate' re-encodes for exact "
                         "frame-accurate cuts (recommended for QA data, "
                         "default). 'fast_padded' uses stream copy with "
                         "padding to guarantee the requested range is "
                         "included (fast, slight overshoot). 'fast' uses "
                         "stream copy with no padding (fastest, boundaries "
                         "drift to nearest keyframe).")
    ap.add_argument("--pad", type=float, default=1.0,
                    help="Seconds of padding on each side for fast_padded "
                         "mode. Default: 1.0.")
    ap.add_argument("--max-height", type=int, default=720,
                    help="Max output video height for accurate mode. "
                         "Default: 720.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Concurrent ffmpeg processes. Tune to your CPU "
                         "core count. Default: 4.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N pending samples (for "
                         "testing).")
    ap.add_argument("--flush-every", type=int, default=200,
                    help="Persist failure log every N completed samples.")
    args = ap.parse_args()

    input_path = Path(args.input)
    videos_dir = Path(args.videos_dir)
    output_dir = Path(args.output_dir)
    failed_path = output_dir / "failed_clips.json"

    output_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH. Install via: apt-get install ffmpeg")

    print(f"Loading: {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        samples = json.load(f)
    print(f"   {len(samples)} samples in dataset.")

    # Build the pending list, applying the two skip rules:
    #   1. Skip if {sample_id}.mp4 already exists in output dir.
    #   2. Skip if {video_id}.mp4 source is not on disk.
    n_already = 0
    n_no_source = 0
    n_bad_range = 0
    pending = []
    for s in samples:
        sid = s.get("sample_id")
        vid = s.get("video_id")
        start = s.get("answer_start_second")
        end = s.get("answer_end_second")
        if sid is None or vid is None or start is None or end is None:
            continue

        dst_path = output_dir / f"{sid}.mp4"
        if dst_path.exists():
            n_already += 1
            continue
        src_path = videos_dir / f"{vid}.mp4"
        if not src_path.exists():
            n_no_source += 1
            continue
        if end <= start:
            n_bad_range += 1
            continue
        pending.append((sid, vid, src_path, dst_path, float(start), float(end)))

    print(f"   {n_already} clips already on disk (skip).")
    print(f"   {n_no_source} samples have no downloaded source video (skip).")
    if n_bad_range:
        print(f"   {n_bad_range} samples have invalid time ranges (skip).")
    print(f"   {len(pending)} clips to produce.")

    if args.limit is not None:
        pending = pending[:args.limit]
        print(f"   --limit {args.limit}: trimmed to {len(pending)}")

    if not pending:
        print("Nothing to do.")
        return

    failures = load_existing_failures(failed_path)

    print(f"\nMode: {args.mode}", end="")
    if args.mode == "fast_padded":
        print(f" (pad={args.pad}s on each side)", end="")
    elif args.mode == "accurate":
        print(f" (max-height {args.max_height}p)", end="")
    print(f"\nWorkers: {args.workers}")
    print(f"Output: {output_dir}\n")

    n_ok = n_fail = completed = 0
    bytes_written = 0
    start_time = time.time()

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    trim_one, sid, vid, src, dst, st, en,
                    args.mode, args.pad, args.max_height,
                ): sid
                for (sid, vid, src, dst, st, en) in pending
            }

            for fut in as_completed(futures):
                sid = futures[fut]
                try:
                    result = fut.result()
                except Exception as exc:
                    result = {
                        "sample_id": sid,
                        "status": "failed",
                        "error_type": "exception",
                        "error_message": str(exc)[:500],
                    }

                completed += 1
                status = result["status"]
                if status == "ok":
                    n_ok += 1
                    bytes_written += int(result.get("size_mb", 0) * 1024 * 1024)
                    failures.pop(sid, None)
                    if completed % 50 == 0 or completed <= 5:
                        safe_print(
                            f"   [{completed}/{len(pending)}] OK sample={sid} "
                            f"vid={result.get('video_id')} "
                            f"({result.get('duration_sec', 0):.1f}s, "
                            f"{result.get('size_mb', 0):.1f} MB)"
                        )
                elif status == "skipped_exists":
                    failures.pop(sid, None)
                else:
                    n_fail += 1
                    failures[sid] = result
                    safe_print(
                        f"   [{completed}/{len(pending)}] FAIL sample={sid} "
                        f"[{result.get('error_type')}] "
                        f"{result.get('error_message', '')[:120]}"
                    )

                if completed % args.flush_every == 0:
                    save_failures(failed_path, failures)
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta_min = ((len(pending) - completed) / rate / 60) if rate > 0 else 0
                    safe_print(
                        f"   [progress] ok={n_ok} fail={n_fail} "
                        f"rate={rate:.1f}/s eta={eta_min:.0f}min"
                    )
    except KeyboardInterrupt:
        safe_print("\nInterrupted. Persisting state...")
    finally:
        save_failures(failed_path, failures)

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Done. Wall time: {elapsed/60:.1f} min")
    print(f"  Successful clips: {n_ok}")
    print(f"  Failed:           {n_fail}")
    print(f"  Output bytes:     {bytes_written / (1024**3):.2f} GB")
    if failures:
        by_type = {}
        for r in failures.values():
            t = r.get("error_type", "unknown")
            by_type[t] = by_type.get(t, 0) + 1
        print("\nFailure breakdown:")
        for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
            print(f"    {t}: {c}")
        print(f"\n  Failure log: {failed_path}")


if __name__ == "__main__":
    main()