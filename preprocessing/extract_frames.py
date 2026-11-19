"""
Extract the frames of every clip at a fixed rate, as used by training and inference.

Reads the ground-truth JSON files, finds each clip's video and extracts frames with ffmpeg
(called as a subprocess, which avoids PyAV / libswscale issues). Frames are saved as JPEG files:

    <frames_dir>/<video_id>/<start_sec>_<end_sec>/frame_0001.jpg ...

The paper used 0.2 fps (one frame every 5 s). Clips already extracted are skipped.

    python preprocessing/extract_frames.py \\
        --gt_dirs data/medinstructbench/test data/medinstruct10k/train \\
        --video_dirs data/videos --frames_dir data/frames --fps 0.2
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts_to_sec(ts: str) -> float:
    ts = str(ts).strip()
    if ":" in ts:
        parts = ts.split(":", 1)
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


def _find_video(video_id: str, video_dirs: list[str]) -> str | None:
    for d in video_dirs:
        path = os.path.join(d, f"{video_id}.mp4")
        if os.path.exists(path):
            return path
    return None


def frames_dir_for(frames_base: Path, video_id: str, start_sec: float, end_sec: float) -> Path:
    """Return the directory where frames for this clip are stored."""
    return frames_base / video_id / f"{int(start_sec)}_{int(end_sec)}"


def extract_clip(
    video_path: str,
    start_sec: float,
    end_sec: float,
    out_dir: Path,
    fps: float,
) -> int:
    """
    Extract frames from [start_sec, end_sec] at `fps` into out_dir.
    Returns the number of frames written.
    Skips silently if frames already exist.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        existing = sorted(out_dir.glob("frame_*.jpg"))
    except PermissionError:
        existing = []
    if existing:
        return len(existing)

    duration = end_sec - start_sec
    cmd = [
        "ffmpeg",
        "-loglevel", "error",
        "-ss", str(start_sec),
        "-t", str(duration),
        "-i", video_path,
        "-vf", f"fps={fps}",
        "-q:v", "2",           # JPEG quality (2 = high, 31 = low)
        str(out_dir / "frame_%04d.jpg"),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] ffmpeg failed for {video_path} [{start_sec:.1f}, {end_sec:.1f}]:",
              file=sys.stderr)
        print(f"  {result.stderr.strip()}", file=sys.stderr)
        return 0

    written = len(sorted(out_dir.glob("frame_*.jpg")))

    # If the segment is shorter than 1/fps (e.g. < 5 s at 0.2 FPS), ffmpeg writes
    # 0 frames but exits with code 0, leaving an empty directory.  Force-extract
    # one frame from the midpoint so the inference fallback always has something.
    if written == 0:
        mid_sec = (start_sec + end_sec) / 2
        cmd_single = [
            "ffmpeg", "-loglevel", "error",
            "-ss", str(mid_sec),
            "-i", video_path,
            "-vframes", "1",
            "-q:v", "2",
            str(out_dir / "frame_0001.jpg"),
        ]
        r2 = subprocess.run(cmd_single, capture_output=True, text=True)
        if r2.returncode == 0:
            written = len(sorted(out_dir.glob("frame_*.jpg")))
            print(f"  [WARN] Short segment ({duration:.1f}s < {1/fps:.1f}s per frame): "
                  f"forced 1 midpoint frame for {Path(video_path).stem} [{start_sec:.0f}s–{end_sec:.0f}s].",
                  file=sys.stderr)
        else:
            print(f"  [ERROR] Could not extract even 1 frame for {video_path} "
                  f"[{start_sec:.1f}, {end_sec:.1f}]: {r2.stderr.strip()}", file=sys.stderr)

    return written


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract the frames of every clip.")
    parser.add_argument(
        "--gt_dirs", nargs="+",
        default=["data/medinstructbench/test", "data/medinstruct10k/train"],
        help="GT JSON directories (default: test and training sets)",
    )
    parser.add_argument(
        "--video_dirs", nargs="+", default=["data/videos"],
        help="Video directories searched for <video_id>.mp4 (default: data/videos)",
    )
    parser.add_argument(
        "--frames_dir", default="data/frames",
        help="Output base directory for extracted frames (default: data/frames)",
    )
    parser.add_argument(
        "--fps", type=float, default=0.2,
        help="Frames per second to extract (default: 0.2)",
    )
    args = parser.parse_args()

    frames_base = Path(args.frames_dir)

    # Collect all GT JSON files
    gt_files: list[str] = []
    for gt_dir in args.gt_dirs:
        found = sorted(glob.glob(os.path.join(gt_dir, "*.json")))
        gt_files.extend(found)
    print(f"Found {len(gt_files)} GT files across {len(args.gt_dirs)} directory/ies.")

    n_ok = n_skip = n_missing = n_error = 0

    for i, gt_path in enumerate(gt_files, 1):
        with open(gt_path) as f:
            gt = json.load(f)

        video_id = gt["video_id"]
        start_sec = _ts_to_sec(gt["segment_start"])
        end_sec = _ts_to_sec(gt["segment_end"])

        video_path = _find_video(video_id, args.video_dirs)
        if video_path is None:
            print(f"[{i}/{len(gt_files)}] MISSING video for {video_id} — skipping.")
            n_missing += 1
            continue

        out_dir = frames_dir_for(frames_base, video_id, start_sec, end_sec)

        # Already done?  Path.exists() raises PermissionError on Python 3.11 when
        # a parent directory lacks the execute bit (e.g. created inside a container
        # with a restrictive umask).  Try to restore the execute bit on the parent
        # (only needs execute on *its* parent, i.e. frames_base) and retry once.
        try:
            already_done = out_dir.exists() and list(out_dir.glob("frame_*.jpg"))
        except PermissionError:
            try:
                out_dir.parent.chmod(0o755)
                already_done = out_dir.exists() and list(out_dir.glob("frame_*.jpg"))
            except (PermissionError, OSError) as perm_err:
                print(f"[{i}/{len(gt_files)}] PERMISSION DENIED (cannot repair): "
                      f"{out_dir} — {perm_err}", file=sys.stderr)
                n_skip += 1
                continue
        if already_done:
            n_skip += 1
            if i % 100 == 0:
                print(f"[{i}/{len(gt_files)}] {video_id} [{start_sec:.0f}s–{end_sec:.0f}s] "
                      f"already extracted, skipping.")
            continue

        n_frames = extract_clip(video_path, start_sec, end_sec, out_dir, args.fps)
        if n_frames == 0:
            n_error += 1
            print(f"[{i}/{len(gt_files)}] ERROR: 0 frames extracted for "
                  f"{video_id} [{start_sec:.0f}s–{end_sec:.0f}s].")
        else:
            n_ok += 1
            print(f"[{i}/{len(gt_files)}] {video_id} [{start_sec:.0f}s–{end_sec:.0f}s] "
                  f"→ {n_frames} frames.")

    print(f"\nDone. extracted={n_ok}  skipped={n_skip}  missing={n_missing}  errors={n_error}")


if __name__ == "__main__":
    main()
