"""Download the YouTube videos of the annotations with yt-dlp.

    pip install yt-dlp
    python preprocessing/download_videos.py --output_dir data/videos
    python preprocessing/reencode_videos.py --video_dir data/videos

Each video is saved as <video_id>.mp4; videos already present are skipped, and the videos that
could not be downloaded are listed in <output_dir>/download_failures.csv. The default format
(best MP4 video stream with M4A audio, merged into MP4) matches the properties of the files used
for the paper: H.264 or AV1 video at the best available resolution, AAC audio. YouTube videos
can be edited or removed over time; compare the downloaded files with data/videos.csv
(duration, SHA-256) to see which differ from the files used for the paper.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_FORMAT = "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"


def video_ids(gt_dirs: list[str]) -> list[str]:
    ids = set()
    for gt_dir in gt_dirs:
        for path in glob.glob(os.path.join(gt_dir, "*.json")):
            with open(path) as f:
                ids.add(json.load(f)["video_id"])
    return sorted(ids)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt_dirs", nargs="+",
                   default=["data/medinstructbench/test", "data/medinstruct10k/train"])
    p.add_argument("--output_dir", default="data/videos")
    p.add_argument("--format", default=DEFAULT_FORMAT, help="yt-dlp format selection.")
    p.add_argument("--cookies", default=None, help="Cookies file for yt-dlp (age-restricted videos).")
    p.add_argument("--sleep", type=float, default=1.0, help="Seconds between downloads.")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = video_ids(args.gt_dirs)
    todo = [v for v in ids if not (out / f"{v}.mp4").exists()]
    print(f"{len(ids)} videos, {len(ids) - len(todo)} already present, {len(todo)} to download")

    failures = []
    for i, vid in enumerate(todo, 1):
        cmd = ["yt-dlp", "-f", args.format, "--merge-output-format", "mp4", "--no-playlist",
               "-o", str(out / f"{vid}.%(ext)s"), f"https://www.youtube.com/watch?v={vid}"]
        if args.cookies:
            cmd[1:1] = ["--cookies", args.cookies]
        result = subprocess.run(cmd, capture_output=True, text=True)
        ok = result.returncode == 0 and (out / f"{vid}.mp4").exists()
        if not ok:
            reason = (result.stderr.strip().splitlines() or ["unknown error"])[-1]
            failures.append({"video_id": vid, "error": reason})
        print(f"[{i}/{len(todo)}] {vid}: {'ok' if ok else 'FAILED'}")
        time.sleep(args.sleep)

    if failures:
        with open(out / "download_failures.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["video_id", "error"])
            w.writeheader()
            w.writerows(failures)
    print(f"{len(todo) - len(failures)} downloaded, {len(failures)} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
