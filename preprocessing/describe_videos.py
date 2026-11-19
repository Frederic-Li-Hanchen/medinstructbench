"""List the videos used by the annotations, with the properties of the local files.

One row per video: the set it belongs to, its number of clips, the duration recorded in the
annotations (video_length) and, for the local file, duration, codecs, resolution, frame rate,
size and SHA-256. Run on the files used for the paper, this documents exactly which versions of
the YouTube videos were used (videos may be edited or removed on YouTube over time).

    python preprocessing/describe_videos.py --video_dirs data/videos --output data/videos.csv
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COLUMNS = ["video_id", "set", "n_clips", "annotated_length_s", "status", "duration_s",
           "video_codec", "width", "height", "fps", "audio_codec", "size_bytes", "sha256"]


def find_video(video_id: str, video_dirs: list[str]) -> str | None:
    for d in video_dirs:
        for sub in ("", "test_dataset", "val_dataset", "train_dataset"):
            path = os.path.join(d, sub, f"{video_id}.mp4")
            if os.path.exists(path):
                return path
    return None


def probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate",
                          "-of", "json", path], capture_output=True, text=True, timeout=60)
    info = json.loads(out.stdout or "{}")
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    num, _, den = video.get("r_frame_rate", "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return {"status": "found", "duration_s": f"{float(info.get('format', {}).get('duration', 0)):.2f}",
            "video_codec": video.get("codec_name", ""), "width": video.get("width", ""),
            "height": video.get("height", ""), "fps": f"{fps:.3f}",
            "audio_codec": audio.get("codec_name", "none"), "size_bytes": os.path.getsize(path),
            "sha256": sha.hexdigest()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt_dirs", nargs="+",
                   default=["data/medinstructbench/test", "data/medinstruct10k/train"],
                   help="Annotation folders; the set name is taken from the folder (test/train).")
    p.add_argument("--video_dirs", nargs="+", default=["data/videos"])
    p.add_argument("--output", default="data/videos.csv")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    videos: dict[str, dict] = {}
    for gt_dir in args.gt_dirs:
        name = Path(gt_dir).name
        for path in sorted(glob.glob(os.path.join(gt_dir, "*.json"))):
            with open(path) as f:
                gt = json.load(f)
            v = videos.setdefault(gt["video_id"], {"video_id": gt["video_id"], "set": name,
                                                   "n_clips": 0, "annotated_length_s": ""})
            v["n_clips"] += 1
            if gt.get("video_length") is not None:
                v["annotated_length_s"] = max(int(v["annotated_length_s"] or 0), gt["video_length"])
    print(f"{len(videos)} videos in {', '.join(args.gt_dirs)}")

    def describe(v: dict) -> dict:
        path = find_video(v["video_id"], args.video_dirs)
        if path is None:
            return {**v, "status": "missing"}
        try:
            return {**v, **probe(path)}
        except Exception as exc:  # unreadable file
            return {**v, "status": f"error: {exc}"}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(describe, sorted(videos.values(), key=lambda v: (v["set"], v["video_id"]))))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_found = sum(r["status"] == "found" for r in rows)
    print(f"{n_found} found, {len(rows) - n_found} missing or unreadable -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
