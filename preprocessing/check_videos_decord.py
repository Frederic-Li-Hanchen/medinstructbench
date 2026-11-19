#!/usr/bin/env python3
"""
Check that every video referenced by a GT directory can be opened and decoded with decord
(the reader used by qwen_omni_utils and the baselines), and report its size so that copies on
different machines can be compared.

Usage:
    python3 preprocessing/check_videos_decord.py --gt-dir data/medinstructbench/test \\
        --video-base-dir data/videos --output videos_check.tsv
"""

import argparse
import json
import os
from pathlib import Path


def find_video(video_id: str, base_dirs: list[str]) -> str | None:
    for base in base_dirs:
        for path in [os.path.join(base, f"{video_id}.mp4")] + [
            os.path.join(base, sub, f"{video_id}.mp4") for sub in ("test_dataset", "val_dataset", "train_dataset")
        ]:
            if os.path.exists(path):
                return path
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--video-base-dir", nargs="+", required=True)
    p.add_argument("--output", required=True, help="TSV report: video_id, status, size_bytes, n_frames, fps, path/error")
    args = p.parse_args()

    from decord import VideoReader, cpu

    video_ids = sorted({json.load(open(f))["video_id"] for f in Path(args.gt_dir).glob("*.json")})
    rows, n_bad = [], 0
    for vid in video_ids:
        path = find_video(vid, args.video_base_dir)
        if path is None:
            rows.append((vid, "MISSING", "", "", "", "")); n_bad += 1
            continue
        size = os.path.getsize(path)
        try:
            vr = VideoReader(path, ctx=cpu(0))
            n = len(vr)
            vr.get_batch([0, n // 2, n - 1])  # decode first, middle and last frame
            rows.append((vid, "OK", size, n, round(float(vr.get_avg_fps()), 3), path))
        except Exception as e:
            rows.append((vid, "FAIL", size, "", "", f"{path}  {type(e).__name__}: {str(e)[:200]}")); n_bad += 1

    with open(args.output, "w") as f:
        f.write("video_id\tstatus\tsize_bytes\tn_frames\tfps\tpath_or_error\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    print(f"{len(video_ids)} videos checked, {n_bad} missing/unreadable → {args.output}")
    for r in rows:
        if r[1] != "OK":
            print("  ", "\t".join(str(x) for x in r))


if __name__ == "__main__":
    main()
