"""Check which videos of the annotations are still publicly available on YouTube.

Uses YouTube's oEmbed endpoint (one light request per video, no download):
  available             the video is public (HTTP 200)
  available_no_embed    the video exists but cannot be embedded (HTTP 401); usually downloadable
  unavailable           removed, private or invalid (HTTP 400, 403 or 404)
  unknown               any other answer or a network error (rerun later)
Age or region restrictions are not detected.

    python preprocessing/check_availability.py --output data/availability.csv
"""

import argparse
import csv
import datetime
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.request

STATUS = {200: "available", 401: "available_no_embed", 400: "unavailable", 403: "unavailable",
          404: "unavailable"}


def check(video_id: str) -> tuple[str, str]:
    url = ("https://www.youtube.com/oembed?format=json&url="
           f"https://www.youtube.com/watch?v={video_id}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (availability check)"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            code = r.status
    except urllib.error.HTTPError as exc:
        code = exc.code
    except Exception as exc:  # network error
        return "unknown", type(exc).__name__
    return STATUS.get(code, "unknown"), str(code)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt_dirs", nargs="+",
                   default=["data/medinstructbench/test", "data/medinstruct10k/train"])
    p.add_argument("--output", default="data/availability.csv")
    p.add_argument("--sleep", type=float, default=0.1, help="Seconds between requests.")
    args = p.parse_args()

    videos = {}
    for gt_dir in args.gt_dirs:
        name = os.path.basename(os.path.normpath(gt_dir))
        for path in glob.glob(os.path.join(gt_dir, "*.json")):
            with open(path) as f:
                gt = json.load(f)
            v = videos.setdefault(gt["video_id"], {"video_id": gt["video_id"], "set": name, "n_clips": 0})
            v["n_clips"] += 1

    date = datetime.date.today().isoformat()
    rows = []
    for i, v in enumerate(sorted(videos.values(), key=lambda v: (v["set"], v["video_id"])), 1):
        status, code = check(v["video_id"])
        rows.append({**v, "status": status, "http": code, "checked": date})
        if i % 250 == 0:
            print(f"  {i}/{len(videos)} checked")
        time.sleep(args.sleep)

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "set", "n_clips", "status", "http", "checked"])
        w.writeheader()
        w.writerows(rows)
    for s in ("test", "train"):
        sub = [r for r in rows if r["set"] == s]
        if not sub:
            continue
        counts = {k: sum(r["status"] == k for r in sub) for k in
                  ("available", "available_no_embed", "unavailable", "unknown")}
        clips = sum(r["n_clips"] for r in sub)
        lost = sum(r["n_clips"] for r in sub if r["status"] == "unavailable")
        print(f"{s}: {len(sub)} videos {counts}; clips of unavailable videos: {lost} of {clips}")
    print(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
