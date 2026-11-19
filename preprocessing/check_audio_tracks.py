#!/usr/bin/env python3
"""
Audio quality check for the training/test videos.

Two levels:
  videos   every .mp4 in --video-dirs: audio stream present, audio duration vs
           video duration, and (unless --no-decode) a full decode of the audio
           track to catch corrupt packets.
  samples  (with --gt-dir) the exact skip rules of the data loader
           (training/dataset.py, audio/audio-visual modes): segment < 0.5 s,
           audio track ending before the segment end, no audio packets inside
           the segment. Reports the reason per sample, so the "N sample(s)
           skipped" warning of the training logs can be broken down.

Usage:
    python3 preprocessing/check_audio_tracks.py --video-dirs data/videos \\
        --gt-dir data/medinstruct10k/train --output-prefix output/audio_check
    # → output/audio_check_videos.tsv, output/audio_check_samples.tsv
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grpo_rl"))
from dataset import _audio_track_duration, _find_video, _has_audio_at_time, _ts_to_sec  # noqa: E402

MIN_AUDIO_SEC = 0.5     # same thresholds as dataset.py
TRACK_TOLERANCE = 0.1
SHORT_AUDIO_GAP = 1.0   # video-level: audio this much shorter than the video is reported


# =========================================================================
# Video level
# =========================================================================

def probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,duration:format=duration",
         "-of", "json", path],
        capture_output=True, text=True, timeout=60,
    )
    return json.loads(out.stdout or "{}")


def check_video(args: tuple[str, bool]) -> dict:
    path, decode = args
    row = {"video_id": Path(path).stem, "path": path, "status": "OK", "video_codec": "", "audio_codec": "",
           "video_dur": "", "audio_dur": "", "detail": ""}
    try:
        info = probe(path)
    except Exception as e:
        row.update(status="PROBE_ERROR", detail=f"{type(e).__name__}: {e}")
        return row
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt_dur = info.get("format", {}).get("duration")
    vdur = (v or {}).get("duration") or fmt_dur
    row["video_codec"] = (v or {}).get("codec_name", "")
    row["video_dur"] = f"{float(vdur):.2f}" if vdur not in (None, "N/A") else ""
    if a is None:
        row.update(status="NO_AUDIO_STREAM")
        return row
    row["audio_codec"] = a.get("codec_name", "")
    adur = a.get("duration")
    if adur in (None, "N/A"):
        row.update(status="NO_AUDIO_DURATION")
        return row
    row["audio_dur"] = f"{float(adur):.2f}"
    if row["video_dur"] and float(adur) < float(row["video_dur"]) - SHORT_AUDIO_GAP:
        row.update(status="AUDIO_SHORTER_THAN_VIDEO",
                   detail=f"audio ends {float(row['video_dur']) - float(adur):.1f}s before the video")
    if decode:
        try:
            dec = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-f", "null", "-"],
                                 capture_output=True, text=True, timeout=600)
            err = dec.stderr.strip()
            if dec.returncode != 0 or err:
                n = len(err.splitlines())
                row.update(status="AUDIO_DECODE_ERRORS" if row["status"] == "OK" else row["status"],
                           detail=(row["detail"] + " | " if row["detail"] else "")
                           + f"{n} decoder message(s): {err.splitlines()[0][:150] if err else 'exit ' + str(dec.returncode)}")
        except subprocess.TimeoutExpired:
            row.update(status="AUDIO_DECODE_TIMEOUT")
    return row


# =========================================================================
# Sample level (mirrors StepDataset._load for modal a / av)
# =========================================================================

def check_sample(args: tuple[str, list[str]]) -> dict:
    gt_path, video_dirs = args
    gt = json.load(open(gt_path))
    s, e = _ts_to_sec(gt["segment_start"]), _ts_to_sec(gt["segment_end"])
    row = {"sample_id": gt["sample_id"], "video_id": gt["video_id"], "segment_start": gt["segment_start"],
           "segment_end": gt["segment_end"], "video_length": gt.get("video_length", ""), "status": "OK",
           "audio_dur": "", "detail": ""}
    path = _find_video(gt["video_id"], video_dirs)
    if path is None:
        row["status"] = "VIDEO_NOT_FOUND"
        return row
    if e - s < MIN_AUDIO_SEC:
        row.update(status="SEGMENT_TOO_SHORT", detail=f"{e - s:.2f}s")
        return row
    track = _audio_track_duration(path)
    row["audio_dur"] = f"{track:.2f}" if track is not None else ""
    if track is not None and track < e - TRACK_TOLERANCE:
        label = ""
        if gt.get("video_length") not in (None, ""):
            label = f"; label video_length {gt['video_length']}s"
        row.update(status="TRACK_ENDS_BEFORE_SEGMENT", detail=f"audio ends {e - track:.2f}s before segment end{label}")
        return row
    if not _has_audio_at_time(path, s, e):
        row["status"] = "NO_AUDIO_PACKETS_IN_SEGMENT"
    return row


# =========================================================================
# Main
# =========================================================================

def write_tsv(rows: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        f.write("\t".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write("\t".join(str(v) for v in r.values()) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--video-dirs", nargs="+", required=True, help="Directories whose .mp4 files are checked.")
    p.add_argument("--gt-dir", default=None, help="Optional GT directory for the per-sample check.")
    p.add_argument("--sample-video-dirs", nargs="+", default=None,
                   help="Video search order for the per-sample check (default: --video-dirs).")
    p.add_argument("--no-decode", action="store_true", help="Skip the full audio decode (faster).")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output-prefix", required=True)
    args = p.parse_args()

    out = Path(args.output_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)

    videos = sorted(str(f) for d in args.video_dirs for f in Path(d).glob("*.mp4"))
    print(f"Checking {len(videos)} videos ({'probe only' if args.no_decode else 'probe + full audio decode'}) …",
          flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        vrows = list(ex.map(check_video, [(v, not args.no_decode) for v in videos], chunksize=4))
    write_tsv(vrows, Path(f"{out}_videos.tsv"))
    vc = Counter(r["status"] for r in vrows)
    print(f"\n== Videos ({len(vrows)}) ==")
    for k, n in vc.most_common():
        print(f"  {k:28s} {n:5d}")
    print("  video codecs:", dict(Counter(r["video_codec"] for r in vrows).most_common()))
    print("  audio codecs:", dict(Counter(r["audio_codec"] for r in vrows).most_common()))

    if args.gt_dir:
        gts = sorted(str(f) for f in Path(args.gt_dir).glob("*.json"))
        vdirs = args.sample_video_dirs or args.video_dirs
        print(f"\nChecking {len(gts)} samples with the data loader's rules …", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            srows = list(ex.map(check_sample, [(g, vdirs) for g in gts], chunksize=16))
        write_tsv(srows, Path(f"{out}_samples.tsv"))
        sc = Counter(r["status"] for r in srows)
        skipped = sum(n for k, n in sc.items() if k not in ("OK", "VIDEO_NOT_FOUND"))
        bad_videos = {r["video_id"] for r in srows if r["status"] not in ("OK", "VIDEO_NOT_FOUND")}
        print(f"\n== Samples ({len(srows)}) ==")
        for k, n in sc.most_common():
            print(f"  {k:28s} {n:5d}")
        print(f"  → {skipped} sample(s) would be skipped in audio / audio-visual training, "
              f"from {len(bad_videos)} video(s)")

    print(f"\nReports: {out}_videos.tsv" + (f", {out}_samples.tsv" if args.gt_dir else ""))


if __name__ == "__main__":
    main()
