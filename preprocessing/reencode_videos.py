"""Make H.264 copies of the videos that some video readers cannot decode (AV1, VP9, ...).

YouTube serves some videos only in AV1 or VP9. The Qwen2.5-Omni pipeline does not need this step:
frames are extracted with ffmpeg, which decodes them, and the paper's runs used the videos as
downloaded. Some baselines read the videos with decord or torchvision builds without AV1 support;
for them, the paper used H.264 copies made with libx264, preset "fast", CRF 23 (AAC audio
copied, other audio converted to AAC). This script writes such copies to a separate folder,
leaving the downloaded videos unchanged, and links the other videos (symbolic links).

    python preprocessing/reencode_videos.py --video_dir data/videos --output_dir data/videos_h264
    python preprocessing/reencode_videos.py --video_dir data/videos --dry_run   # list only
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def codecs(path: Path) -> tuple[str, str]:
    def first(stream: str) -> str:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream,
                              "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=60)
        return out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
    return first("v:0"), first("a:0")


def reencode(path: Path, audio_codec: str, target: Path) -> bool:
    tmp = target.with_suffix(".reencode.mp4")
    audio = ["-c:a", "copy"] if audio_codec == "aac" else (["-c:a", "aac", "-b:a", "128k"]
                                                           if audio_codec else ["-an"])
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
           "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
           *audio, "-movflags", "+faststart", str(tmp)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        print(f"  FAILED: {result.stderr.strip()[-300:]}")
        return False
    os.replace(tmp, target)
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--video_dir", default="data/videos")
    p.add_argument("--output_dir", default="data/videos_h264")
    p.add_argument("--dry_run", action="store_true", help="Only list the videos to re-encode.")
    args = p.parse_args()

    out = Path(args.output_dir)
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    n_done = n_failed = 0
    paths = sorted(Path(args.video_dir).rglob("*.mp4"))
    for path in paths:
        target = out / path.name
        if not args.dry_run and (target.exists() or target.is_symlink()):
            continue
        video, audio = codecs(path)
        if video == "h264":
            if not args.dry_run:
                target.symlink_to(path.resolve())
            continue
        print(f"{path.name}: {video or 'no video stream'} / {audio or 'no audio'}")
        if args.dry_run or not video:
            continue
        if reencode(path, audio, target):
            n_done += 1
        else:
            n_failed += 1
    print(f"{len(paths)} videos checked, {n_done} re-encoded, {n_failed} failed")
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
