"""Re-encode the videos that the video readers cannot decode (AV1, VP9, ...) to H.264.

YouTube serves some videos only in AV1 or VP9, which torchvision / decord builds commonly lack.
Videos whose video stream is not H.264 are re-encoded with the settings used for the paper:
libx264, preset "fast", CRF 23; AAC audio is copied, other audio is converted to AAC.

    python preprocessing/reencode_videos.py --video_dir data/videos            # in place
    python preprocessing/reencode_videos.py --video_dir data/videos --dry_run  # list only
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


def reencode(path: Path, audio_codec: str) -> bool:
    tmp = path.with_suffix(".reencode.mp4")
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
    os.replace(tmp, path)
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--video_dir", default="data/videos")
    p.add_argument("--dry_run", action="store_true", help="Only list the videos to re-encode.")
    args = p.parse_args()

    n_done = n_failed = 0
    paths = sorted(Path(args.video_dir).rglob("*.mp4"))
    for path in paths:
        video, audio = codecs(path)
        if video == "h264":
            continue
        print(f"{path.name}: {video or 'no video stream'} / {audio or 'no audio'}")
        if args.dry_run or not video:
            continue
        if reencode(path, audio):
            n_done += 1
        else:
            n_failed += 1
    print(f"{len(paths)} videos checked, {n_done} re-encoded, {n_failed} failed")
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
