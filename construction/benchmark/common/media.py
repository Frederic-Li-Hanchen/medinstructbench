"""Shared helpers: segment clips, frame extraction, Anthropic client and batch limits."""

import base64  # noqa: F401  (used by the fusion scripts as media.base64)
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

B = Path(__file__).resolve().parent.parent                 # benchmark/ root
CLIPS = {"threeann": B / "candidates/segment_clips/threeann",
         "fourth": B / "candidates/segment_clips/fourth"}
TRANSCRIPTS = [B / "set_A/transcripts", B / "set_BCD/transcripts"]

FPS = 1.0
FRAME_WIDTH = 512            # 512x288 -> 19x11 = 209 visual tokens per frame
MAX_FRAMES = 580             # API limit is 600 images per request (1M-context models)
CLIP_PAD = 1.0               # segment clips start at max(0, segment_start - 1 s)
MAX_BATCH_BYTES = 200 * 1024 * 1024   # Batch API limit is 256 MB per batch
MAX_BATCH_REQUESTS = 10000

# approximate Batch API prices for Opus 5.5 (50% of $4 / $20 per MTok)
PRICE_IN, PRICE_OUT = 2.0, 10.0


def mmss(sec):
    sec = max(0, int(round(sec)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def clip_path(sample):
    first = "threeann" if sample["tier"] == "A" else "fourth"
    for name in (first, "fourth" if first == "threeann" else "threeann"):
        p = CLIPS[name] / f"sample_{sample['sample_id']}.mp4"
        if p.exists():
            return p
    raise FileNotFoundError(f"no segment clip for sample {sample['sample_id']}")


def extract_frames(clip, clip_start, seg_len, width=FRAME_WIDTH):
    """One ffmpeg decode pass per clip (fps filter), -threads 2.
    Returns [(absolute_time_sec, jpeg_bytes)]. Frame i of the fps filter is
    the input frame nearest to clip time i/fps."""
    fps = min(FPS, MAX_FRAMES / max(seg_len + 2 * CLIP_PAD, 1.0))
    tmp = tempfile.mkdtemp(prefix="frames_")
    try:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", str(clip),
                        "-vf", f"fps={fps}:round=near,scale={width}:-2", "-q:v", "4",
                        f"{tmp}/f_%05d.jpg"], check=True, timeout=600)
        out = []
        for i, name in enumerate(sorted(os.listdir(tmp))):
            data = open(os.path.join(tmp, name), "rb").read()
            if data[:2] == b"\xff\xd8" and len(data) > 0:
                out.append((clip_start + i / fps, data))
        return out[:MAX_FRAMES]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _client():
    import anthropic
    return anthropic.Anthropic()          # reads ANTHROPIC_API_KEY


def _dump(obj):
    if obj is None:
        return None
    for m in ("to_dict", "model_dump"):
        f = getattr(obj, m, None)
        if f:
            return f()
    return str(obj)
