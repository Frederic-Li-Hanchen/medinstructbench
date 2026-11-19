"""
Training clips of MedInstruct10K for SFT and GRPO.

Each item returned by __getitem__ contains everything the trainers need for
one training step:

  conversation        – list of message dicts ready for
                        processor.apply_chat_template() and process_mm_info()
  use_audio_in_video  – bool flag forwarded to process_mm_info() and generate()
  solution            – ground-truth steps_list (list[dict]), passed to reward fns
  segment_duration    – float, segment length in seconds, forwarded as
                        segment_durations kwarg to step_iou_reward
  sample_id           – int, for logging / deduplication
  video_id            – str, YouTube ID, for logging
  question            – str, for logging
  segment_start       – str MM:SS, for logging
  segment_end         – str MM:SS, for logging

Usage::

    from dataset import StepDataset

    train_ds = StepDataset(gt_dir="data/medinstruct10k/train", modal_type="av",
                           frames_dir="data/frames", min_gt_steps=2)
    sample = train_ds[0]
"""

import glob
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from prompts import system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Audio validity helpers
# ---------------------------------------------------------------------------

# Per-file cache so we only call ffprobe once per video across all its segments.
_audio_duration_cache: dict[str, float | None] = {}

# Per-segment cache for the packet-presence check (keyed by video_path, start, end).
_audio_segment_cache: dict[tuple[str, float, float], bool] = {}


def _audio_track_duration(video_path: str) -> float | None:
    """
    Return the audio stream duration (seconds) via ffprobe, or None if
    unavailable.  Results are cached per video path.

    torchaudio.info() is NOT used here: on some container builds it reports
    codec frames rather than audio samples, making num_frames/sample_rate a
    tiny fraction of a second for every file and filtering out the entire
    dataset.  ffprobe reads the stream's 'duration' field directly in seconds.
    """
    if video_path in _audio_duration_cache:
        return _audio_duration_cache[video_path]
    dur: float | None = None
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=duration,codec_type",
                "-of", "json",
                video_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        data = json.loads(result.stdout or "{}")
        streams = data.get("streams", [])
        if streams and streams[0].get("codec_type") == "audio":
            dur_str = streams[0].get("duration")
            if dur_str and dur_str != "N/A":
                dur = float(dur_str)
    except Exception:
        pass
    _audio_duration_cache[video_path] = dur
    return dur


def _has_audio_at_time(
    video_path: str, start_sec: float, end_sec: float
) -> bool:
    """
    Return True if ffprobe finds at least one audio packet in the interval
    [start_sec, end_sec].  False means no audio content at that position even
    though the stream-level duration metadata may look valid (e.g. TKyiWt4MH7o).

    Uses packet-level scanning (no decoding) via ffprobe -read_intervals, so
    it is fast — typically <200 ms per call on an MP4 with a seekable index.
    Fails open (returns True) on ffprobe errors so valid samples are not
    accidentally filtered.  Results cached per (video_path, start_sec, end_sec).
    """
    key = (video_path, start_sec, end_sec)
    if key in _audio_segment_cache:
        return _audio_segment_cache[key]
    has_audio = True  # fail-open
    try:
        duration = max(1.0, end_sec - start_sec)
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-read_intervals", f"{start_sec:.3f}%+{duration:.3f}",
                "-show_entries", "packet=pts_time",
                "-of", "csv=p=0",
                video_path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = [
            ln for ln in result.stdout.strip().splitlines()
            if ln.strip() and ln.strip() != "N/A"
        ]
        has_audio = len(lines) > 0
    except Exception:
        pass
    _audio_segment_cache[key] = has_audio
    return has_audio


# ---------------------------------------------------------------------------
# Pre-extracted frame loading
# ---------------------------------------------------------------------------

_CLAMP_FRAMES_LOOKAHEAD = 3  # max_end_overshoot (≤ 2 s) + rounding down to whole seconds


def _find_frames_dir(frames_base: Path, video_path: str, start_sec: float, end_sec: float) -> Path | None:
    """
    Directory of pre-extracted frames for a segment, or None if absent.

    Frames are extracted with the label's segment end. A segment clamped to the
    audio track end (see _clamp_segment_end) ends up to 3 s earlier, so after the
    exact match the next few whole-second ends are tried; the frames are the same
    since extraction stops at the end of the video anyway.
    """
    video_dir = frames_base / Path(video_path).stem
    for extra in range(_CLAMP_FRAMES_LOOKAHEAD + 1):
        frames_dir = video_dir / f"{int(start_sec)}_{int(end_sec) + extra}"
        if frames_dir.exists():
            return frames_dir
    return None


def _load_preextracted_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    frames_base: Path,
) -> list | None:
    """
    Return a sorted list of PIL Images for a segment if pre-extracted frames
    exist under frames_base/<video_stem>/<start>_<end>/frame_*.jpg.
    Returns None if the directory is absent or empty (caller falls back to
    reading from the video file).

    Frame directory layout (same as SFT training and inference):
        frames/<video_stem>/<int(start_sec)>_<int(end_sec)>/frame_*.jpg
    """
    from PIL import Image as _Image
    frames_dir = _find_frames_dir(frames_base, video_path, start_sec, end_sec)
    if frames_dir is None:
        return None
    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        return None
    return [_Image.open(p) for p in frame_paths]


# ---------------------------------------------------------------------------
# Default paths (relative to the repository root)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent  # training/.. = repo root

DEFAULT_VIDEO_DIRS: list[str] = [str(_REPO_ROOT / "data" / "videos")]
DEFAULT_TRAIN_GT_DIR: str = str(_REPO_ROOT / "data" / "medinstruct10k" / "train")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts_to_sec(ts: str) -> float:
    """Convert 'MM:SS' or 'M:SS' to seconds."""
    ts = str(ts).strip()
    if ":" in ts:
        parts = ts.split(":", 1)
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


def _sec_to_mmss(sec: float) -> str:
    """Convert seconds to 'MM:SS' string (truncated to whole seconds)."""
    total = int(sec)
    return f"{total // 60:02d}:{total % 60:02d}"


def _clamp_segment_end(
    seg_start_sec: float,
    steps: list[dict],
    track_dur: float,
) -> tuple[float, list[dict]] | None:
    """
    Clamp a segment and its steps to the end of the audio track, rounded down to
    whole seconds (labels use MM:SS). Steps left with no duration are dropped.

    Returns (new_segment_end_sec, clamped_steps), or None if nothing usable is
    left (track ends before the segment starts, or no step survives).
    """
    new_end = float(int(track_dur))
    if new_end <= seg_start_sec:
        return None
    clamped = []
    for step in steps:
        start = _ts_to_sec(step["step_caption_start"])
        end = min(_ts_to_sec(step["step_caption_end"]), new_end)
        if end <= start:
            continue
        new = dict(step)
        new["step_caption_end"] = _sec_to_mmss(end)
        clamped.append(new)
    if not clamped:
        return None
    return new_end, clamped


def _find_video(video_id: str, video_dirs: list[str]) -> str | None:
    """Return the first matching video path, or None if not found."""
    for d in video_dirs:
        path = os.path.join(d, f"{video_id}.mp4")
        if os.path.exists(path):
            return path
    return None


def _build_conversation(
    video_path: str,
    prompt: str,
    modal_type: str,
    segment_start_sec: float,
    segment_end_sec: float,
    video_fps: float | None = None,
    frames_base: Path | None = None,
    system_prompt: str | None = None,
) -> tuple[list[dict], bool]:
    """
    Build a Qwen2.5-Omni conversation dict for a single sample.

    A system_prompt (prompt v4 only) is prepended as a system message; without
    one the chat template inserts its default system prompt.

    When pre-extracted frames are available under frames_base, the video element
    is replaced with a PIL image list — bypassing io.read_video entirely and
    eliminating the swscaler EAGAIN crash that occurs with 4-parallel workers.
    For 'av' mode in that case, audio is injected as a separate content block
    and use_audio_in_video is set to False, matching the SFT training pipeline.

    Falls back to reading from the video file at video_fps if frames are absent.

    Args:
        video_path        : absolute path to the .mp4 file
        prompt            : formatted prompt string
        modal_type        : "av" (audio-visual), "v" (video-only), "a" (audio-only)
        segment_start_sec : segment start in seconds
        segment_end_sec   : segment end in seconds
        video_fps         : FPS for video file fallback (default: qwen_omni_utils default).
        frames_base       : root directory of pre-extracted frames; None = always
                            read from the video file.
        system_prompt     : optional system message text (None = template default).

    Returns:
        conversation       : list of message dicts
        use_audio_in_video : bool forwarded to process_mm_info() and generate()
    """
    system = ([{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
              if system_prompt is not None else [])

    if modal_type == "a":
        content = [
            {
                "type": "audio",
                "audio": video_path,
                "audio_start": segment_start_sec,
                "audio_end": segment_end_sec,
            },
            {"type": "text", "text": prompt},
        ]
        return system + [{"role": "user", "content": content}], False

    # ── Video (+ optional audio) ──────────────────────────────────────────────
    frames = (
        _load_preextracted_frames(video_path, segment_start_sec, segment_end_sec, frames_base)
        if frames_base is not None
        else None
    )

    if frames is not None:
        # Pre-extracted frames path: avoids io.read_video → no swscaler crash.
        # For av mode, audio must be a separate block (no audio track in a PIL list).
        video_elem: dict = {"type": "video", "video": frames}
        content = [video_elem, {"type": "text", "text": prompt}]
        if modal_type == "av":
            content.insert(1, {
                "type": "audio",
                "audio": video_path,
                "audio_start": segment_start_sec,
                "audio_end": segment_end_sec,
            })
        use_audio_in_video = False
    else:
        # Fallback: read from video file at target FPS.
        video_elem = {
            "type": "video",
            "video": video_path,
            "video_start": segment_start_sec,
            "video_end": segment_end_sec,
        }
        if video_fps is not None:
            video_elem["fps"] = video_fps
        content = [video_elem, {"type": "text", "text": prompt}]
        use_audio_in_video = modal_type == "av"

    return system + [{"role": "user", "content": content}], use_audio_in_video


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class StepDataset(Dataset):
    """
    PyTorch Dataset that loads ground-truth step annotations and builds
    per-sample conversation dicts for Qwen2.5-Omni SFT and GRPO training.

    Args:
        gt_dir       : directory containing per-sample ground-truth JSON files
                       (e.g. data/medinstruct10k/train/)
        video_dirs   : ordered list of directories searched for {video_id}.mp4
                       (defaults to DEFAULT_VIDEO_DIRS)
        modal_type   : input modality — "av" | "v" | "a"
        max_samples  : if set, truncate the dataset to this many samples
                       (useful for quick debug runs)
        max_end_overshoot : segments ending up to this many seconds after the
                       end of the audio track (whole-second rounding in the
                       labels) are clamped to the track end, together with
                       their steps, instead of being skipped. 0 disables
                       clamping (such samples are skipped in "a"/"av" modes).
        min_gt_steps : samples whose ground truth has fewer steps (after
                       clamping) are skipped.  1 keeps every sample; GRPO
                       uses 2 to drop single-step samples.
    """

    def __init__(
        self,
        gt_dir: str | Path = DEFAULT_TRAIN_GT_DIR,
        video_dirs: list[str | Path] | None = None,
        modal_type: str = "av",
        max_samples: int | None = None,
        video_fps: float | None = 0.2,
        max_segment_duration: float | None = None,
        frames_dir: str | Path | None = None,
        max_end_overshoot: float = 2.0,
        min_gt_steps: int = 1,
        verbose: bool = False,
    ) -> None:
        if modal_type not in ("av", "v", "a"):
            raise ValueError(f"modal_type must be 'av', 'v', or 'a', got {modal_type!r}.")

        self.modal_type = modal_type
        self.video_fps = video_fps
        self.max_segment_duration = max_segment_duration
        self.max_end_overshoot = max_end_overshoot
        self.min_gt_steps = min_gt_steps
        self._video_dirs = [str(d) for d in (video_dirs or DEFAULT_VIDEO_DIRS)]
        self._frames_base = Path(frames_dir) if frames_dir else None
        self._verbose = verbose

        self._samples = self._load(str(gt_dir), max_samples)

    # ------------------------------------------------------------------
    # Internal loading
    # ------------------------------------------------------------------

    def _load(self, gt_dir: str, max_samples: int | None) -> list[dict[str, Any]]:
        gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.json")))
        if not gt_files:
            raise FileNotFoundError(f"No JSON files found in {gt_dir!r}.")
        if max_samples is not None:
            # Reproducible random subset rather than alphabetical prefix.  A fixed
            # seed keeps all ranks consistent while avoiding the systematic blind
            # spot that alphabetical truncation creates (e.g. bad-audio videos
            # whose IDs sort late are invisible to 32-sample test runs).
            rng = random.Random(0)
            rng.shuffle(gt_files)
            gt_files = gt_files[:max_samples]

        _MIN_AUDIO_SEC = 0.5  # Whisper feature extractor minimum; shorter → empty tensor
        samples: list[dict] = []
        n_missing = 0
        n_short_audio = 0
        n_clamped = 0
        n_few_steps = 0

        for path in gt_files:
            with open(path) as f:
                gt = json.load(f)

            video_id = gt["video_id"]
            seg_tag = f"{gt['segment_start']}–{gt['segment_end']}"

            # Too few GT steps (checked again after clamping, which can drop
            # the last step); done first to avoid probing the video.
            if len(gt["steps_list"]) < self.min_gt_steps:
                n_few_steps += 1
                continue

            video_path = _find_video(video_id, self._video_dirs)
            if video_path is None:
                n_missing += 1
                if self._verbose:
                    print(f"  [SKIP] {video_id} {seg_tag}: video file not found")
                continue

            seg_start_sec = _ts_to_sec(gt["segment_start"])
            seg_end_sec = _ts_to_sec(gt["segment_end"])
            seg_duration = seg_end_sec - seg_start_sec

            # Skip audio segments that are too short for the Whisper feature
            # extractor.  A segment < 0.5 s can produce an empty waveform tensor
            # [1, 1, 0] that crashes the processor and, via the skip path in
            # compute_loss, triggers a ZeRO-3 gradient-shape mismatch.
            if self.modal_type in ("a", "av") and seg_duration < _MIN_AUDIO_SEC:
                n_short_audio += 1
                if self._verbose:
                    print(f"  [SKIP] {video_id} {seg_tag}: "
                          f"segment duration {seg_duration:.3f}s < {_MIN_AUDIO_SEC}s")
                continue

            # Segments ending after the audio TRACK: small overshoots are
            # whole-second rounding at the end of the video (the last step runs
            # to the end) → clamp segment and steps to the track end, in every
            # modality so that all modes see the same labels.  Larger overshoots
            # (e.g. LpsvIeGBKuk, where stream duration metadata is shorter than
            # the annotated segment end) are skipped in "a"/"av" modes.
            steps_list = gt["steps_list"]
            segment_end = gt["segment_end"]
            if self.modal_type in ("a", "av") or self.max_end_overshoot > 0:
                track_dur = _audio_track_duration(video_path)
                if track_dur is not None and track_dur < seg_end_sec - 0.1:
                    overshoot = seg_end_sec - track_dur
                    clamped = (
                        _clamp_segment_end(seg_start_sec, steps_list, track_dur)
                        if overshoot <= self.max_end_overshoot else None
                    )
                    if clamped is not None:
                        seg_end_sec, steps_list = clamped
                        segment_end = _sec_to_mmss(seg_end_sec)
                        seg_duration = seg_end_sec - seg_start_sec
                        n_clamped += 1
                        if self._verbose:
                            print(f"  [CLAMP] {video_id} {seg_tag}: track ends at {track_dur:.2f}s "
                                  f"→ segment end {segment_end}")
                    elif self.modal_type in ("a", "av"):
                        n_short_audio += 1
                        if self._verbose:
                            print(f"  [SKIP] {video_id} {seg_tag}: "
                                  f"track ends at {track_dur:.2f}s, segment ends at {seg_end_sec:.2f}s")
                        continue

            # Skip samples with no audio packets at the segment's time range.
            # Catches videos like TKyiWt4MH7o where stream-level duration looks
            # valid but actual audio packets are absent at the annotated timestamps.
            if self.modal_type in ("a", "av"):
                if not _has_audio_at_time(video_path, seg_start_sec, seg_end_sec):
                    n_short_audio += 1
                    if self._verbose:
                        print(f"  [SKIP] {video_id} {seg_tag}: "
                              f"no audio packets at [{seg_start_sec:.2f}, {seg_end_sec:.2f}]s")
                    continue

            if len(steps_list) < self.min_gt_steps:
                n_few_steps += 1
                continue

            seg_duration = max(seg_duration, 1.0)  # guard against 0-length in reward

            if self.max_segment_duration is not None and seg_duration > self.max_segment_duration:
                continue

            samples.append(
                {
                    "sample_id": gt["sample_id"],
                    "question": gt["question"],
                    "video_id": gt["video_id"],
                    "video_path": video_path,
                    "segment_start": gt["segment_start"],
                    "segment_end": segment_end,
                    "segment_start_sec": seg_start_sec,
                    "segment_end_sec": seg_end_sec,
                    "segment_duration": seg_duration,
                    "video_length": gt.get("video_length"),
                    "steps_list": steps_list,
                }
            )

        if n_missing:
            print(
                f"[StepDataset] Warning: {n_missing} sample(s) skipped "
                f"— video file not found in any of {self._video_dirs}."
            )
        if n_short_audio:
            print(
                f"[StepDataset] Warning: {n_short_audio} sample(s) skipped "
                f"— audio segment < 0.5 s, audio track shorter than segment end, "
                f"or no audio packets at segment position "
                f"(run preprocessing/check_audio_tracks.py to audit)."
            )
        if n_clamped:
            print(
                f"[StepDataset] {n_clamped} sample(s) clamped — segment ended "
                f"≤ {self.max_end_overshoot:g} s after the audio track; segment and steps "
                f"cut at the track end (whole seconds)."
            )
        if n_few_steps:
            print(
                f"[StepDataset] {n_few_steps} sample(s) skipped — fewer than "
                f"{self.min_gt_steps} ground-truth steps."
            )
        print(
            f"[StepDataset] Loaded {len(samples)} samples "
            f"(modal={self.modal_type}) from {gt_dir}"
        )
        return samples

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self._samples[idx]

        # Use clip-relative timestamps in the prompt (option B): the model is
        # asked to output timestamps starting at 00:00 rather than at the
        # absolute segment_start.  The reward function offsets GT timestamps
        # by -segment_start_sec before computing IoU so both sides are in the
        # same coordinate system.
        clip_duration_mmss = _sec_to_mmss(s["segment_end_sec"] - s["segment_start_sec"])
        prompt = user_prompt(s["question"], "00:00", clip_duration_mmss, self.modal_type)

        conversation, use_audio_in_video = _build_conversation(
            s["video_path"],
            prompt,
            self.modal_type,
            s["segment_start_sec"],
            s["segment_end_sec"],
            video_fps=self.video_fps,
            frames_base=self._frames_base,
            system_prompt=system_prompt(self.modal_type),
        )

        return {
            # ---- trainer inputs ----
            "conversation": conversation,
            "use_audio_in_video": use_audio_in_video,
            # ---- reward function inputs ----
            "solution": s["steps_list"],
            "segment_duration": s["segment_duration"],
            "segment_start_sec": s["segment_start_sec"],
            # ---- metadata (logging / evaluation) ----
            "sample_id": s["sample_id"],
            "video_id": s["video_id"],
            "question": s["question"],
            "segment_start": s["segment_start"],
            "segment_end": s["segment_end"],
        }

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"StepDataset(n={len(self)}, modal={self.modal_type!r})"
        )
