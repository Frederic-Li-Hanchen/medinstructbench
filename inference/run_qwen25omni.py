"""Qwen2.5-Omni inference on MedInstructBench (zero-shot or fine-tuned models).

Writes one prediction per clip, <output_dir>/sample_<id>_output.json, in the format of
eval/score.py. A clip that fails (video not found, input too long, ...) gets a
sample_<id>_error.json instead, which the scorer ignores (the clip then scores 0).

Usage:
    python inference/run_qwen25omni.py --model_path <checkpoint> --modality av \
        --gt_dir data/medinstructbench/test --video_dir data/videos \
        --frames_dir data/frames --output_dir output/grpo_7b_av

--model_path is a full checkpoint: the base model (zero-shot) or a fine-tuned model merged with
training/merge_lora.py. Settings of the paper: prompt of training/prompts.py with clip-relative
bounds, frames pre-extracted at 0.2 fps (preprocessing/extract_frames.py), greedy decoding with a
repetition penalty of 1.2, at most 2,048 new tokens, inputs of at most 32,768 tokens.
"""

from __future__ import annotations

import sys

# decord is disabled so that qwen-omni-utils reads videos with torchvision (decord crashed on some
# videos); only used when a clip has no pre-extracted frames.
sys.modules.setdefault("decord", None)

# PyAV may raise BlockingIOError (swscaler EAGAIN) when converting frames: retry.
try:
    import time as _time
    import av.video.frame as _avf

    _orig_reformat = _avf.VideoFrame.reformat

    def _reformat_with_retry(self, *args, **kwargs):
        for attempt in range(10):
            try:
                return _orig_reformat(self, *args, **kwargs)
            except BlockingIOError:
                if attempt == 9:
                    raise
                _time.sleep(0.05 * (2 ** attempt))

    _avf.VideoFrame.reformat = _reformat_with_retry
except ImportError:
    pass

# transformers 5 lost Qwen2_5OmniTalkerConfig.pad_token_id, which loading still reads.
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniTalkerConfig

_orig_talker_init = Qwen2_5OmniTalkerConfig.__init__


def _patched_talker_init(self, *args, **kwargs):
    _orig_talker_init(self, *args, **kwargs)
    if not hasattr(self, "pad_token_id"):
        self.pad_token_id = None


Qwen2_5OmniTalkerConfig.__init__ = _patched_talker_init

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from qwen_omni_utils import process_mm_info  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import Qwen2_5OmniProcessor  # noqa: E402
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (  # noqa: E402
    Qwen2_5OmniThinkerForConditionalGeneration,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from prompts import system_prompt, user_prompt  # noqa: E402

MAX_INPUT_TOKENS = 32768


# ── Helpers ───────────────────────────────────────────────────────────────────

def ts_to_seconds(ts: str) -> int:
    """MM:SS → seconds."""
    parts = ts.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def seconds_to_ts(total_sec: float) -> str:
    """Seconds → MM:SS (rounded to the nearest second)."""
    s = round(total_sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def load_clips(gt_dir: str) -> list[dict]:
    clips = []
    for name in sorted(os.listdir(gt_dir)):
        if name.endswith(".json"):
            with open(os.path.join(gt_dir, name)) as f:
                clips.append(json.load(f))
    return clips


def find_video(video_id: str, video_dirs: list[str]) -> str | None:
    """<dir>/<video_id>.mp4, or <dir>/<MedVidQA split>/<video_id>.mp4, in the first dir that has it."""
    for d in video_dirs:
        for sub in ("", "test_dataset", "val_dataset", "train_dataset"):
            path = os.path.join(d, sub, f"{video_id}.mp4")
            if os.path.exists(path):
                return path
    return None


def load_frames(frames_dir: Path | None, video_path: str, start_sec: int, end_sec: int) -> list | None:
    """Frames pre-extracted by preprocessing/extract_frames.py
    (<frames_dir>/<video_id>/<start>_<end>/frame_*.jpg), or None if absent."""
    if frames_dir is None:
        return None
    from PIL import Image

    clip_dir = frames_dir / Path(video_path).stem / f"{int(start_sec)}_{int(end_sec)}"
    paths = sorted(clip_dir.glob("frame_*.jpg")) if clip_dir.exists() else []
    return [Image.open(p) for p in paths] or None


# ── Model input ───────────────────────────────────────────────────────────────

def build_conversation(video_path: str, modality: str, start_sec: int, end_sec: int,
                       system: str, prompt: str, fps: float,
                       frames_dir: Path | None) -> tuple[list, bool]:
    """Chat messages of one clip, and whether the audio is read from the video stream.

    With pre-extracted frames, the video is a list of images and the audio (A+V) a separate
    block, as in training. Without them, the video file is read at `fps`.
    """
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]}]
    audio = {"type": "audio", "audio": video_path, "audio_start": start_sec, "audio_end": end_sec}
    text = {"type": "text", "text": prompt}

    if modality == "a":
        return messages + [{"role": "user", "content": [audio, text]}], False

    frames = load_frames(frames_dir, video_path, start_sec, end_sec)
    if frames is not None:
        content = [{"type": "video", "video": frames}, text]
        if modality == "av":
            content.insert(1, audio)
        use_audio_in_video = False
    else:
        content = [{"type": "video", "video": video_path, "video_start": start_sec,
                    "video_end": end_sec, "fps": fps}, text]
        use_audio_in_video = modality == "av"
    return messages + [{"role": "user", "content": content}], use_audio_in_video


def generate(model, processor, conversation: list, use_audio_in_video: bool,
             max_new_tokens: int) -> str:
    """Greedy generation for one clip; returns the decoded output."""
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
    for v in videos or []:
        if len(v) == 0:
            raise ValueError("Video produced 0 frames (clip shorter than one frame interval, "
                             "or bounds beyond the video)")
    for a in audios or []:
        if len(a) == 0:
            raise ValueError("Audio produced 0 samples (empty clip or bounds beyond the audio)")

    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                       return_tensors="pt", padding=True, use_audio_in_video=use_audio_in_video)
    inputs = inputs.to(model.device).to(model.dtype)
    n_input = inputs["input_ids"].shape[1]
    if n_input > MAX_INPUT_TOKENS:
        raise ValueError(f"Sequence length {n_input} exceeds model maximum ({MAX_INPUT_TOKENS})")

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                use_audio_in_video=use_audio_in_video, do_sample=False,
                                eos_token_id=processor.tokenizer.eos_token_id,
                                repetition_penalty=1.2)
    result = processor.batch_decode(output[:, n_input:], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)[0]
    del inputs, output
    return result


# ── Output ────────────────────────────────────────────────────────────────────

def parse_output(raw: str, offset_sec: int) -> list:
    """Steps of the model's JSON answer (code fences removed), shifted from clip time to
    video time. Raises on invalid JSON."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:] if lines[0].startswith("```") else lines
        lines = lines[:-1] if lines[-1].strip() == "```" else lines
        text = "\n".join(lines)
    steps = json.loads(text).get("steps_list", [])
    if offset_sec > 0:
        shifted = []
        for step in steps:
            s = dict(step)
            if "step_caption_start" in s and "step_caption_end" in s:
                s["step_caption_start"] = seconds_to_ts(ts_to_seconds(s["step_caption_start"]) + offset_sec)
                s["step_caption_end"] = seconds_to_ts(ts_to_seconds(s["step_caption_end"]) + offset_sec)
            shifted.append(s)
        steps = shifted
    return steps


def write_json(path: str, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def run_clip(args, model, processor, clip: dict, out_dir: str) -> None:
    sid, video_id = clip["sample_id"], clip["video_id"]
    out_path = os.path.join(out_dir, f"sample_{sid}_output.json")
    err_path = os.path.join(out_dir, f"sample_{sid}_error.json")
    video_path = find_video(video_id, args.video_dir)
    if video_path is None:
        print(f"[WARN] video not found, sample {sid} skipped: {video_id}.mp4")
        return
    start_sec, end_sec = ts_to_seconds(clip["segment_start"]), ts_to_seconds(clip["segment_end"])
    if args.max_clip_duration > 0 and end_sec - start_sec > args.max_clip_duration:
        write_json(err_path, {"sample_id": sid, "video_id": video_id,
                              "error": f"Segment duration {end_sec - start_sec:.0f}s exceeds max "
                                       f"{args.max_clip_duration}s"})
        return
    if os.path.exists(out_path) and not args.overwrite:
        return

    try:
        # The model sees clip-relative bounds (as in training); outputs are shifted back.
        prompt = user_prompt(clip["question"], "00:00", seconds_to_ts(end_sec - start_sec),
                             args.modality)
        conversation, use_audio_in_video = build_conversation(
            video_path, args.modality, start_sec, end_sec, system_prompt(args.modality), prompt,
            args.fps, Path(args.frames_dir) if args.frames_dir else None)
        raw = generate(model, processor, conversation, use_audio_in_video, args.max_new_tokens)
        result = {"sample_id": sid, "question": clip["question"], "video_id": video_id,
                  "segment_start": clip["segment_start"], "segment_end": clip["segment_end"]}
        try:
            result["model_output"] = parse_output(raw, start_sec)
        except Exception as exc:  # unparsable answer: kept raw, scored 0
            print(f"[WARN] sample {sid}: output not parsed ({exc})")
            result = {"sample_id": sid, "video_id": video_id, "question": clip["question"],
                      "segment_start": clip["segment_start"], "segment_end": clip["segment_end"],
                      "segment_start_sec": start_sec, "model_output": raw,
                      "structuring_error": str(exc)}
        write_json(out_path, result)
        if os.path.exists(err_path):
            os.remove(err_path)
    except Exception as exc:
        print(f"[ERROR] sample {sid}: {exc}")
        write_json(err_path, {"sample_id": sid, "video_id": video_id, "error": str(exc)})
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model_path", required=True,
                   help="Full checkpoint: base model or merged fine-tuned model.")
    p.add_argument("--modality", required=True, choices=["av", "a", "v"])
    p.add_argument("--gt_dir", default="data/medinstructbench/test")
    p.add_argument("--video_dir", nargs="+", default=["data/videos"],
                   help="Folder(s) holding <video_id>.mp4.")
    p.add_argument("--frames_dir", default="data/frames",
                   help="Pre-extracted frames; clips without frames read the video file.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--fps", type=float, default=0.2,
                   help="Frame rate when reading a video file (frames: set at extraction).")
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--max_clip_duration", type=float, default=300,
                   help="Clips longer than this (s) get an error file; 0 = no limit.")
    p.add_argument("--attn_implementation", default="flash_attention_2",
                   help="flash_attention_2 (paper) or sdpa.")
    p.add_argument("--sample_ids", type=int, nargs="+", default=None, help="Only these clips.")
    p.add_argument("--overwrite", action="store_true", help="Re-run clips that have an output.")
    args = p.parse_args()

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation=args.attn_implementation).eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)

    clips = load_clips(args.gt_dir)
    if args.sample_ids:
        wanted = set(args.sample_ids)
        clips = [c for c in clips if c["sample_id"] in wanted]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"{len(clips)} clips, modality {args.modality}, model {args.model_path}")
    for clip in tqdm(clips):
        run_clip(args, model, processor, clip, args.output_dir)


if __name__ == "__main__":
    main()
