#!/usr/bin/env python3
"""
MedGRPO baseline (Su et al., CVPR 2026, arXiv 2512.06581): zero-shot dense captioning on the test clips.

The released checkpoint UII-AI/uAI-NEXUS-MedVLM-1.0a-7B-RL is Qwen2.5-VL-7B-Instruct trained with
SFT + multi-task GRPO on MedVidBench (surgical and nursing videos), which includes a dense video
captioning task. It is the only medical-domain video LLM with temporal outputs among our
baselines. It is VIDEO-ONLY (no audio stream): compare it with the v-only and a+v configurations.

Faithful to the official inference (inference/vllm_infer.py + vision_process_medical.py of
github.com/UII-AI/MedGRPO-Code), adapted from vLLM to transformers:
  * Qwen2_5_VLForConditionalGeneration, bf16, flash-attention 2
  * no system prompt; video element first, then the question text
  * frames at 1 fps (GRPO / AVOS / NurViD setting), max_pixels = 48*28*28, min_pixels = 8*28*28 per frame
  * greedy decoding (temperature 0); max_new_tokens 1024 (official: 256, too short for long step lists)
  * the sampling fps is passed to the processor so that Qwen2.5-VL's absolute-time MRoPE is correct
Adaptation for this benchmark: the video element gets video_start / video_end, so only the clip is
seen; predicted times (seconds from the clip start) are clamped to the clip and shifted to absolute
video time.

Prompt variants (--prompt-variant):
  * native: the MedVidBench dense-captioning prompt (one-shot file of the official repo), with the
    domain sentence adapted to instructional health videos and without the closed label vocabulary.
    Expected answer: "<start>-<end> seconds: <caption>" per event.
  * native_question: the sample's question, then the native prompt
  * v4 (default, selected for the paper): the paper's prompt (video-only variant, JSON
    steps_list output; training/prompts.py), given as the user message without a system message

Runs in .venv-timechatcap/ (torch 2.8, transformers 4.57.1, flash-attn 2.8.3; qwen_omni_utils
provides the same vision_process as qwen-vl-utils).

Usage:
    .venv-timechatcap/bin/python baselines/medgrpo/run_medgrpo_inference.py \\
        --gt-dir         data/medinstructbench/test \\
        --video-base-dir data/videos_h264 \\
        --model-path     hf_weights/uAI-NEXUS-MedVLM-1.0a-7B-RL \\
        --output-dir     output/medgrpo
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import torch

FPS = 1.0
MAX_PIXELS = 48 * 28 * 28
MIN_PIXELS = 8 * 28 * 28
NATIVE_PROMPT = (
    "You are an expert in understanding procedural healthcare videos. "
    "This recording shows a medical instructional procedure. "
    "Identify all the instructional steps performed in the video. "
    "For each event: (1) start_time, (2) end_time, (3) description of this event."
)
# "<start>-<end> seconds: <caption>" (official answer format), tolerant to "s"/"sec" and brackets
EVENT_RE = re.compile(
    r"\[?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*(?:-|–|to|,)\s*(\d+(?:\.\d+)?)\s*\]?\s*"
    r"(?:s|sec|secs|seconds)?\s*[:\-–.]\s*",
    re.IGNORECASE,
)


# =========================================================================
# Helpers
# =========================================================================

def timestamp_to_seconds(ts: str) -> float:
    m, s = ts.strip().split(":")
    return int(m) * 60 + int(s)


def sec_to_mmss(total_sec: float) -> str:
    s = round(total_sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def mmss_or_sec(value) -> float:
    value = str(value).strip()
    if ":" in value:
        parts = [float(p) for p in value.split(":")]
        return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
    return float(value)


def find_video(video_id: str, base_dirs: list[str]) -> str | None:
    """Search the base dirs in order (flat layout, then MedVidQA split subdirs)."""
    for base in base_dirs:
        for path in [os.path.join(base, f"{video_id}.mp4")] + [
            os.path.join(base, sub, f"{video_id}.mp4") for sub in ("test_dataset", "val_dataset", "train_dataset")
        ]:
            if os.path.exists(path):
                return path
    return None


def _shared_prompts():
    """The paper's prompt (training/prompts.py): plain string building, importable in every
    baseline environment. Returns create_prompt / create_system_prompt with the signatures of
    the original scripts; only prompt_type "v4" exists."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
    from prompts import system_prompt, user_prompt

    def create_prompt(question, answer_start, answer_end, modal_type="av", prompt_type="v4", context=None):
        assert prompt_type == "v4", prompt_type
        return user_prompt(question, answer_start, answer_end, modal_type, transcript=context)

    def create_system_prompt(modal_type="av", prompt_type="v4"):
        assert prompt_type == "v4", prompt_type
        return system_prompt(modal_type)

    return create_prompt, create_system_prompt


def build_instruction(variant: str, question: str, clip_dur: float, create_prompt=None) -> str:
    if variant == "native":
        return NATIVE_PROMPT
    if variant == "native_question":
        return f"This video answers the question: '{question}'. {NATIVE_PROMPT}"
    if variant == "v4":
        return create_prompt(question, "00:00", sec_to_mmss(clip_dur), modal_type="v", prompt_type=variant)
    raise ValueError(f"unknown prompt variant: {variant}")


LABEL_RE = re.compile(r"^([^:.\n]{1,60}):\s+(\S.*)$", re.DOTALL)


def split_label(caption: str) -> tuple[str, str]:
    """MedVidBench answers are "<label>: <description>"; returns (label, description)."""
    m = LABEL_RE.match(caption)
    if m and len(m.group(1).split()) <= 8:
        return m.group(1).strip(), m.group(2).strip()
    return "", caption


def parse_native(text: str) -> list[tuple[float, float, str]]:
    matches = list(EVENT_RE.finditer(text))
    events = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        caption = text[m.end():end].strip().strip(";,").strip()
        events.append((float(m.group(1)), float(m.group(2)), caption))
    return events


def parse_events(text: str, variant: str) -> tuple[list[tuple[float, float, str]], str | None]:
    """Clip-relative (start, end, caption) events + optional parse error. Falls back to the other format."""
    events = []
    if variant == "v4" or text.lstrip().startswith(("{", "```")):
        body = "\n".join(l for l in text.strip().split("\n") if not l.strip().startswith("```"))
        try:
            for st in json.loads(body).get("steps_list", []):
                try:
                    events.append((mmss_or_sec(st["step_caption_start"]), mmss_or_sec(st["step_caption_end"]),
                                   st.get("step_caption", "")))
                except Exception:
                    continue
        except Exception:
            pass
    if not events:
        events = parse_native(text)
    return events, None if events else "no event with a valid timestamp"


def to_steps(events, clip_start: float, clip_dur: float) -> list[dict]:
    """Caption = the event description (the "<label>: " prefix is kept in "medgrpo_label")."""
    clamp = lambda t: max(0.0, min(t, clip_dur))  # noqa: E731
    events = sorted(((clamp(min(s, e)), clamp(max(s, e)), c) for s, e, c in events), key=lambda ev: ev[0])
    steps = []
    for s, e, c in events:
        label, desc = split_label(c)
        step = {"step_caption": desc, "step_caption_start": sec_to_mmss(clip_start + s),
                "step_caption_end": sec_to_mmss(clip_start + e)}
        if label:
            step["medgrpo_label"] = label
        steps.append(step)
    return steps


# =========================================================================
# Main
# =========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--video-base-dir", nargs="+", required=True,
                   help="One or more video dirs, searched in order (put replacement videos first).")
    p.add_argument("--model-path", required=True, help="uAI-NEXUS-MedVLM-1.0a-7B-RL checkpoint.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prompt-variant", default="v4", choices=["native", "native_question", "v4"],
                   help="v4 (default, selected for the paper): the paper's prompt, video-only variant.")
    p.add_argument("--fps", type=float, default=FPS)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--subset-seed", type=int, default=None,
                   help="With --max-samples: draw a random subset with this seed instead of the first N.")
    p.add_argument("--sample-ids", type=int, nargs="*", default=None, help="Run only these sample ids.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                   help="cpu: sdpa attention, ~35 s per clip with 16 threads (smoke tests only).")
    p.add_argument("--reparse-only", action="store_true",
                   help="Re-parse raw_output of the existing output files (no model), e.g. after a parser fix.")
    args = p.parse_args()

    if args.reparse_only:
        n_changed = 0
        for f in sorted(Path(args.output_dir).glob("sample_*_output.json")):
            r = json.load(open(f))
            clip_start = timestamp_to_seconds(r["segment_start"])
            clip_dur = timestamp_to_seconds(r["segment_end"]) - clip_start
            events, parse_error = parse_events(r["raw_output"], r["prompt_variant"])
            steps = to_steps(events, clip_start, clip_dur)
            if steps != r["model_output"] or parse_error != r.get("structuring_error"):
                n_changed += 1
                r["model_output"] = steps
                r.pop("structuring_error", None)
                if parse_error:
                    r["structuring_error"] = parse_error
                with open(f, "w") as fh:
                    json.dump(r, fh, indent=2)
        print(f"Re-parsed {args.output_dir}: {n_changed} files changed")
        return

    from qwen_omni_utils.v2_5.vision_process import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    create_prompt = None
    if args.prompt_variant == "v4":
        create_prompt, _ = _shared_prompts()  # user message only, as in the paper's run

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = sorted((json.load(open(f)) for f in Path(args.gt_dir).glob("*.json")), key=lambda s: s["sample_id"])
    if args.sample_ids:
        samples = [s for s in samples if s["sample_id"] in set(args.sample_ids)]
    elif args.max_samples:
        if args.subset_seed is not None:
            samples = sorted(random.Random(args.subset_seed).sample(samples, min(args.max_samples, len(samples))),
                             key=lambda s: s["sample_id"])
        else:
            samples = samples[:args.max_samples]
    todo = [s for s in samples
            if args.overwrite or not (out_dir / f"sample_{s['sample_id']}_output.json").exists()]
    print(f"Samples: {len(samples)}  (to run: {len(todo)})  | prompt variant: {args.prompt_variant}")
    if not todo:
        return

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="flash_attention_2" if args.device == "cuda" else "sdpa",
    )
    processor = AutoProcessor.from_pretrained(args.model_path)

    first = todo[0]
    print("Instruction (first sample):\n" + build_instruction(
        args.prompt_variant, first["question"],
        timestamp_to_seconds(first["segment_end"]) - timestamp_to_seconds(first["segment_start"]), create_prompt))

    n_ok = n_err = 0
    t_start = time.time()
    for i, s in enumerate(todo, 1):
        sid, vid = s["sample_id"], s["video_id"]
        out_path = out_dir / f"sample_{sid}_output.json"
        err_path = out_dir / f"sample_{sid}_error.json"
        try:
            video_path = find_video(vid, args.video_base_dir)
            if video_path is None:
                raise FileNotFoundError(f"video not found: {vid}.mp4")
            clip_start = timestamp_to_seconds(s["segment_start"])
            clip_dur = timestamp_to_seconds(s["segment_end"]) - clip_start

            messages = [{
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path, "fps": args.fps,
                     "max_pixels": MAX_PIXELS, "min_pixels": MIN_PIXELS,
                     "video_start": float(clip_start), "video_end": float(clip_start + clip_dur)},
                    {"type": "text", "text": build_instruction(args.prompt_variant, s["question"], clip_dur, create_prompt)},
                ],
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
            inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt",
                               **video_kwargs).to(model.device)

            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            generated = out_ids[0][inputs.input_ids.shape[1]:]
            response = processor.decode(generated, skip_special_tokens=True)

            events, parse_error = parse_events(response, args.prompt_variant)
            result = {
                "sample_id": sid, "video_id": vid, "question": s["question"],
                "segment_start": s["segment_start"], "segment_end": s["segment_end"],
                "model_output": to_steps(events, clip_start, clip_dur),
                "raw_output": response,
                "prompt_variant": args.prompt_variant,
                "n_input_tokens": int(inputs.input_ids.shape[1]),
                "n_generated_tokens": int(generated.numel()),
            }
            if parse_error:
                result["structuring_error"] = parse_error
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)
            if err_path.exists():
                os.remove(err_path)
            n_ok += 1
        except Exception as e:
            n_err += 1
            print(f"[ERROR] sample {sid}: {type(e).__name__}: {e}", flush=True)
            with open(err_path, "w") as f:
                json.dump({"sample_id": sid, "video_id": vid, "error": f"{type(e).__name__}: {e}"}, f, indent=2)
        finally:
            if args.device == "cuda":
                torch.cuda.empty_cache()
        if i % 25 == 0 or i == len(todo):
            rate = (time.time() - t_start) / i
            mem = (f" | peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                   if args.device == "cuda" else "")
            print(f"[{i}/{len(todo)}] ok={n_ok} err={n_err}  {rate:.1f}s/sample, "
                  f"ETA {rate * (len(todo) - i) / 60:.0f} min{mem}", flush=True)

    print(f"\nDone: {n_ok} written, {n_err} errors → {out_dir}/")


if __name__ == "__main__":
    main()
