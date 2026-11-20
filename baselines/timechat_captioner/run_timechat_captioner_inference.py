#!/usr/bin/env python3
"""
TimeChat-Captioner baseline (arXiv 2602.08711): zero-shot audio-visual dense captioning on the test clips.

TimeChat-Captioner-GRPO-7B is Qwen2.5-Omni-7B trained (SFT + GRPO) to write time-aware,
structured audio-visual captions of multi-scene videos — the closest published approach to
ours. This wrapper runs the released checkpoint on each test *clip* and writes predictions in
the same format as the Omni inference, so that compute_evaluation_metrics.py works unchanged.

Faithful to the official inference (Infer/inference.py of github.com/yaolinli/TimeChat-Captioner):
  * Qwen2_5OmniForConditionalGeneration, bf16, flash-attention 2, talker disabled
  * text first, then the video element: fps 2.0, max_frames 160, max_pixels = video_max_pixels
    = 297920, audio taken from the video (use_audio_in_video=True)
  * thinker_max_new_tokens 8192, use_cache; default decoding of the checkpoint (greedy)
  * response parsed with the official str_to_json (JSON repair) and unify_timestamp_format
    from Eval/eval_time.py (loaded from source; that module imports ipdb at top level)
Adaptation for this benchmark: the video element gets video_start / video_end (supported by
qwen_omni_utils for both frames and audio), so only the clip is seen; predicted times are
clamped to the clip and shifted to absolute video time.
Caption choice: each step's caption is the segment's "segment_detail_caption" (what happens in
the segment); the official evaluation concatenates all descriptive fields (camera state,
speech transcript, shooting style, ...), which would turn every step into a paragraph. The full
segments are stored in "timechat_segments" for traceability.

Prompt variants (--prompt-variant):
  * native (default): the official prompt ("Thoroughly describe everything in the video, ...")
  * native_question: the sample's question, then the native prompt
  * v4: the paper's prompt (audio-visual variant, JSON steps_list output; training/prompts.py)
    (in practice the model ignores its output format and answers in the native format)

TimeChat-Captioner uses audio and video: compare it with the a+v Omni configuration.
The longest clips need more than 24 GB of GPU memory (the paper's run used H100 GPUs, with the
training image and transformers 4.57.1). It also runs in .venv-timechatcap/ (torch 2.8,
transformers 4.57.1, flash-attn 2.8.3); greedy outputs differ slightly between software stacks, so
run all clips in one environment.

Usage:
    .venv-timechatcap/bin/python baselines/timechat_captioner/run_timechat_captioner_inference.py \\
        --gt-dir         data/medinstructbench/test \\
        --video-base-dir data/videos_h264 \\
        --model-path     hf_weights/TimeChat-Captioner-GRPO-7B \\
        --output-dir     output/timechat-captioner
"""

import argparse
import ast
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import torch

MAX_PIXELS = 297920
VIDEO_MAX_PIXELS = 297920
NATIVE_PROMPT = (
    "Thoroughly describe everything in the video, capturing every detail. "
    "Include as much information from the audio as possible, and ensure that "
    "the descriptions of both audio and video are well-coordinated."
)
CAPTION_FIELDS = ["segment_detail_caption", "storyline", "visual_content", "video_background"]


# =========================================================================
# Helpers
# =========================================================================

def timestamp_to_seconds(ts: str) -> float:
    m, s = ts.strip().split(":")
    return int(m) * 60 + int(s)


def sec_to_mmss(total_sec: float) -> str:
    s = round(total_sec)
    return f"{s // 60:02d}:{s % 60:02d}"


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


def load_functions(src_path: Path, names: set[str], extra_assign: set[str] = frozenset()) -> dict:
    """Load top-level functions (and assignments) from a source file without importing it."""
    tree = ast.parse(src_path.read_text())
    keep = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (isinstance(node, ast.Assign) and any(getattr(t, "id", "") in extra_assign for t in node.targets))
    ]
    namespace: dict = {"re": re, "json": json}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(src_path), "exec"), namespace)
    return namespace


def build_instruction(variant: str, question: str, clip_dur: float, create_prompt=None) -> str:
    if variant == "native":
        return NATIVE_PROMPT
    if variant == "native_question":
        return f"This video answers the question: '{question}'. {NATIVE_PROMPT}"
    if variant == "v4":
        return create_prompt(question, "00:00", sec_to_mmss(clip_dur), modal_type="av", prompt_type=variant)
    raise ValueError(f"unknown prompt variant: {variant}")


def parse_events(text: str, variant: str, official: dict) -> tuple[list[tuple[float, float, str]], list, str | None]:
    """Clip-relative (start, end, caption) events + raw segments + optional parse error."""
    if variant == "v4":
        body = text.strip()
        if body.startswith("```"):
            body = "\n".join(l for l in body.split("\n") if not l.strip().startswith("```"))
        try:
            steps = json.loads(body).get("steps_list", [])
        except Exception as e:
            return [], [], f"{type(e).__name__}: {e}"
        events = []
        for st in steps:
            try:
                s, e = official["unify_timestamp_format"](f"{st['step_caption_start']}-{st['step_caption_end']}")
                events.append((s, e, st.get("step_caption", "")))
            except Exception:
                continue
        return events, steps, None if events else "no valid step timestamps"

    segments = official["str_to_json"](text)
    if isinstance(segments, dict):  # tolerate {"segments": [...]}-style wrappers
        segments = next((v for v in segments.values() if isinstance(v, list)), [])
    if not isinstance(segments, list) or not segments:
        return [], [], "official str_to_json could not parse the response"
    events = []
    for seg in segments:
        if not isinstance(seg, dict) or "timestamp" not in seg:
            continue
        try:
            s, e = official["unify_timestamp_format"](seg["timestamp"])
        except Exception:
            continue
        caption = next((seg[f].strip() for f in CAPTION_FIELDS if isinstance(seg.get(f), str) and seg[f].strip()), "")
        events.append((s, e, caption))
    return events, segments, None if events else "no segment with a valid timestamp"


def to_steps(events, clip_start: float, clip_dur: float) -> list[dict]:
    clamp = lambda t: max(0.0, min(t, clip_dur))  # noqa: E731
    events = sorted(((clamp(s), clamp(e), c) for s, e, c in events), key=lambda ev: ev[0])
    return [
        {"step_caption": c, "step_caption_start": sec_to_mmss(clip_start + s), "step_caption_end": sec_to_mmss(clip_start + e)}
        for s, e, c in events
    ]


# =========================================================================
# Main
# =========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--video-base-dir", nargs="+", required=True,
                   help="One or more video dirs, searched in order (put replacement videos first).")
    p.add_argument("--model-path", required=True, help="TimeChat-Captioner-GRPO-7B checkpoint.")
    p.add_argument("--repo-root", default="third_party/TimeChat-Captioner", help="Clone of the official repository.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prompt-variant", default="native", choices=["native", "native_question", "v4"])
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--subset-seed", type=int, default=None,
                   help="With --max-samples: draw a random subset with this seed instead of the first N.")
    p.add_argument("--sample-ids", type=int, nargs="*", default=None, help="Run only these sample ids.")
    p.add_argument("--num-shards", type=int, default=1, help="Split the selected samples across parallel jobs.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    official = load_functions(Path(args.repo_root).resolve() / "Eval" / "eval_time.py",
                              {"str_to_json", "unify_timestamp_format"})
    create_prompt = None
    system_prompt = None  # v4 only
    if args.prompt_variant == "v4":
        create_prompt, create_system_prompt = _shared_prompts()
        system_prompt = create_system_prompt(modal_type="av", prompt_type=args.prompt_variant)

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
    samples = samples[args.shard_id::args.num_shards]
    todo = [s for s in samples
            if args.overwrite or not (out_dir / f"sample_{s['sample_id']}_output.json").exists()]
    print(f"Samples in shard {args.shard_id}/{args.num_shards}: {len(samples)}  (to run: {len(todo)})  "
          f"| prompt variant: {args.prompt_variant}")
    if not todo:
        return

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="flash_attention_2",
    )
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)
    model.disable_talker()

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

            conversation = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}] \
                if system_prompt is not None else []
            conversation += [{
                "role": "user",
                "content": [
                    {"type": "text", "text": build_instruction(args.prompt_variant, s["question"], clip_dur, create_prompt)},
                    {"type": "video", "video": video_path, "max_pixels": MAX_PIXELS, "max_frames": 160, "fps": 2.0,
                     "video_max_pixels": VIDEO_MAX_PIXELS,
                     "video_start": float(clip_start), "video_end": float(clip_start + clip_dur)},
                ],
            }]
            text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
            inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                               padding=True, use_audio_in_video=True)
            inputs = inputs.to(model.device).to(model.dtype)

            with torch.no_grad():
                text_ids = model.generate(**inputs, use_audio_in_video=True, return_audio=False,
                                          thinker_max_new_tokens=args.max_new_tokens,
                                          talker_max_tokens=args.max_new_tokens, use_cache=True)
            generated = text_ids[0][inputs.input_ids[0].size(0):]
            response = processor.decode(generated, skip_special_tokens=True)

            events, segments, parse_error = parse_events(response, args.prompt_variant, official)
            result = {
                "sample_id": sid, "video_id": vid, "question": s["question"],
                "segment_start": s["segment_start"], "segment_end": s["segment_end"],
                "model_output": to_steps(events, clip_start, clip_dur),
                "raw_output": response,
                "timechat_segments": segments,
                "prompt_variant": args.prompt_variant,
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
            torch.cuda.empty_cache()
        if i % 25 == 0 or i == len(todo):
            rate = (time.time() - t_start) / i
            print(f"[{i}/{len(todo)}] ok={n_ok} err={n_err}  {rate:.1f}s/sample, "
                  f"ETA {rate * (len(todo) - i) / 60:.0f} min | peak GPU mem "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    print(f"\nDone: {n_ok} written, {n_err} errors → {out_dir}/")


if __name__ == "__main__":
    main()
