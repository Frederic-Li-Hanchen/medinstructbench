#!/usr/bin/env python3
"""
TRACE baseline (Guo et al., ICLR 2025): zero-shot dense video captioning on the test clips.

Wraps the official TRACE code (https://github.com/gyxxyg/TRACE, cloned into
third_party/TRACE) and runs a released checkpoint — by default trace-ft-youcook2,
the version fine-tuned for dense captioning of procedural (cooking) steps — on
each test *clip*, then writes predictions in the same format as the Omni
inference so that compute_evaluation_metrics.py works unchanged.

Prompt variants (--prompt-variant):
  * native (default): TRACE's dense-captioning instruction (trace/prompts/dvc.txt),
    which is also the instruction of its YouCook2 fine-tuning data
  * native_question: the sample's question, then the native instruction
  * v4: the paper's prompt (video-only variant, training/prompts.py); TRACE's output format
    is forced by its time tokens, so only the step definition can matter

Faithful to the official evaluation (trace/eval/evaluate.py):
  * llama_2 conversation template, '<sync>' appended, fp16, greedy decoding
  * 128 uniformly sampled frames, 'pad' preprocessing, frame timestamps passed in
  * output parsed from TRACE's time / score / caption tokens; the i-th timestamp
    pair is paired with the i-th caption, events without exactly 2 timestamps dropped
Adaptation for this benchmark: frames are sampled inside [segment_start,
segment_end] only, with clip-relative timestamps (process_video only samples
whole files, and its pre-decoded-frames branch is broken); predicted times are
clamped to the clip and shifted back to absolute video time.

TRACE is video-only (no audio): compare it with the v-only Omni configuration.

Runs in the isolated environment .venv-trace/ (TRACE pins transformers 4.40.1).

Usage:
    .venv-trace/bin/python baselines/trace/run_trace_inference.py \\
        --gt-dir         data/medinstructbench/test \\
        --video-base-dir data/videos_h264 \\
        --model-path     hf_weights/trace-ft-youcook2 \\
        --vision-tower   hf_weights/clip-vit-large-patch14-336 \\
        --output-dir     output/trace
"""

import argparse
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image

# Special-token ids of the TRACE vocabulary (from trace/eval/evaluate.py)
CAPTION_END = 32000           # ends a caption
TIME_SYNC, TIME_SEP = 32001, 32002
SCORE_SYNC, SCORE_SEP = 32014, 32015
TIME_MAX = 32013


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


def load_create_prompt():
    """The paper's prompt (v4, video-only variant), with its system part prepended."""
    create_prompt, create_system_prompt = _shared_prompts()

    def prompt_with_system(question, answer_start, answer_end, modal_type, prompt_type):
        # This model's chat format has no system slot we control, so the system
        # prompt is prepended to the instruction.
        system = create_system_prompt(modal_type=modal_type, prompt_type=prompt_type)
        user = create_prompt(question, answer_start, answer_end, modal_type=modal_type, prompt_type=prompt_type)
        return user if system is None else f"{system}\n\n{user}"

    return prompt_with_system


def build_instruction(variant: str, native: str, question: str, clip_dur: float, create_prompt=None) -> str:
    """Instruction text for one sample.

    native           TRACE's own dense-captioning instruction
    native_question  the question, then the native instruction
    v4               the paper's prompt, video-only variant (clip-relative 00:00 → clip end)
    """
    if variant == "native":
        return native
    if variant == "native_question":
        return f"This video answers the question: '{question}'. {native}"
    if variant == "v4":
        return create_prompt(question, "00:00", sec_to_mmss(clip_dur), modal_type="v", prompt_type=variant)
    raise ValueError(f"unknown prompt variant: {variant}")


def import_trace(trace_root: Path):
    """Import the official TRACE package as <root dir name>.trace (namespace package),
    which keeps its relative imports working without shadowing the stdlib `trace`."""
    sys.path.insert(0, str(trace_root.parent))
    pkg = f"{trace_root.name}.trace"
    return {
        "conversation": importlib.import_module(f"{pkg}.conversation"),
        "constants": importlib.import_module(f"{pkg}.constants"),
        "mm_utils": importlib.import_module(f"{pkg}.mm_utils"),
        "builder": importlib.import_module(f"{pkg}.model.builder"),
    }


def load_clip_frames(video_path: str, clip_start: float, clip_end: float, num_frames: int,
                     processor, expand2square):
    """Uniformly sample num_frames inside the clip; same preprocessing as process_video('pad')."""
    vr = VideoReader(uri=video_path, ctx=cpu(0))
    fps = float(vr.get_avg_fps())
    first = min(int(round(clip_start * fps)), len(vr) - 1)
    last = max(min(int(round(clip_end * fps)), len(vr)) - 1, first)
    frame_ids = np.linspace(first, last, num_frames, dtype=int)
    frames = vr.get_batch(frame_ids).asnumpy()
    timestamps = [[max(idx / fps - clip_start, 0.0)] for idx in frame_ids]

    background = tuple(int(x * 255) for x in processor.image_mean)
    images = [expand2square(Image.fromarray(f), background) for f in frames]
    pixels = processor.preprocess(images, return_tensors="pt")["pixel_values"]
    return pixels, timestamps


def parse_output_ids(output_ids, tokenizer, model, stop_str: str) -> dict:
    """Token-level parser copied from trace/eval/evaluate.py."""
    out = {"timestamps": [], "scores": [], "captions": []}
    cur_timestamps, cur_timestamp, cur_scores, cur_score, cur_caption = [], [], [], [], []
    for idx in output_ids:
        idx = int(idx)
        if idx <= CAPTION_END:
            if idx == CAPTION_END:
                new_caption = tokenizer.decode(cur_caption, skip_special_tokens=True)
                out["captions"].append(new_caption)
                cur_caption = []
                if stop_str in new_caption:
                    break
            else:
                cur_caption.append(idx)
        elif idx <= TIME_MAX:
            if idx == TIME_SYNC:
                if cur_timestamp:
                    cur_timestamps.append(float("".join(cur_timestamp)))
                out["timestamps"].append(cur_timestamps)
                cur_timestamps, cur_timestamp = [], []
            elif idx == TIME_SEP:
                if cur_timestamp:
                    cur_timestamps.append(float("".join(cur_timestamp)))
                cur_timestamp = []
            else:
                cur_timestamp.append(model.get_model().time_tokenizer.decode(idx - TIME_SYNC))
        else:
            if idx == SCORE_SYNC:
                if cur_score:
                    cur_scores.append(float("".join(cur_score)))
                out["scores"].append(cur_scores)
                cur_scores, cur_score = [], []
            elif idx == SCORE_SEP:
                if cur_score:
                    cur_scores.append(float("".join(cur_score)))
                cur_score = []
            else:
                cur_score.append(model.get_model().score_tokenizer.decode(idx - SCORE_SYNC))
    if cur_caption:
        out["captions"].append(tokenizer.decode(cur_caption, skip_special_tokens=True))
    return out


def to_steps(parsed: dict, clip_start: float, clip_dur: float) -> tuple[list[dict], list[dict], int]:
    """Pair timestamps with captions as in trace/eval/reformat_dvc.py, then convert to
    absolute MM:SS steps (times clamped to the clip, sorted by start)."""
    events, dropped = [], 0
    for times, caption in zip(parsed["timestamps"], parsed["captions"]):
        if len(times) != 2:
            dropped += 1
            continue
        s, e = (max(0.0, min(t, clip_dur)) for t in times)
        events.append({"start_sec": s, "end_sec": e, "caption": caption.strip()})
    events.sort(key=lambda ev: ev["start_sec"])
    steps = [
        {
            "step_caption": ev["caption"],
            "step_caption_start": sec_to_mmss(clip_start + ev["start_sec"]),
            "step_caption_end": sec_to_mmss(clip_start + ev["end_sec"]),
        }
        for ev in events
    ]
    return steps, events, dropped


# =========================================================================
# Main
# =========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--video-base-dir", nargs="+", required=True,
                   help="One or more video dirs, searched in order (put replacement videos first).")
    p.add_argument("--model-path", required=True, help="TRACE checkpoint (e.g. trace-ft-youcook2).")
    p.add_argument("--vision-tower", required=True, help="Local openai/clip-vit-large-patch14-336.")
    p.add_argument("--trace-root", default="third_party/TRACE", help="Clone of the TRACE repository.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prompt-file", default=None,
                   help="Instruction file (default: <trace-root>/trace/prompts/dvc.txt).")
    p.add_argument("--prompt-variant", default="native_question", choices=["native", "native_question", "v4"],
                   help="native: TRACE's DVC instruction; native_question: question + native "
                        "(default, selected for the paper); v4: the paper's prompt (video-only variant).")
    p.add_argument("--num-frames", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--subset-seed", type=int, default=None,
                   help="With --max-samples: draw a random subset with this seed instead of the first N.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    trace_root = Path(args.trace_root).resolve()
    T = import_trace(trace_root)
    prompt_file = Path(args.prompt_file) if args.prompt_file else trace_root / "trace" / "prompts" / "dvc.txt"
    native_instruction = prompt_file.read_text().strip()
    create_prompt = load_create_prompt() if args.prompt_variant == "v4" else None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = sorted((json.load(open(f)) for f in Path(args.gt_dir).glob("*.json")),
                     key=lambda s: s["sample_id"])
    if args.max_samples:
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

    # ---- Model (official loader; vision-tower path redirected to the local CLIP copy) ----
    model_name = T["mm_utils"].get_model_name_from_path(args.model_path)
    tokenizer, model, processor, _ = T["builder"].load_pretrained_model(
        args.model_path, None, model_name, device=args.device,
        mm_vision_tower=str(Path(args.vision_tower).resolve()),
    )
    model = model.to(args.device)
    model.eval()

    conv_templates = T["conversation"].conv_templates
    SeparatorStyle = T["conversation"].SeparatorStyle
    video_token = T["constants"].DEFAULT_MMODAL_TOKEN["VIDEO"]

    def encode_prompt(instruction: str):
        conv = conv_templates["llama_2"].copy()
        conv.append_message(conv.roles[0], video_token + "\n" + instruction)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt() + "<sync>"
        stop_str = conv.sep if conv.sep_style in [SeparatorStyle.SINGLE] else conv.sep2
        ids = T["mm_utils"].tokenizer_MMODAL_token_all(prompt, tokenizer, return_tensors="pt").unsqueeze(0).to(args.device)
        return ids, ids.ne(tokenizer.pad_token_id).long().to(args.device), stop_str

    first = todo[0]
    print("Instruction (first sample):\n" + build_instruction(
        args.prompt_variant, native_instruction, first["question"],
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
            pixels, frame_ts = load_clip_frames(video_path, clip_start, clip_start + clip_dur,
                                                args.num_frames, processor, T["mm_utils"].expand2square)
            pixels = pixels.to(dtype=torch.float16, device=args.device, non_blocking=True)
            input_ids, attention_mask, stop_str = encode_prompt(build_instruction(
                args.prompt_variant, native_instruction, s["question"], clip_dur, create_prompt))

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids, attention_mask=attention_mask,
                    images_or_videos=[pixels], modal_list=["video"],
                    do_sample=False, temperature=0.0, max_new_tokens=args.max_new_tokens,
                    use_cache=True, pad_token_id=tokenizer.eos_token_id,
                    video_timestamps=[frame_ts], heads=[1],
                )
            parsed = parse_output_ids(output_ids[0], tokenizer, model, stop_str)
            steps, events, dropped = to_steps(parsed, clip_start, clip_dur)
            with open(out_path, "w") as f:
                json.dump({
                    "sample_id": sid, "video_id": vid, "question": s["question"],
                    "segment_start": s["segment_start"], "segment_end": s["segment_end"],
                    "model_output": steps,
                    "trace_events": events,          # clip-relative seconds, for traceability
                    "trace_dropped_events": dropped,  # events without exactly 2 timestamps
                    "prompt_variant": args.prompt_variant,
                }, f, indent=2)
            if err_path.exists():
                os.remove(err_path)
            n_ok += 1
        except Exception as e:
            n_err += 1
            print(f"[ERROR] sample {sid}: {type(e).__name__}: {e}", flush=True)
            with open(err_path, "w") as f:
                json.dump({"sample_id": sid, "video_id": vid, "error": f"{type(e).__name__}: {e}"}, f, indent=2)
        if i % 50 == 0 or i == len(todo):
            rate = (time.time() - t_start) / i
            print(f"[{i}/{len(todo)}] ok={n_ok} err={n_err}  {rate:.1f}s/sample, "
                  f"ETA {rate * (len(todo) - i) / 60:.0f} min", flush=True)

    print(f"\nDone: {n_ok} written, {n_err} errors → {out_dir}/")


if __name__ == "__main__":
    main()
