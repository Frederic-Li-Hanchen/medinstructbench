#!/usr/bin/env python3
"""
Stage 2 of the ASR + LLM cascade baseline: step segmentation from a transcript.

For every GT sample, the cached WhisperX transcript of its video is cropped to
the sample's clip [segment_start, segment_end], converted to clip-relative
"[MM:SS - MM:SS] text" lines, and given to a text LLM with the same prompt as
the Omni models (training/prompts.py, transcript variant).  Boundaries and captions are
produced in a single call.  Decoding, parsing and the output format match
inference/run_qwen25omni.py, so the predictions go through eval/score.py unchanged.

Each output additionally stores "transcript_stats" (number of segments, seconds
of speech, speech coverage of the clip) for analyses by amount of speech.

Usage:
    python3 baselines/cascade/run_cascade_inference.py \\
        --gt-dir          data/medinstructbench/test \\
        --transcripts-dir data/transcripts_whisperx \\
        --model-path      hf_weights/Qwen2.5-7B-Instruct \\
        --output-dir      output/cascade_qwen2.5-7b
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Helpers copied verbatim from the inference script of the paper's runs (parsing and
# timestamp conversion, identical to inference/run_qwen25omni.py), so that this script
# does not import the Qwen2.5-Omni stack.

def timestamp_to_seconds(ts: str) -> float:
    """Convert a MM:SS string to total seconds."""
    parts = ts.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def _sec_to_mmss(total_sec: float) -> str:
    """Convert total seconds to a MM:SS string (rounded to nearest second)."""
    s = round(total_sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def load_samples_from_dir(gt_dir: str) -> list[dict]:
    """Load all per-sample JSON files from a ground-truth directory."""
    samples = []
    for fname in sorted(os.listdir(gt_dir)):
        if fname.endswith(".json"):
            with open(os.path.join(gt_dir, fname)) as f:
                samples.append(json.load(f))
    return samples


def _shift_steps_to_absolute(steps: list, offset_sec: float) -> list:
    """Convert clip-relative step timestamps to absolute by adding offset_sec."""
    result = []
    for step in steps:
        s = dict(step)
        if "step_caption_start" in s and "step_caption_end" in s:
            s["step_caption_start"] = _sec_to_mmss(
                timestamp_to_seconds(s["step_caption_start"]) + offset_sec
            )
            s["step_caption_end"] = _sec_to_mmss(
                timestamp_to_seconds(s["step_caption_end"]) + offset_sec
            )
        result.append(s)
    return result


def parse_model_output(raw: dict) -> dict:
    """Parse the model's raw JSON string into a structured result dict.

    The model is prompted with clip-relative timestamps (00:00 … clip_duration)
    matching the training setup.  After parsing, step timestamps are shifted
    back to absolute values by adding segment_start_sec so that the saved JSON
    and the evaluation script always work in the same coordinate system as GT.
    Strips markdown code fences if present.
    """
    text = raw["model_output"].strip()

    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:] if lines[0].startswith("```") else lines
        lines = lines[:-1] if lines[-1].strip() == "```" else lines
        text = "\n".join(lines)

    data = json.loads(text)
    steps = data.get("steps_list", [])
    offset_sec = raw.get("segment_start_sec", 0.0)
    if offset_sec > 0.0:
        steps = _shift_steps_to_absolute(steps, offset_sec)

    return {
        "sample_id": raw["sample_id"],
        "question": raw["question"],
        "video_id": raw["video_id"],
        "segment_start": raw["segment_start"],
        "segment_end": raw["segment_end"],
        "model_output": steps,
    }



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


create_prompt, create_system_prompt = _shared_prompts()

NO_SPEECH = "(no speech detected in this section)"
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


# =========================================================================
# Transcript cropping
# =========================================================================

def crop_transcript(segments: list[dict], clip_start: float, clip_end: float) -> tuple[list[dict], dict]:
    """Keep the speech inside [clip_start, clip_end), in clip-relative seconds.

    Segments fully inside the clip are kept whole.  Segments straddling a clip
    boundary are trimmed to the words whose midpoint lies inside the clip
    (words WhisperX could not align, e.g. some numerals, are dropped there).
    """
    lines = []
    for seg in segments:
        s, e = seg.get("start"), seg.get("end")
        if s is None or e is None or e <= clip_start or s >= clip_end:
            continue
        if s >= clip_start and e <= clip_end:
            text, ts, te = seg["text"], s, e
        else:
            words = [
                w for w in seg.get("words", [])
                if "start" in w and "end" in w and clip_start <= (w["start"] + w["end"]) / 2 < clip_end
            ]
            if not words:
                continue
            text = " ".join(w["word"].strip() for w in words)
            ts, te = words[0]["start"], words[-1]["end"]
        ts, te = max(ts, clip_start) - clip_start, min(te, clip_end) - clip_start
        if text.strip():
            lines.append({"start": ts, "end": te, "text": text.strip()})

    clip_dur = max(clip_end - clip_start, 1e-6)
    speech = sum(l["end"] - l["start"] for l in lines)
    stats = {
        "n_segments": len(lines),
        "speech_sec": round(speech, 2),
        "speech_coverage": round(min(speech / clip_dur, 1.0), 4),
    }
    return lines, stats


def format_transcript(lines: list[dict]) -> str:
    if not lines:
        return NO_SPEECH
    return "\n".join(
        f"[{_sec_to_mmss(math.floor(l['start']))} - {_sec_to_mmss(math.ceil(l['end']))}] {l['text']}"
        for l in lines
    )


# =========================================================================
# Main
# =========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--transcripts-dir", required=True, help="Output directory of transcribe_whisperx.py.")
    p.add_argument("--model-path", required=True, help="Text LLM (e.g. Qwen2.5-7B-Instruct, Qwen3-32B).")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prompt-type", default="v4", choices=["v4"], help="The paper's prompt (transcript variant).")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--enable-thinking", action="store_true",
                   help="Qwen3 thinking mode (off by default; ignored by models without it).")
    p.add_argument("--num-shards", type=int, default=1, help="Split samples across parallel jobs.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=0, help="Cap the number of samples (0 = all).")
    p.add_argument("--dry-run", action="store_true",
                   help="Build and save the prompts only (no model loading); for checking cropping.")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = sorted(load_samples_from_dir(args.gt_dir), key=lambda s: s["sample_id"])
    samples = samples[args.shard_id::args.num_shards]
    if args.max_samples:
        samples = samples[:args.max_samples]
    print(f"Samples in shard {args.shard_id}/{args.num_shards}: {len(samples)}")

    # ---- Build prompts ----
    jobs, transcripts = [], {}
    for s in samples:
        sid, vid = s["sample_id"], s["video_id"]
        out_path = out_dir / f"sample_{sid}_output.json"
        if out_path.exists() and not args.overwrite:
            continue
        if vid not in transcripts:
            t_path = Path(args.transcripts_dir) / f"{vid}.json"
            transcripts[vid] = json.load(open(t_path))["segments"] if t_path.exists() else None
        if transcripts[vid] is None:
            with open(out_dir / f"sample_{sid}_error.json", "w") as f:
                json.dump({"sample_id": sid, "video_id": vid, "error": "transcript not found"}, f, indent=2)
            continue

        start_sec = timestamp_to_seconds(s["segment_start"])
        end_sec = timestamp_to_seconds(s["segment_end"])
        lines, stats = crop_transcript(transcripts[vid], start_sec, end_sec)
        prompt = create_prompt(s["question"], "00:00", _sec_to_mmss(end_sec - start_sec),
                               modal_type="t", prompt_type=args.prompt_type,
                               context=format_transcript(lines))
        jobs.append({"sample": s, "start_sec": start_sec, "stats": stats,
                     "system": create_system_prompt(modal_type="t", prompt_type=args.prompt_type),
                     "prompt": prompt, "out_path": out_path})
    print(f"Prompts to run: {len(jobs)}  (no-speech clips: {sum(j['stats']['n_segments'] == 0 for j in jobs)})")

    if args.dry_run:
        with open(out_dir / "dry_run_prompts.jsonl", "w") as f:
            for j in jobs:
                f.write(json.dumps({"sample_id": j["sample"]["sample_id"], "stats": j["stats"],
                                    "system": j["system"], "prompt": j["prompt"]}) + "\n")
        print(f"Dry run: prompts written to {out_dir / 'dry_run_prompts.jsonl'}")
        return
    if not jobs:
        return

    # ---- Load model ----
    print(f"Loading {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16,
                                                 device_map="auto")
    model.eval()

    for j in jobs:
        messages = [{"role": "user", "content": j["prompt"]}]
        if j["system"] is not None:  # v4 only
            messages.insert(0, {"role": "system", "content": j["system"]})
        j["chat"] = tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=args.enable_thinking,
        )
    # Length-sorted batches minimise padding
    jobs.sort(key=lambda j: len(tokenizer(j["chat"]).input_ids))

    n_ok = n_parse_err = 0
    for b in tqdm(range(0, len(jobs), args.batch_size), desc="batches"):
        batch = jobs[b:b + args.batch_size]
        inputs = tokenizer([j["chat"] for j in batch], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        for j, text in zip(batch, texts):
            s = j["sample"]
            raw = {
                "sample_id": s["sample_id"],
                "video_id": s["video_id"],
                "question": s["question"],
                "segment_start": s["segment_start"],
                "segment_end": s["segment_end"],
                "segment_start_sec": j["start_sec"],
                "model_output": _THINK_RE.sub("", text).strip(),
            }
            try:
                final = parse_model_output(raw)
                n_ok += 1
            except Exception as e:
                raw["structuring_error"] = str(e)
                final = raw
                n_parse_err += 1
            final["transcript_stats"] = j["stats"]
            with open(j["out_path"], "w") as f:
                json.dump(final, f, indent=2)
            err_path = j["out_path"].with_name(f"sample_{s['sample_id']}_error.json")
            if err_path.exists():
                os.remove(err_path)

    print(f"\nDone: {n_ok} parsed, {n_parse_err} JSON parse failures → {out_dir}/")


if __name__ == "__main__":
    main()
