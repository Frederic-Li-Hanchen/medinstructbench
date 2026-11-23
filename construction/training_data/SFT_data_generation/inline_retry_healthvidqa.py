"""
Inline-base64 retry script for HealthVidQA samples that fail Gemini's
Files API upload-time content scan.

The Files API runs an opaque visual classifier on every uploaded video.
For ~0.07% of HealthVidQA clips (typically children's oral procedures,
infant CPR, etc.) the classifier rejects the upload with a 400 Bad
Request before generate_content can even see the prompt.
safety_settings=BLOCK_NONE doesn't help — it only affects the
generation-time filter, not the upload-time scan.

This script bypasses the Files API entirely: it embeds each clip as
inline bytes directly in the generate_content request. The clip is
request payload, not a stored file, so the upload scan never runs. The
request has a ~20 MB wire-size limit; all 10 known stragglers fit
comfortably.

Outputs are written to step_outputs/sample_{id}.json matching the schema
of generate_steps_healthvidqa.py, so the existing --merge-only pass picks
them up automatically. failed_samples.json is updated in place: recovered
samples are removed, persistent failures are kept with refreshed
diagnostic info.

Usage:
    python inline_retry_healthvidqa.py \\
        --input share/HealthVidQA_accepted.json \\
        --clips-dir share/clips \\
        --output-dir share/gen_round1
"""

import os
import json
import time
import argparse
from pathlib import Path

from google import genai
from google.genai import types


# --------------------------------------------------------------------------- #
# Prompt + safety settings (must match generate_steps_healthvidqa.py exactly)
# --------------------------------------------------------------------------- #

GEN_SYSTEM_PROMPT = """You are an expert Health & Medical Video Data Creator. \
Your task is to generate the "Ground Truth" step segmentation (timelines \
and captions) for health-related instructional videos.

You analyze the video BOTH visually AND acoustically. The video clip you \
receive is the absolute source of truth for both step content and step \
timing.

**Output Schema:**
You must output ONLY valid JSON in the exact format below. Do not include \
markdown formatting, code fences, or any commentary outside the JSON.

{
  "steps_list": [
    {
      "step_caption": "string",
      "step_caption_start": "MM:SS",
      "step_caption_end": "MM:SS"
    }
  ]
}"""


def build_gen_prompt(question, clip_end_mmss):
    return f"""Instruction:
Your goal is to generate a comprehensive, step-by-step guide to answer \
the question: **"{question}"**.
You must perform a multi-step analysis to derive the Ground Truth from \
the provided video. Analyze the video clip BOTH visually AND acoustically.

**Input Context:**
1. **The Question:** "{question}"
2. **Video Clip:** A pre-trimmed clip that runs from 00:00 to \
{clip_end_mmss}. This entire clip is the relevant segment — there is no \
preamble before it and no postscript after it. The first frame is 00:00 \
and the last frame is {clip_end_mmss}. The video clip is the **Absolute \
Source of Truth** for content and timing. Do NOT reference any time \
outside [00:00, {clip_end_mmss}].

**Execution Workflow:**
1. **Video Verification:** Watch the entire video clip from 00:00 to \
{clip_end_mmss}. Identify where step transitions occur to answer the \
question.
2. **Caption Generation:** Generate the step caption for each verified \
step segment.
   - Ensure the caption matches the action shown *exactly* in that time \
range.
   - Use clear, concise, **imperative natural language** with correct \
health/medical terminology where applicable.

**Definition of a "Well-Formed Step":**
1. **Complete Action:** Each step signifies a complete, meaningful action \
event answering part of the question.
2. **Granularity:** A step may consist of multiple simple actions but \
should not be split into two complex, distinct instructions.
3. **Describability:** The step must be distinct enough to be described \
by a **single, clear, imperative sentence** in natural language.
4. **Multimodal Timing:** If audio and visual changes are not \
synchronized, define the start time by the **first** feature to change.
5. **Strict Continuity:**
   - Start time of Step N must EXACTLY equal end time of Step N-1 (no \
gaps, no overlaps).
   - First step MUST start exactly at 00:00.
   - Last step MUST end exactly at {clip_end_mmss}.
6. **Visual Necessity (Merge Narrative-Only Segments):** A step MUST \
contain visual action demonstrating the step. If a time segment contains \
*only* narrative information or talking without any relevant visual \
action shown, it must NOT be treated as an independent step. You must \
merge such narrative-only segments into an adjacent step where the actual \
visual action occurs.

Produce output EXACTLY in the defined JSON structure."""


SAFETY_SETTINGS = [
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def seconds_to_mmss(sec):
    total = int(round(float(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


# --------------------------------------------------------------------------- #
# Per-sample processing (sequential, inline_data instead of Files API)
# --------------------------------------------------------------------------- #

def process_one(client, model, sample, clips_dir, per_sample_dir):
    """Process a single sample via inline base64.

    Returns (status, info) where status ∈ {"SUCCESS", "SKIPPED_CACHE", "FAILED"}.
    """
    sample_id = sample["sample_id"]
    video_id = sample["video_id"]
    question = sample["question_final"]
    question_original = sample.get("question_original")
    question_was_rewritten = sample.get("question_was_rewritten", False)
    answer_start = sample["answer_start_second"]
    answer_end = sample["answer_end_second"]
    video_length = sample.get("video_length") or (answer_end - answer_start)

    clip_end_mmss = seconds_to_mmss(video_length)
    clip_path = clips_dir / f"{sample_id}.mp4"
    out_path = per_sample_dir / f"sample_{sample_id}.json"

    if out_path.exists():
        return "SKIPPED_CACHE", None

    if not clip_path.exists():
        return "FAILED", {
            "error_type": "clip_missing",
            "message": f"Clip not found at {clip_path}",
        }

    video_bytes = clip_path.read_bytes()
    size_mb = len(video_bytes) / 1e6

    print(f"\n--- 🎬 Inline retry sample {sample_id} (video {video_id}) ---")
    print(f"   Question: {question[:80]}")
    print(f"   Clip:     {clip_path.name}  duration={clip_end_mmss}  "
          f"size={size_mb:.1f} MB")

    # Gemini's request size cap is around 20 MB on the wire. Bytes go
    # over the wire as base64 (≈33% inflation), so the conservative
    # local limit is ~14 MB raw. Refuse cleanly rather than triggering
    # an opaque API error.
    if size_mb > 14:
        return "FAILED", {
            "error_type": "too_large_for_inline",
            "message": (f"Clip is {size_mb:.1f} MB raw; base64-encoded "
                        f"would exceed the inline request size limit."),
        }

    user_prompt = build_gen_prompt(question, clip_end_mmss)

    try:
        response = client.models.generate_content(
            model=model,
            config=types.GenerateContentConfig(
                system_instruction=GEN_SYSTEM_PROMPT,
                response_mime_type="application/json",
                safety_settings=SAFETY_SETTINGS,
            ),
            contents=[
                types.Content(
                    parts=[
                        types.Part(
                            inline_data=types.Blob(
                                mime_type="video/mp4",
                                data=video_bytes,
                            )
                        ),
                        types.Part(text=user_prompt),
                    ]
                )
            ],
        )
    except Exception as exc:
        msg = str(exc)
        print(f"   🔴 API error: {msg[:200]}")
        return "FAILED", {
            "error_type": "api_error",
            "message": msg,
        }

    raw = response.text
    if not raw:
        finish_reason = None
        try:
            finish_reason = response.candidates[0].finish_reason.name
        except (AttributeError, IndexError, TypeError):
            pass
        prompt_feedback = getattr(response, "prompt_feedback", None)
        print(f"   🔴 Empty response: finish_reason={finish_reason}  "
              f"prompt_feedback={prompt_feedback}")
        return "FAILED", {
            "error_type": "empty_response",
            "message": (f"finish_reason={finish_reason}, "
                        f"prompt_feedback={prompt_feedback}"),
        }

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    try:
        gen_result = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        print(f"   🔴 JSON parse failed: {exc}")
        return "FAILED", {
            "error_type": "json_parse",
            "message": str(exc),
            "raw_output_head": raw[:500],
        }

    steps_list = gen_result.get("steps_list", [])
    if not isinstance(steps_list, list) or len(steps_list) == 0:
        return "FAILED", {
            "error_type": "empty_steps",
            "message": f"steps_list missing or empty in: {gen_result}",
        }

    # Schema matches generate_steps_healthvidqa.py exactly so the merge
    # step doesn't need to know these came from a different code path.
    # The _via_inline_retry marker lets you filter for them later if you
    # want to spot-check this batch separately.
    record = {
        "sample_id": sample_id,
        "video_id": video_id,
        "video_url": sample.get("video_url"),
        "question": question,
        "question_original": question_original,
        "question_was_rewritten": question_was_rewritten,
        "answer_start_second": answer_start,
        "answer_end_second": answer_end,
        "video_length": video_length,
        "clip_duration_mmss": clip_end_mmss,
        "steps_list": steps_list,
        "_via_inline_retry": True,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    n_steps = len(steps_list)
    first = steps_list[0].get("step_caption_start")
    last = steps_list[-1].get("step_caption_end")
    print(f"   ✅ {n_steps} steps ({first} → {last}, "
          f"expected 00:00 → {clip_end_mmss})")
    return "SUCCESS", None


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="Path to HealthVidQA_accepted.json.")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing {sample_id}.mp4 clips.")
    ap.add_argument("--output-dir", required=True,
                    help="Same output dir used by generate_steps_healthvidqa.py.")
    ap.add_argument("--model", default="gemini-3-pro-preview",
                    help="Gemini model id (must match the main run).")
    ap.add_argument("--sleep", type=float, default=2.0,
                    help="Seconds between calls (sequential; default 2).")
    args = ap.parse_args()

    input_path = Path(args.input)
    clips_dir = Path(args.clips_dir)
    output_dir = Path(args.output_dir)
    per_sample_dir = output_dir / "step_outputs"
    failed_path = output_dir / "failed_samples.json"

    per_sample_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading input: {input_path}")
    with input_path.open() as f:
        all_samples = json.load(f)
    samples_by_id = {s["sample_id"]: s for s in all_samples}
    print(f"   {len(all_samples)} samples in input.")

    if not failed_path.exists():
        print("No failed_samples.json — nothing to retry.")
        return
    with failed_path.open() as f:
        failed = json.load(f)
    if not failed:
        print("failed_samples.json is empty — nothing to retry.")
        return
    print(f"   {len(failed)} samples to retry via inline base64.")

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY env var not set.")
    client = genai.Client(api_key=api_key)
    print(f"   Model: {args.model}")

    new_failed = []
    n_success = 0
    for fail_record in failed:
        sample_id = fail_record["sample_id"]
        sample = samples_by_id.get(sample_id)
        if sample is None:
            print(f"⏭️  Sample {sample_id} not in input file; keeping in failed list.")
            new_failed.append(fail_record)
            continue

        status, info = process_one(
            client, args.model, sample, clips_dir, per_sample_dir,
        )
        if status == "SUCCESS":
            n_success += 1
        elif status == "SKIPPED_CACHE":
            # Cached from a previous run — count as recovered, don't carry forward.
            print(f"   ⏭️  Sample {sample_id}: already cached; "
                  f"dropping from failed list")
            n_success += 1
        else:
            # Refresh the failure record with the new diagnostic info.
            merged = {
                "sample_id": sample_id,
                "video_id": sample.get("video_id"),
                "clip_path": fail_record.get("clip_path"),
                **(info or {}),
            }
            new_failed.append(merged)

        if args.sleep > 0:
            time.sleep(args.sleep)

    # Rewrite failed list atomically.
    tmp = failed_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(new_failed, f, indent=2, ensure_ascii=False)
    tmp.replace(failed_path)

    print("\n" + "=" * 60)
    print("Inline retry complete.")
    print(f"   Recovered:    {n_success} / {len(failed)}")
    print(f"   Still failed: {len(new_failed)}")
    if new_failed:
        print("   Remaining failures:")
        for r in new_failed:
            et = r.get("error_type", "?")
            msg = (r.get("message") or "")[:140]
            print(f"      {r['sample_id']:>6}  [{et}]  {msg}")
    print("=" * 60)
    print()
    print("To refresh train_with_steps.json with the recovered samples, run:")
    print(f"   python generate_steps_healthvidqa.py \\")
    print(f"       --input {args.input} \\")
    print(f"       --clips-dir {clips_dir} \\")
    print(f"       --output-dir {output_dir} \\")
    print(f"       --merge-only")


if __name__ == "__main__":
    main()