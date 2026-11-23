"""
Step-timeline generation for HealthVidQA (round-1, local-clip edition).

Pipeline position: runs AFTER judge_healthvidqa.py has produced
HealthVidQA_accepted.json. Takes each accepted sample, uploads the LOCAL
trimmed clip to the Gemini Files API, and asks Gemini Pro to produce a
clip-local step timeline (captions + MM:SS spans).

Key design choices:
    - We feed Gemini the TRIMMED clip, not the YouTube URL. The clip's
      timeline therefore runs from 00:00 to {video_length}, and the
      generated step timestamps are in CLIP-LOCAL time. Absolute
      answer_start/answer_end are kept in the JSON as metadata for
      provenance but never appear in the prompt.
    - We use `question_final` from the judge stage as the authoritative
      question. `question_original` is preserved for traceability.
    - Same parallel-workers + per-sample-JSON-cache + failed-samples
      pattern as the judge script, so resume / re-run is cheap.

Outputs:
    - step_outputs/sample_{id}.json  : per-sample step generation cache.
    - train_with_steps.json          : merged successes, suitable for the
                                       downstream LLM-as-judge stage.
    - generation_log.json            : every generated sample (kept for
                                       parity with the judge stage).
    - failed_samples.json            : samples that couldn't be processed.

Usage:
    python generate_steps_healthvidqa.py \\
        --input share/HealthVidQA_accepted.json \\
        --clips-dir share/clips \\
        --output-dir share/gen_round1

    # Rebuild merged outputs from per-sample cache without API calls:
    python generate_steps_healthvidqa.py \\
        --input share/HealthVidQA_accepted.json \\
        --clips-dir share/clips \\
        --output-dir share/gen_round1 \\
        --merge-only
"""

import os
import json
import time
import argparse
import threading
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait

from google import genai
from google.genai import types


# --------------------------------------------------------------------------- #
# Prompt definitions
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
    """Build the per-sample generation prompt.

    `clip_end_mmss` is the duration of the trimmed clip in MM:SS. The
    clip starts at 00:00 and ends at clip_end_mmss — the model sees no
    other time range, and all output timestamps must lie within it.
    """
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


# --------------------------------------------------------------------------- #
# Error classification
# --------------------------------------------------------------------------- #

TRANSIENT_MARKERS = (
    "429", "rate limit", "resource_exhausted", "quota",
    "timeout", "timed out",
    "503", "502", "500",
    "unavailable", "deadline exceeded",
)


def classify_error(exc):
    msg = str(exc).lower()
    for m in TRANSIENT_MARKERS:
        if m in msg:
            return "transient"
    return "other"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def seconds_to_mmss(sec):
    """Format a float/int seconds value as MM:SS (zero-padded)."""
    total = int(round(float(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def upload_and_wait(client, clip_path, poll_interval=2, max_wait=180):
    """Upload a local clip to the Files API and wait until it's ACTIVE."""
    file_obj = client.files.upload(file=str(clip_path))

    waited = 0
    while file_obj.state.name == "PROCESSING":
        if waited >= max_wait:
            raise RuntimeError(
                f"File {file_obj.name} stuck in PROCESSING after {max_wait}s"
            )
        time.sleep(poll_interval)
        waited += poll_interval
        file_obj = client.files.get(name=file_obj.name)

    if file_obj.state.name != "ACTIVE":
        raise RuntimeError(
            f"File {file_obj.name} ended in state {file_obj.state.name}"
        )
    return file_obj


def safe_delete(client, file_name):
    """Best-effort deletion of an uploaded Files API entry."""
    try:
        client.files.delete(name=file_name)
    except Exception as exc:
        print(f"   ⚠️  Failed to delete {file_name}: {exc}")


# --------------------------------------------------------------------------- #
# Gemini call
# --------------------------------------------------------------------------- #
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


def call_generator(client, model, file_obj, question, clip_end_mmss):
    """Single Gemini API call. Returns parsed JSON dict or raises."""
    user_prompt = build_gen_prompt(question, clip_end_mmss)

    response = client.models.generate_content(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=GEN_SYSTEM_PROMPT,
            response_mime_type="application/json",
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            safety_settings=SAFETY_SETTINGS,
        ),
        contents=[
            types.Content(
                parts=[
                    types.Part(
                        file_data=types.FileData(
                            mime_type="video/mp4",
                            file_uri=file_obj.uri,
                        )
                    ),
                    types.Part(text=user_prompt),
                ]
            )
        ],
    )

    raw = response.text
    if not raw:
        finish_reason = None
        try:
            finish_reason = response.candidates[0].finish_reason.name
        except (AttributeError, IndexError, TypeError):
            pass
        prompt_feedback = getattr(response, "prompt_feedback", None)
        raise RuntimeError(
            f"Empty response from generator model. finish_reason={finish_reason} "
            f"prompt_feedback={prompt_feedback}"
        )

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    return json.loads(cleaned)


def call_generator_with_retry(client, model, file_obj, question,
                              clip_end_mmss, max_retries=3, base_backoff=30):
    """Wrap call_generator with categorized retry logic."""
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            result = call_generator(
                client, model, file_obj, question, clip_end_mmss,
            )
            return result, None
        except Exception as exc:
            last_exc = exc
            category = classify_error(exc)

            if attempt >= max_retries:
                return None, {
                    "error_type": category,
                    "message": str(exc),
                    "attempts": attempt + 1,
                }

            if category == "transient":
                wait_s = base_backoff * (2 ** attempt)
                print(f"   ⏳ Transient error (attempt {attempt+1}/"
                      f"{max_retries+1}), waiting {wait_s}s: {exc}")
                time.sleep(wait_s)
            else:
                print(f"   ⏳ Other error (attempt {attempt+1}/"
                      f"{max_retries+1}), waiting 5s: {exc}")
                time.sleep(5)

    return None, {"error_type": "unknown", "message": str(last_exc)}


# --------------------------------------------------------------------------- #
# Per-sample processing
# --------------------------------------------------------------------------- #

def process_sample(sample, clips_dir, client, model,
                   per_sample_dir, base_sleep):
    """Generate steps for a single sample.

    Returns (status, fail_record).
      status in {"SKIPPED_CACHE", "SUCCESS", "FAILED"}.
    """
    sample_id = sample["sample_id"]
    video_id = sample["video_id"]
    question = sample["question_final"]      # authoritative
    question_original = sample.get("question_original")
    question_was_rewritten = sample.get("question_was_rewritten", False)
    answer_start = sample["answer_start_second"]
    answer_end = sample["answer_end_second"]
    video_length = sample.get("video_length") or (answer_end - answer_start)

    clip_end_mmss = seconds_to_mmss(video_length)

    out_path = per_sample_dir / f"sample_{sample_id}.json"
    clip_path = clips_dir / f"{sample_id}.mp4"

    # Resume cache.
    if out_path.exists():
        return "SKIPPED_CACHE", None

    if not clip_path.exists():
        print(f"\n--- ⏭️  Sample {sample_id}: clip missing, skipping ---")
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "clip_path": str(clip_path),
            "error_type": "clip_missing",
            "message": f"Clip file not found at {clip_path}",
        }

    print(f"\n--- 🎬 Generating steps for sample {sample_id} (video {video_id}) ---")
    print(f"   Question: {question[:80]}")
    print(f"   Clip:     {clip_path.name}  duration={clip_end_mmss}  "
          f"({clip_path.stat().st_size/1e6:.1f} MB)")

    try:
        file_obj = upload_and_wait(client, clip_path)
    except Exception as exc:
        print(f"   🔴 Upload failed: {exc}")
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "clip_path": str(clip_path),
            "error_type": "upload_failed",
            "message": str(exc),
        }

    try:
        gen_result, err = call_generator_with_retry(
            client, model, file_obj, question, clip_end_mmss,
        )
    finally:
        safe_delete(client, file_obj.name)

    if err is not None:
        print(f"   🔴 Failed: {err['error_type']} — {err['message'][:120]}")
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "clip_path": str(clip_path),
            **err,
        }

    steps_list = gen_result.get("steps_list", [])
    if not isinstance(steps_list, list) or len(steps_list) == 0:
        print(f"   🔴 Empty/invalid steps_list returned.")
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "clip_path": str(clip_path),
            "error_type": "empty_steps",
            "message": f"steps_list missing or empty in: {gen_result}",
        }

    # Build the per-sample record.
    record = {
        "sample_id": sample_id,
        "video_id": video_id,
        "video_url": sample.get("video_url"),
        "question": question,
        "question_original": question_original,
        "question_was_rewritten": question_was_rewritten,
        # Provenance — absolute timing from the original video.
        "answer_start_second": answer_start,
        "answer_end_second": answer_end,
        # Clip-local timing — what the steps are anchored to.
        "video_length": video_length,
        "clip_duration_mmss": clip_end_mmss,
        # The generated step timeline (clip-local MM:SS).
        "steps_list": steps_list,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    n_steps = len(steps_list)
    first = steps_list[0].get("step_caption_start")
    last = steps_list[-1].get("step_caption_end")
    print(f"   ✅ {n_steps} steps generated ({first} → {last}, "
          f"expected 00:00 → {clip_end_mmss})")

    if base_sleep > 0:
        time.sleep(base_sleep)

    return "SUCCESS", None


# --------------------------------------------------------------------------- #
# Merge step
# --------------------------------------------------------------------------- #

def merge_outputs(per_sample_dir, train_with_steps_path, generation_log_path):
    """Walk per-sample JSONs and produce merged outputs."""
    print("\n--- 📦 Merging per-sample files ---")

    per_sample_files = sorted(
        per_sample_dir.glob("sample_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    print(f"   Found {len(per_sample_files)} per-sample files.")

    all_records = []
    for p in per_sample_files:
        with p.open("r", encoding="utf-8") as f:
            rec = json.load(f)
        all_records.append(rec)

    train_with_steps_path.parent.mkdir(parents=True, exist_ok=True)
    with train_with_steps_path.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)
    with generation_log_path.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)

    n_total = len(all_records)
    avg_steps = (sum(len(r.get("steps_list", [])) for r in all_records)
                 / max(1, n_total))
    print(f"   Total generated: {n_total}")
    print(f"   Mean steps/sample: {avg_steps:.2f}")
    print(f"   Wrote {train_with_steps_path}")
    print(f"   Wrote {generation_log_path}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="Path to HealthVidQA_accepted.json (post-judge).")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing {sample_id}.mp4 clips.")
    ap.add_argument("--output-dir", required=True,
                    help="Directory for per-sample JSONs and merged outputs.")
    ap.add_argument("--model", default="gemini-3-pro-preview",
                    help="Gemini model id. Pro recommended for step quality.")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="Base sleep (seconds) between successful API calls "
                         "in each worker. Default 0 — rely on 429 backoff.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel worker threads. Pro has tighter quotas "
                         "than Flash; start at 4 and adjust.")
    ap.add_argument("--merge-only", action="store_true",
                    help="Skip API calls; just rebuild merged outputs from "
                         "the per-sample cache.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional: only process the first N samples "
                         "(for testing).")
    args = ap.parse_args()

    input_path = Path(args.input)
    clips_dir = Path(args.clips_dir)
    output_dir = Path(args.output_dir)
    per_sample_dir = output_dir / "step_outputs"
    train_with_steps_path = output_dir / "train_with_steps.json"
    generation_log_path = output_dir / "generation_log.json"
    failed_path = output_dir / "failed_samples.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    per_sample_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading input: {input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        input_samples = json.load(f)
    if args.limit is not None:
        input_samples = input_samples[:args.limit]
    print(f"   {len(input_samples)} samples to consider.")
    print(f"   Clips dir: {clips_dir}")
    print(f"   Model:     {args.model}")

    if args.merge_only:
        merge_outputs(per_sample_dir, train_with_steps_path, generation_log_path)
        return

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY env var not set.")
    client = genai.Client(api_key=api_key)

    n_success = 0
    n_skipped = 0

    if failed_path.exists():
        with failed_path.open("r", encoding="utf-8") as f:
            existing_failed = json.load(f)
        failed_by_id = {r["sample_id"]: r for r in existing_failed}
    else:
        failed_by_id = {}

    state_lock = threading.Lock()

    def flush_failed():
        tmp = failed_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(list(failed_by_id.values()), f,
                      indent=2, ensure_ascii=False)
        tmp.replace(failed_path)

    def worker(sample):
        sid = sample.get("sample_id")
        try:
            status, fail_record = process_sample(
                sample, clips_dir, client, args.model,
                per_sample_dir, args.sleep,
            )
        except Exception as exc:
            print(f"   🔴 Unexpected exception on sample {sid}: {exc}")
            traceback.print_exc()
            status = "FAILED"
            fail_record = {
                "sample_id": sid,
                "video_id": sample.get("video_id"),
                "error_type": "exception",
                "message": str(exc),
            }
        return sid, status, fail_record

    total = len(input_samples)
    workers = max(1, args.workers)
    max_inflight = workers * 4

    print(f"   Starting {workers} workers, max {max_inflight} in flight...")

    executor = ThreadPoolExecutor(max_workers=workers)
    samples_iter = iter(input_samples)
    futures = set()
    n_done = 0

    def submit_next():
        try:
            sample = next(samples_iter)
        except StopIteration:
            return False
        futures.add(executor.submit(worker, sample))
        return True

    try:
        for _ in range(max_inflight):
            if not submit_next():
                break

        while futures:
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    sid, status, fail_record = fut.result()
                except Exception as exc:
                    print(f"   🔴 Worker died unexpectedly: {exc}")
                    traceback.print_exc()
                    continue

                with state_lock:
                    if status == "SUCCESS":
                        n_success += 1
                        failed_by_id.pop(sid, None)
                    elif status == "SKIPPED_CACHE":
                        n_skipped += 1
                        failed_by_id.pop(sid, None)
                    elif status == "FAILED":
                        failed_by_id[sid] = fail_record

                    n_done += 1
                    if n_done % 100 == 0:
                        flush_failed()
                        print(f"   [progress] {n_done}/{total}  "
                              f"success={n_success} skipped={n_skipped} "
                              f"failed={len(failed_by_id)}  "
                              f"inflight={len(futures)}")

                submit_next()

    except KeyboardInterrupt:
        print("\n🛑 KeyboardInterrupt — cancelling pending work...")
        executor.shutdown(wait=True, cancel_futures=True)
        print("   In-flight workers finished.")
    finally:
        executor.shutdown(wait=True)
        with state_lock:
            flush_failed()

    print("\n" + "=" * 60)
    print("Generation pass complete.")
    print(f"   API successes: {n_success}")
    print(f"   Cache skips:   {n_skipped}")
    print(f"   Failed (need retry): {len(failed_by_id)}")
    if failed_by_id:
        by_type = {}
        for r in failed_by_id.values():
            t = r.get("error_type", "unknown")
            by_type[t] = by_type.get(t, 0) + 1
        print("   Failure breakdown:")
        for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
            print(f"      {t}: {c}")
        print(f"   Log: {failed_path}")
    print("=" * 60)

    merge_outputs(per_sample_dir, train_with_steps_path, generation_log_path)


if __name__ == "__main__":
    main()