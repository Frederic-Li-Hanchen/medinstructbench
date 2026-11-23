"""
LLM-as-judge quality filter for HealthVidQA samples (local-clip edition).

Pipeline position: runs AFTER refine_healthvidqa.py (duration filter) and
the clip-trimming step, and BEFORE step-timeline generation. Takes each
sample, uploads the LOCAL trimmed clip to the Gemini Files API, and
performs two internal judgments in a single call:

    1. Health-instructional gate: is this a tutorial where the task being
       demonstrated is health-related? (Narrow, task-focused reading: a
       demonstrator performing a health/medical/wellness procedure.) We
       deliberately do NOT separate "is it health" from "is it
       instructional" — they form one natural category ("health tutorial")
       and the model judges them as one. We also do NOT ask for step
       counting or multi-action structure: those are unreliable on Flash
       + low-res, and the downstream step-timeline pipeline is the right
       place to catch "no real procedure here."
    2. Question topic check: does the original question's topic match
       what the video shows? If not, rewrite as a "how to ..." question.
       (We deliberately do NOT police phrasing — only topic mismatch
       triggers a rewrite.)

The gates short-circuit: a sample failing Gate 1 has all later fields
set to null in the JSON.

Outputs:
    - train_refined.json    : accepted samples, resequenced sample_ids,
                              corrected questions (drop-in replacement for
                              the downstream step-generation script).
    - judge_log.json        : every judged sample (accept or reject),
                              keyed by ORIGINAL sample_id.
    - failed_samples.json   : samples that couldn't be processed
                              (missing clip file, persistent API errors).
    - judge_outputs/        : per-sample JSON cache, used as a resume cache.

Usage:
    python judge_healthvidqa.py \\
        --input HealthVidQA_refined.json \\
        --clips-dir clips \\
        --output-dir judge_output

    # Rebuild merged outputs from per-sample cache without API calls:
    python judge_healthvidqa.py \\
        --input HealthVidQA_refined.json \\
        --clips-dir clips \\
        --output-dir judge_output \\
        --merge-only
"""

import os
import json
import time
import argparse
import threading
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, FIRST_COMPLETED, wait

from google import genai
from google.genai import types


# --------------------------------------------------------------------------- #
# Prompt definitions
# --------------------------------------------------------------------------- #

JUDGE_SYSTEM_PROMPT = """You are an expert Medical Video Data Curator. Your job is to audit \
samples from an automatically-curated instructional-video dataset and decide \
whether each sample is usable for training a model to produce step-by-step \
timelines and captions.

You analyze the video BOTH visually AND acoustically. You ground every judgment \
in what the video actually shows and says.

You output ONLY valid JSON matching the schema the user specifies. No \
markdown, no code fences, no commentary outside the JSON."""


def build_judge_prompt(question):
    """Single-call prompt with two short-circuiting gates."""
    return f"""You are auditing one short video clip from a curated medical \
instructional-video dataset.

The clip's original associated question is:
  "{question}"

Perform the following TWO gates sequentially. Short-circuit on failure: if \
Gate 1 fails, set all later fields to null and stop reasoning.

============================================================
STEP 1 — Describe what the clip actually shows.
============================================================
Write 1-3 sentences describing the visible actions AND the narration content \
in the clip. Be concrete: what is the demonstrator doing, what objects are \
involved, what are they saying? This grounds every later judgment, so be \
accurate. Always fill this field, even if Gate 1 fails.

============================================================
GATE 1 — Is this a HEALTH-RELATED INSTRUCTIONAL video?
============================================================
A health-related instructional video is a tutorial in which the task being \
demonstrated is itself health-related — a hands-on demonstration of how to \
perform a medical, therapeutic, or health-related procedure that the viewer \
could carry out or learn from.

Use your own judgment for what counts as health-related. The concept is \
broad enough to include clinical procedures, medical or therapeutic device \
use, rehabilitation and physical-therapy exercises, fitness technique \
performed for a clear health purpose, hygiene with a health angle, mental \
health practices, medication and wound-care procedures, and similar \
hands-on health tasks. Do not over-constrain to a narrow checklist — if a \
reasonable medical professional would call the clip a health tutorial, it \
qualifies.

However, REJECT (set is_health_instructional = false) for any of:
  - Talking-head lectures or interviews with no hands-on demonstration
  - Product unboxing, reviews, or advertisements, including of medical
    devices (we want demonstrated USE, not commentary about the product)
  - General cooking, including "healthy recipes," unless it is clinical
    nutrition for a specific medical condition
  - Beauty or cosmetic content where the goal is appearance, not health
    (general makeup, hair styling, cosmetic skincare)
  - Lifestyle vlogs, personal stories, testimonials, news segments
  - Pure anatomy or biology lectures with no demonstration
  - Animated explainers, motion-graphic videos, or slideshows of text or
    bullet points with no human demonstration
  - Veterinary or animal-care content
  - Tutorials for a skill that is not itself health-related (e.g. "how to
    play guitar," "how to fix a sink"), even if framed with a health
    hook

We are deliberately NOT asking you to judge step structure, count actions, \
or assess whether the procedure has multiple phases. Just decide whether \
the clip is a hands-on health tutorial.

If is_health_instructional = false: set later question fields to null and \
stop.

============================================================
GATE 2 — Does the original question's TOPIC match the clip?
============================================================
Evaluate ONLY topic match, not phrasing. We do not care whether the wording \
is awkward — we only care whether the question is about the same task the \
video demonstrates.

  - "topic_match"    : the question's topic matches what the video shows.
                       Keep the original question verbatim.
  - "topic_mismatch" : the question's topic does NOT match the video.
                       You must rewrite it.

When rewriting, the new question MUST:
  - Start with "how to" (instructional style)
  - Describe the actual task shown in the video
  - Be concrete enough that the clip is a plausible answer
  - Use correct medical terminology where applicable

Set question_was_rewritten accordingly. question_final must always be \
non-null when this gate runs (it's either the original verbatim or your \
rewrite).

============================================================
OUTPUT — return EXACTLY this JSON structure, no extra keys, no markdown:
============================================================

{{
  "what_video_shows": "string (1-3 sentences, always required)",
  "is_health_instructional": true | false,
  "question_topic_status": "topic_match" | "topic_mismatch" | null,
  "question_was_rewritten": true | false | null,
  "question_final": "string" | null,
  "verdict": "accept" | "reject",
  "reject_reason": null | "not_health_instructional",
  "judge_notes": "string (brief observations, optional)"
}}

Verdict rules:
  - reject + reject_reason="not_health_instructional"
      if is_health_instructional = false
  - accept otherwise. question_final must be non-null when accepted.
"""


# --------------------------------------------------------------------------- #
# Error classification
# --------------------------------------------------------------------------- #

# Transient/rate-limit markers worth retrying with backoff.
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
# Files API helpers
# --------------------------------------------------------------------------- #

def upload_and_wait(client, clip_path, poll_interval=2, max_wait=180):
    """Upload a local clip to the Files API and wait until it's ACTIVE.

    Videos go through a PROCESSING state after upload; we have to wait
    before referencing them in generate_content.

    Returns the file object on success; raises on failure or timeout.
    """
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
    """Delete a Files API entry; never raise (cleanup is best-effort)."""
    try:
        client.files.delete(name=file_name)
    except Exception as exc:
        print(f"   ⚠️  Failed to delete {file_name}: {exc}")


# --------------------------------------------------------------------------- #
# Gemini call
# --------------------------------------------------------------------------- #

def call_judge(client, model, file_obj, question):
    """Single Gemini API call. Returns parsed JSON dict or raises.

    The video part uses media_resolution=low to keep per-frame token cost
    down; we're doing action recognition, not fine visual inspection.
    """
    user_prompt = build_judge_prompt(question)

    response = client.models.generate_content(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            response_mime_type="application/json",
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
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
        raise RuntimeError("Empty response from judge model")

    # Defensive cleanup — response_mime_type=application/json should
    # already give us clean JSON, but strip stray fences just in case.
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    return json.loads(cleaned)


def call_judge_with_retry(client, model, file_obj, question,
                          max_retries=3, base_backoff=30):
    """Wrap call_judge with categorized retry logic.

    Returns (parsed_json, error_info). Exactly one is non-None.
    """
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            result = call_judge(client, model, file_obj, question)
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
                wait = base_backoff * (2 ** attempt)
                print(f"   ⏳ Transient error (attempt {attempt+1}/"
                      f"{max_retries+1}), waiting {wait}s: {exc}")
                time.sleep(wait)
            else:
                # "other" — short wait, retry once. Covers transient JSON
                # parse glitches and unknown API hiccups.
                print(f"   ⏳ Other error (attempt {attempt+1}/"
                      f"{max_retries+1}), waiting 5s: {exc}")
                time.sleep(5)

    return None, {"error_type": "unknown", "message": str(last_exc)}


# --------------------------------------------------------------------------- #
# Per-sample processing
# --------------------------------------------------------------------------- #

def process_sample(sample, clips_dir, client, model,
                   per_sample_dir, base_sleep):
    """Judge a single sample.

    Returns (status, fail_record).
      status in {"SKIPPED_CACHE", "SUCCESS", "FAILED"}.
      fail_record is None unless status == "FAILED".
    """
    sample_id = sample["sample_id"]
    video_id = sample["video_id"]
    question = sample["question"]
    answer_start = sample["answer_start_second"]
    answer_end = sample["answer_end_second"]

    out_path = per_sample_dir / f"sample_{sample_id}.json"
    clip_path = clips_dir / f"{sample_id}.mp4"

    # Resume cache: skip if already judged.
    if out_path.exists():
        return "SKIPPED_CACHE", None

    # Skip samples whose clip file is missing (failed download upstream).
    if not clip_path.exists():
        print(f"\n--- ⏭️  Sample {sample_id}: clip missing, skipping ---")
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "clip_path": str(clip_path),
            "error_type": "clip_missing",
            "message": f"Clip file not found at {clip_path}",
        }

    print(f"\n--- 🎬 Judging sample {sample_id} (video {video_id}) ---")
    print(f"   Question: {question[:80]}")
    print(f"   Clip:     {clip_path.name}  ({clip_path.stat().st_size/1e6:.1f} MB)")

    # Upload to Files API and wait for ACTIVE.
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
        judge_result, err = call_judge_with_retry(
            client, model, file_obj, question,
        )
    finally:
        # Always clean up uploaded files so we stay under the 20 GB quota.
        safe_delete(client, file_obj.name)

    if err is not None:
        print(f"   🔴 Failed: {err['error_type']} — {err['message'][:120]}")
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "clip_path": str(clip_path),
            **err,
        }

    # Build the per-sample record: merge input metadata + judge verdict.
    record = {
        "sample_id": sample_id,                # original id, preserved
        "video_id": video_id,
        "video_url": sample.get("video_url"),
        "answer_start_second": answer_start,
        "answer_end_second": answer_end,
        "video_length": sample.get("video_length"),
        "question_original": question,
        # Judge fields (unpacked explicitly for schema stability):
        "what_video_shows":        judge_result.get("what_video_shows"),
        "is_health_instructional": judge_result.get("is_health_instructional"),
        "question_topic_status":   judge_result.get("question_topic_status"),
        "question_was_rewritten":  judge_result.get("question_was_rewritten"),
        "question_final":          judge_result.get("question_final"),
        "verdict":                 judge_result.get("verdict"),
        "reject_reason":           judge_result.get("reject_reason"),
        "judge_notes":             judge_result.get("judge_notes"),
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    if record["verdict"] == "accept":
        rewritten_tag = " (rewritten)" if record["question_was_rewritten"] else ""
        print(f"   ✅ ACCEPT — {record['question_final'][:80]}{rewritten_tag}")
    else:
        print(f"   ❌ REJECT — {record['reject_reason']}")

    if base_sleep > 0:
        time.sleep(base_sleep)

    return "SUCCESS", None


# --------------------------------------------------------------------------- #
# Merge step
# --------------------------------------------------------------------------- #

def merge_outputs(per_sample_dir, input_samples,
                  train_refined_path, judge_log_path):
    """Walk per-sample JSONs and produce the two merged files."""
    print("\n--- 📦 Merging per-sample files ---")

    by_id = {s["sample_id"]: s for s in input_samples}

    per_sample_files = sorted(
        per_sample_dir.glob("sample_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    print(f"   Found {len(per_sample_files)} per-sample files.")

    judge_log = []
    accepted_records = []

    for p in per_sample_files:
        with p.open("r", encoding="utf-8") as f:
            rec = json.load(f)
        judge_log.append(rec)

        if rec.get("verdict") != "accept":
            continue

        orig = by_id.get(rec["sample_id"])
        if orig is None:
            print(f"   ⚠️  Accepted sample {rec['sample_id']} not found "
                  f"in current input file; skipping in train_refined.")
            continue

        accepted_records.append({
            # sample_id assigned after sorting, below
            "question": rec["question_final"],
            "answer_start_second": orig["answer_start_second"],
            "answer_end_second": orig["answer_end_second"],
            "video_length": orig.get("video_length"),
            "video_url": orig.get("video_url"),
            "video_id": orig["video_id"],
        })

    # Resequence sample_ids 1..N in the refined output.
    for new_id, rec in enumerate(accepted_records, start=1):
        accepted_records[new_id - 1] = {"sample_id": new_id, **rec}

    train_refined_path.parent.mkdir(parents=True, exist_ok=True)
    with train_refined_path.open("w", encoding="utf-8") as f:
        json.dump(accepted_records, f, indent=2, ensure_ascii=False)
    with judge_log_path.open("w", encoding="utf-8") as f:
        json.dump(judge_log, f, indent=2, ensure_ascii=False)

    # Summary
    n_accept = sum(1 for r in judge_log if r.get("verdict") == "accept")
    n_reject = sum(1 for r in judge_log if r.get("verdict") == "reject")
    n_rewritten = sum(1 for r in judge_log
                      if r.get("verdict") == "accept"
                      and r.get("question_was_rewritten"))
    reject_reasons = {}
    for r in judge_log:
        if r.get("verdict") == "reject":
            reason = r.get("reject_reason") or "unknown"
            reject_reasons[reason] = reject_reasons.get(reason, 0) + 1

    print(f"   Accepted: {n_accept}  (rewritten questions: {n_rewritten})")
    print(f"   Rejected: {n_reject}")
    for reason, cnt in sorted(reject_reasons.items(), key=lambda x: -x[1]):
        print(f"      {reason}: {cnt}")
    print(f"   Wrote {train_refined_path}")
    print(f"   Wrote {judge_log_path}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="Path to duration-refined HealthVidQA JSON.")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing {sample_id}.mp4 clips.")
    ap.add_argument("--output-dir", required=True,
                    help="Directory for per-sample JSONs and merged outputs.")
    ap.add_argument("--model", default="gemini-3-flash-preview",
                    help="Gemini model id.")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="Base sleep (seconds) between successful API calls "
                         "in each worker. Default 0 — rely on 429 backoff.")
    ap.add_argument("--workers", type=int, default=8,
                    help="Number of parallel worker threads. Start at 8 and "
                         "raise if you see no 429s; lower if 429s are frequent.")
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
    per_sample_dir = output_dir / "judge_outputs"
    train_refined_path = output_dir / "train_refined.json"
    judge_log_path = output_dir / "judge_log.json"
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

    if args.merge_only:
        merge_outputs(per_sample_dir, input_samples,
                      train_refined_path, judge_log_path)
        return

    # Set up Gemini client.
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY env var not set.")
    client = genai.Client(api_key=api_key)

    # Process samples in parallel. Each worker is I/O-bound (Files API
    # upload → wait for ACTIVE → generate → delete), so threads work
    # fine; the GIL isn't a bottleneck. We bound the number of pending
    # futures to avoid holding 60k tasks in memory at once.
    n_success = 0
    n_skipped = 0

    # Preserve existing failures across re-runs; if a previously-failed
    # sample now succeeds (e.g. clip was re-downloaded), drop it from
    # the failed list.
    if failed_path.exists():
        with failed_path.open("r", encoding="utf-8") as f:
            existing_failed = json.load(f)
        failed_by_id = {r["sample_id"]: r for r in existing_failed}
    else:
        failed_by_id = {}

    # Lock guarding shared state (failed_by_id, counters, file flushes).
    state_lock = threading.Lock()

    def flush_failed():
        """Atomic-ish write of the failed list. Hold state_lock when calling."""
        tmp = failed_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(list(failed_by_id.values()), f,
                      indent=2, ensure_ascii=False)
        tmp.replace(failed_path)

    def worker(sample):
        """Run in a thread. Returns (sample_id, status, fail_record)."""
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
    # Cap pending futures so we don't materialize all 60k tasks at once.
    max_inflight = workers * 4

    print(f"   Starting {workers} workers, max {max_inflight} in flight...")

    executor = ThreadPoolExecutor(max_workers=workers)
    samples_iter = iter(input_samples)
    futures = set()
    n_done = 0

    def submit_next():
        """Submit the next sample to the pool, if any remain."""
        try:
            sample = next(samples_iter)
        except StopIteration:
            return False
        futures.add(executor.submit(worker, sample))
        return True

    try:
        # Prime the pool with up to max_inflight tasks.
        for _ in range(max_inflight):
            if not submit_next():
                break

        # Drain + refill loop. Each time a future finishes, submit the
        # next one (if any). This keeps the pool ~saturated without
        # ever holding more than max_inflight futures.
        while futures:
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    sid, status, fail_record = fut.result()
                except Exception as exc:
                    # Should be unreachable — worker() catches everything —
                    # but be defensive about pool-level failures.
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
                    # Periodic progress + flush. Every 200 completions.
                    if n_done % 200 == 0:
                        flush_failed()
                        print(f"   [progress] {n_done}/{total}  "
                              f"success={n_success} skipped={n_skipped} "
                              f"failed={len(failed_by_id)}  "
                              f"inflight={len(futures)}")

                # Keep the pipeline full.
                submit_next()

    except KeyboardInterrupt:
        print("\n🛑 KeyboardInterrupt — cancelling pending work...")
        # cancel_futures requires Python 3.9+. Cancels queued-but-not-started
        # futures; in-flight ones run to completion.
        executor.shutdown(wait=True, cancel_futures=True)
        print("   In-flight workers finished.")
    finally:
        executor.shutdown(wait=True)
        # Always persist failures, even on Ctrl-C.
        with state_lock:
            flush_failed()

    print("\n" + "=" * 60)
    print("Judging pass complete.")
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

    merge_outputs(per_sample_dir, input_samples,
                  train_refined_path, judge_log_path)


if __name__ == "__main__":
    main()