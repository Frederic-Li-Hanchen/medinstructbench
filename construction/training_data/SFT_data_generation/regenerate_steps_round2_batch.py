"""
Step-timeline REGENERATION for HealthVidQA (round-2, Gemini BATCH edition).

Same regeneration logic as the synchronous round-2 script, but routed
through the Gemini Batch API for 50% cost. Pipeline position: runs AFTER
judge_round1 routed samples into the `regenerate/` bucket.

IMPORTANT — PROMPT PARITY:
    GEN_SYSTEM_PROMPT and build_gen_prompt() are BYTE-FOR-BYTE IDENTICAL
    to the round-1 generator. The regeneration feedback is appended as a
    SEPARATE trailing block via build_regen_suffix(), so the round-1
    rubric text the model sees is exactly the same string. This is a hard
    requirement: the rubric defines the ground-truth standard and must not
    drift between rounds.

REGENERATION PHILOSOPHY (round 2):
    The judge (a smaller model) decides WHICH samples need another pass,
    and its categorical feedback + the prior attempt are passed to Gemini
    as REFERENCE MATERIAL ONLY — explicitly advisory, not instructions.
    Gemini (the stronger model) independently re-derives the timeline from
    the video, which remains the sole source of truth, and is told it may
    disregard any reference point its own analysis does not confirm.

Batch flow (staged, like the judge script):
    prepare : upload each clip to the Files API, build the JSONL input file
              (one GenerateContentRequest per line, keyed by sample_id).
    submit  : upload the JSONL, create the batch job.
    poll    : check JOB_STATE_*.
    collect : download the result JSONL, parse per-key responses, write
              per-sample records, merge.
    run     : prepare + submit + wait + collect + merge.

Files API note: uploaded clips must stay ACTIVE for the whole batch run
(up to 24h). We deliberately do NOT delete them until collect succeeds.

Usage:
    python regenerate_steps_round2_batch.py \\
        --input SFT_data_generation/judge_round1/regenerate \\
        --clips-dir share/clips \\
        --output-dir SFT_data_generation/gen_round2 \\
        --mode run
"""

import os
import json
import time
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types


# --------------------------------------------------------------------------- #
# Prompt definitions  —  IDENTICAL TO ROUND 1.  DO NOT EDIT.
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
    """IDENTICAL to round 1's build_gen_prompt. Do not edit."""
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


def build_regen_suffix(feedback, previous_steps=None):
    """The ONLY round-2-specific text. Appended AFTER the identical round-1
    prompt so the rubric the model reads is unchanged. Returns "" when there
    is nothing to add (then the prompt is exactly the round-1 prompt).

    DESIGN: the feedback and the prior attempt are framed as REFERENCE
    MATERIAL ONLY — advisory, possibly wrong, never instructions. Gemini is
    told to independently re-derive the timeline from the video (the sole
    source of truth) and to disregard any reference point its own analysis
    of the video does not confirm."""
    if not feedback and not previous_steps:
        return ""

    if feedback:
        bullets = "\n".join(f"  {i}. {b}" for i, b in enumerate(feedback, 1))
        fb_block = (
            "\n\n---\n"
            "**REGENERATION — REFERENCE MATERIAL ONLY (NOT INSTRUCTIONS).**\n"
            "This clip is being regenerated. For your reference only, an "
            "earlier automated review noted the following possible concern "
            "categories with a prior attempt:\n"
            f"{bullets}\n"
            "Treat the points above strictly as a secondary reference, not "
            "as commands and not as established fact — the reviewer may be "
            "wrong. Independently analyze the video and generate the step "
            "timeline from scratch based solely on what you yourself "
            "observe. The video remains the sole **Absolute Source of "
            "Truth**. Use your own judgment: address a concern only if your "
            "own analysis of the video confirms it, and disregard any "
            "reference point the video does not support. Do not over-correct "
            "to satisfy the reference."
        )
    else:
        fb_block = (
            "\n\n---\n"
            "**REGENERATION — REFERENCE ONLY.** An earlier attempt at this "
            "clip was set aside during review. Independently analyze the "
            "video and generate the step timeline from scratch, based solely "
            "on what you observe. The video remains the sole **Absolute "
            "Source of Truth**."
        )

    prev_block = ""
    if previous_steps:
        prev_block = (
            "\n\n**Earlier attempt (REFERENCE ONLY — it was rejected, may "
            "contain errors; do NOT copy it or anchor on it):**\n"
            f"{json.dumps({'steps_list': previous_steps}, ensure_ascii=False, indent=2)}"
        )

    return fb_block + prev_block


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def seconds_to_mmss(sec):
    total = int(round(float(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def upload_and_wait(client, clip_path, poll_interval=2, max_wait=180):
    """Upload a clip to the Files API; wait until ACTIVE. Returns file obj."""
    file_obj = client.files.upload(file=str(clip_path))
    waited = 0
    while file_obj.state.name == "PROCESSING":
        if waited >= max_wait:
            raise RuntimeError(
                f"File {file_obj.name} stuck in PROCESSING after {max_wait}s")
        time.sleep(poll_interval)
        waited += poll_interval
        file_obj = client.files.get(name=file_obj.name)
    if file_obj.state.name != "ACTIVE":
        raise RuntimeError(
            f"File {file_obj.name} ended in state {file_obj.state.name}")
    return file_obj


SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


def load_input_samples(input_path):
    p = Path(input_path)
    if p.is_dir():
        files = sorted(p.glob("sample_*.json"),
                       key=lambda f: str(f.stem.split("_", 1)[1]))
        return [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# PREPARE: upload clips + build the batch JSONL.
# --------------------------------------------------------------------------- #

def build_request_for_sample(sample, clips_dir, client, model, show_previous,
                             uploaded_map_lock, uploaded_map,
                             max_output_tokens=4096):
    """Upload the clip and build one keyed batch request line.

    Returns (status, payload):
      ("REQUEST", line_dict)  -> ready for the JSONL
      ("SKIPPED_CACHE", None) -> already regenerated
      ("FAILED", record)      -> clip missing / upload failed / no data
    """
    sample_id = sample["sample_id"]
    video_id = sample.get("video_id")
    question = sample.get("question")
    answer_start = sample.get("answer_start_second")
    answer_end = sample.get("answer_end_second")
    video_length = sample.get("video_length")
    if video_length is None and answer_start is not None \
            and answer_end is not None:
        video_length = answer_end - answer_start
    clip_end_mmss = sample.get("clip_duration_mmss") or \
        seconds_to_mmss(video_length)

    round1_steps = sample.get("steps_list", [])
    verdict = sample.get("judge_verdict", {}) or {}
    feedback = verdict.get("regeneration_feedback") or []

    clip_path = clips_dir / f"{sample_id}.mp4"
    if not clip_path.exists():
        return "FAILED", {
            "sample_id": sample_id, "video_id": video_id,
            "error_type": "clip_missing",
            "message": f"Clip not found at {clip_path}",
        }

    # Upload clip to Files API (record uri+name so we can clean up later).
    try:
        file_obj = upload_and_wait(client, clip_path)
    except Exception as exc:
        return "FAILED", {
            "sample_id": sample_id, "video_id": video_id,
            "error_type": "upload_failed", "message": str(exc)[:500],
        }
    with uploaded_map_lock:
        uploaded_map[str(sample_id)] = file_obj.name

    # --- PROMPT: round-1 prompt (identical) + round-2 reference suffix --- #
    base_prompt = build_gen_prompt(question, clip_end_mmss)
    suffix = build_regen_suffix(
        feedback, round1_steps if show_previous else None)
    user_prompt = base_prompt + suffix

    # GenerateContentRequest body. Mirrors the synchronous call's config:
    # system_instruction, JSON mime, HIGH media resolution, BLOCK_NONE safety.
    request = {
        "contents": [{
            "role": "user",
            "parts": [
                {"file_data": {"mime_type": "video/mp4",
                               "file_uri": file_obj.uri}},
                {"text": user_prompt},
            ],
        }],
        "system_instruction": {"parts": [{"text": GEN_SYSTEM_PROMPT}]},
        "generation_config": {
            "response_mime_type": "application/json",
            "media_resolution": "MEDIA_RESOLUTION_HIGH",
            # Prevents JSON truncation on long clips (the parse_error failures):
            # without this, the model default can cut off mid-object.
            "max_output_tokens": max_output_tokens,
        },
        "safety_settings": SAFETY_SETTINGS,
    }

    line = {"key": f"sample_{sample_id}", "request": request}
    return "REQUEST", line


def _chunked(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def build_chunk_jsonl(batch, clips_dir, client, args, jsonl_path,
                      failed_by_id):
    """Upload this chunk's clips (threaded) and write its JSONL.
    Returns (n_requests, sample_ids, uploaded_map)."""
    uploaded_map = {}
    uploaded_lock = threading.Lock()
    write_lock = threading.Lock()
    sample_ids = []
    n_req = 0

    with jsonl_path.open("w", encoding="utf-8") as fh:
        def task(s):
            return build_request_for_sample(
                s, clips_dir, client, args.model, args.show_previous,
                uploaded_lock, uploaded_map, args.max_output_tokens)

        with ThreadPoolExecutor(max_workers=max(1, args.prep_workers)) as ex:
            fut_to_s = {ex.submit(task, s): s for s in batch}
            for fut in as_completed(fut_to_s):
                s = fut_to_s[fut]
                sid = s["sample_id"]
                try:
                    status, payload = fut.result()
                except Exception as exc:
                    status, payload = "FAILED", {
                        "sample_id": sid, "video_id": s.get("video_id"),
                        "error_type": "prepare_exception",
                        "message": str(exc)[:500]}
                if status == "REQUEST":
                    with write_lock:
                        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        n_req += 1
                        sample_ids.append(str(sid))
                    failed_by_id.pop(sid, None)
                elif status == "FAILED":
                    failed_by_id[sid] = payload

    return n_req, sample_ids, uploaded_map


def prepare_and_submit_chunked(samples, clips_dir, client, args,
                               per_sample_dir, batch_dir, failed_by_id,
                               state, state_path, flush_failed):
    """Build + submit in CHUNKS. Each chunk is uploaded, written to its own
    JSONL, and submitted as its own batch job immediately — so a crash only
    loses the in-flight chunk, and earlier chunks are already running.

    Resumable: samples already collected (in step_outputs/) or already
    submitted in an existing chunk are skipped, so re-running --mode submit
    after an interruption resumes from where it stopped.
    """
    chunks = state.setdefault("chunks", [])
    already_submitted = set()
    for c in chunks:
        already_submitted.update(c.get("sample_ids", []))

    todo = []
    n_skipped = 0
    for s in samples:
        sid = str(s["sample_id"])
        out_path = per_sample_dir / f"sample_{sid}.json"
        if out_path.exists() or sid in already_submitted:
            n_skipped += 1
            failed_by_id.pop(s["sample_id"], None)
        else:
            todo.append(s)

    log(f"prepare(chunked): {len(todo)} to build, {n_skipped} skipped "
        f"(cached/already-submitted), chunk_size={args.chunk_size}")

    start_index = len(chunks)
    for offset, batch in enumerate(_chunked(todo, args.chunk_size)):
        idx = start_index + offset
        jsonl_path = batch_dir / f"batch_input_{idx:03d}.jsonl"
        log(f"chunk {idx}: uploading {len(batch)} clips + building JSONL...")
        n_req, sample_ids, uploaded_map = build_chunk_jsonl(
            batch, clips_dir, client, args, jsonl_path, failed_by_id)
        flush_failed()
        if n_req == 0:
            log(f"chunk {idx}: no valid requests (all failed); skipping.")
            continue
        job_name = submit(client, jsonl_path, args.model)
        chunks.append({
            "chunk_index": idx,
            "jsonl_path": str(jsonl_path),
            "job_name": job_name,
            "n_requests": n_req,
            "sample_ids": sample_ids,
            "uploaded_map": uploaded_map,
            "collected": False,
        })
        save_state(state_path, state)
        log(f"chunk {idx}: submitted ({n_req} requests) -> {job_name}; "
            f"state saved.")

        # Free this chunk's Files API uploads NOW. The batch job has been
        # created and no longer needs the source files to remain ACTIVE;
        # holding them only burns the 20GB/project storage quota and causes
        # 429 file_storage_bytes errors a few chunks later.
        if not args.keep_uploaded_files:
            cleanup_files(client, uploaded_map)

    return chunks


# --------------------------------------------------------------------------- #
# SUBMIT / POLL / COLLECT
# --------------------------------------------------------------------------- #

COMPLETED_STATES = {
    "JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
}


def submit(client, jsonl_path, model):
    log(f"uploading JSONL ({jsonl_path.stat().st_size/1e6:.1f} MB)...")
    uploaded = client.files.upload(
        file=str(jsonl_path),
        config=types.UploadFileConfig(
            display_name="hvqa-regen-round2", mime_type="jsonl"),
    )
    log(f"creating batch job (model={model}, src={uploaded.name})...")
    job = client.batches.create(
        model=model,
        src=uploaded.name,
        config={"display_name": "hvqa-regen-round2"},
    )
    log(f"created batch job: {job.name}  state={job.state.name}")
    return job.name


def poll(client, job_name, verbose=True):
    job = client.batches.get(name=job_name)
    if verbose:
        log(f"batch {job_name}: {job.state.name}")
        if job.state.name == "JOB_STATE_FAILED" and getattr(job, "error", None):
            log(f"   error: {job.error}")
    return job


def poll_chunks(client, chunks):
    """Print status of every chunk's job; return True if all are terminal."""
    all_done = True
    summary = {}
    for c in chunks:
        jn = c.get("job_name")
        if not jn:
            continue
        try:
            job = client.batches.get(name=jn)
            st = job.state.name
        except Exception as exc:
            st = f"POLL_ERROR({str(exc)[:40]})"
        c_collected = " [collected]" if c.get("collected") else ""
        log(f"chunk {c['chunk_index']} ({jn}): {st}{c_collected}")
        summary[st] = summary.get(st, 0) + 1
        if st not in COMPLETED_STATES:
            all_done = False
    log("poll summary: " +
        ", ".join(f"{k}={v}" for k, v in sorted(summary.items())))
    return all_done


def collect_chunks(client, chunks, samples_by_id, per_sample_dir,
                   failed_by_id, show_previous, state, state_path,
                   keep_uploaded):
    """Collect every chunk whose job has SUCCEEDED. Idempotent: chunks
    already collected are skipped. Cleans up a chunk's uploaded clips right
    after it is collected (its job is done, so the files are safe to drop)."""
    total_written = 0
    for c in chunks:
        if c.get("collected"):
            continue
        job_name = c.get("job_name")
        if not job_name:
            continue
        job = client.batches.get(name=job_name)
        if job.state.name != "JOB_STATE_SUCCEEDED":
            log(f"chunk {c['chunk_index']} ({job_name}): {job.state.name}; "
                f"not collecting yet")
            continue
        dest = getattr(job, "dest", None)
        if not dest or not getattr(dest, "file_name", None):
            log(f"chunk {c['chunk_index']}: no result file on job.dest")
            continue

        log(f"chunk {c['chunk_index']}: downloading {dest.file_name}")
        content = client.files.download(file=dest.file_name).decode("utf-8")
        n = 0
        for raw in content.splitlines():
            if not raw.strip():
                continue
            try:
                n += _process_result_line(
                    raw, samples_by_id, per_sample_dir, failed_by_id,
                    show_previous)
            except Exception as exc:
                # Never let one malformed line abort the whole collect.
                try:
                    k = json.loads(raw).get("key", "")
                    sid = k[len("sample_"):] if k.startswith("sample_") else k
                except Exception:
                    sid = "unknown"
                failed_by_id[sid] = {
                    "sample_id": sid, "error_type": "collect_exception",
                    "message": str(exc)[:300]}
                log(f"   sample {sid}: collect error: {str(exc)[:120]}")
        total_written += n
        c["collected"] = True
        save_state(state_path, state)
        log(f"chunk {c['chunk_index']}: collected {n} records.")

        if not keep_uploaded:
            cleanup_files(client, c.get("uploaded_map", {}))

    log(f"collect: wrote {total_written} records across all chunks.")
    return total_written


def collect(client, job, samples_by_id, per_sample_dir, failed_by_id,
            show_previous):
    """Legacy single-job collect (kept for compatibility; unused by chunked
    flow)."""
    if job.state.name != "JOB_STATE_SUCCEEDED":
        log(f"batch not succeeded (state={job.state.name}); nothing to collect")
        return 0
    dest = getattr(job, "dest", None)
    if not dest or not getattr(dest, "file_name", None):
        log("no result file on job.dest; cannot collect")
        return 0
    log(f"downloading results: {dest.file_name}")
    content = client.files.download(file=dest.file_name).decode("utf-8")
    n_written = 0
    for raw in content.splitlines():
        if not raw.strip():
            continue
        n_written += _process_result_line(
            raw, samples_by_id, per_sample_dir, failed_by_id, show_previous)
    log(f"collect: wrote {n_written} per-sample records")
    return n_written


def _try_parse_json(text):
    """Parse model JSON, tolerant of common Gemini quirks:
      - leading/trailing prose or markdown fences around the JSON
      - missing trailing '}' / ']' (finishReason STOP dropped the closer)
      - an unterminated final string (finishReason MAX_TOKENS cut mid-string)
    Returns (obj, repaired). Raises the ORIGINAL JSONDecodeError if it truly
    cannot be parsed (so the failed log shows the real reason, not 'char 0')."""
    try:
        return json.loads(text), False
    except json.JSONDecodeError as first_err:
        original = first_err

    # 0) "Extra data" case: the model emitted a complete JSON value and then
    #    appended junk (commonly surplus closing brackets like '} ] }').
    #    raw_decode parses the FIRST valid value and ignores trailing garbage,
    #    recovering these exactly without guessing.
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise original
    s = min(starts)
    try:
        obj, _end = json.JSONDecoder().raw_decode(text, s)
        return obj, True
    except json.JSONDecodeError:
        pass

    # 0b) Surplus/garbled trailing closers that raw_decode can't skip
    #     (e.g. '...] ] }' or '...] } }'). Walk the tail backwards, removing
    #     one trailing non-space char at a time, and retry raw_decode. This
    #     strips stray brackets while keeping the first complete value.
    tail = text[s:]
    for cut in range(len(tail) - 1, max(0, len(tail) - 40), -1):
        if tail[cut] not in "}] \n\t,":
            break
        try:
            obj, _end = json.JSONDecoder().raw_decode(tail[:cut + 1].rstrip())
            return obj, True
        except json.JSONDecodeError:
            continue

    # 0c) Rebuild the JSON dropping UNMATCHED closing brackets. Handles a
    #     stray ']' or '}' that doesn't match the currently-open structure
    #     (e.g. '{"steps_list":[ {...} ] ] }' has one surplus ']'). Brackets
    #     inside strings are preserved. After the scan, append any closers
    #     still owed. This fixes both surplus and missing closers together.
    stack = []
    in_str = False
    esc = False
    rebuilt = []
    for ch in text[s:]:
        if in_str:
            rebuilt.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            rebuilt.append(ch)
        elif ch in "{[":
            stack.append(ch)
            rebuilt.append(ch)
        elif ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
                rebuilt.append(ch)
            # else: unmatched '}', drop it
        elif ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()
                rebuilt.append(ch)
            # else: unmatched ']', drop it
        else:
            rebuilt.append(ch)
    rebuilt_str = "".join(rebuilt).rstrip().rstrip(",")
    if stack:
        rebuilt_str += "".join("}" if c == "{" else "]"
                               for c in reversed(stack))
    try:
        return json.loads(rebuilt_str), True
    except json.JSONDecodeError:
        pass

    # 1) Trim to the outermost JSON and continue with structural repair.
    candidate = text[s:].strip()

    # Strip a trailing markdown fence or other trailing noise if present.
    if "```" in candidate:
        candidate = candidate[:candidate.rfind("```")].strip()

    try:
        return json.loads(candidate), True
    except json.JSONDecodeError:
        pass

    def scan(s):
        stack, in_str, esc = [], False, False
        for ch in s:
            if in_str:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': in_str = False
                continue
            if ch == '"': in_str = True
            elif ch in "{[": stack.append(ch)
            elif ch == "}":
                if stack and stack[-1] == "{": stack.pop()
            elif ch == "]":
                if stack and stack[-1] == "[": stack.pop()
        return stack, in_str

    stack, in_str = scan(candidate)
    repaired = candidate.rstrip()

    # If we ended inside a string (MAX_TOKENS mid-string), drop the partial
    # trailing field by cutting back to the last complete object boundary.
    if in_str:
        last_obj = repaired.rfind("}")
        if last_obj == -1:
            raise original
        repaired = repaired[:last_obj + 1]
        stack, in_str = scan(repaired)

    repaired = repaired.rstrip().rstrip(",")
    if stack:
        repaired += "".join("}" if c == "{" else "]" for c in reversed(stack))

    try:
        return json.loads(repaired), True
    except json.JSONDecodeError:
        raise original


def _process_result_line(raw, samples_by_id, per_sample_dir, failed_by_id,
                         show_previous):
    obj = json.loads(raw)
    key = obj.get("key", "")
    sid_str = key[len("sample_"):] if key.startswith("sample_") else key
    sample = samples_by_id.get(sid_str) or {"sample_id": sid_str}

    if obj.get("error"):
        failed_by_id[sid_str] = {
            "sample_id": sid_str, "video_id": sample.get("video_id"),
            "error_type": "batch_line_error",
            "message": json.dumps(obj["error"])[:500]}
        return 0

    resp = obj.get("response")
    if not resp:
        failed_by_id[sid_str] = {
            "sample_id": sid_str, "video_id": sample.get("video_id"),
            "error_type": "no_response", "message": "empty response object"}
        return 0

    # Extract text from candidates[0].content.parts[*].text
    try:
        parts = resp["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError, TypeError) as exc:
        finish = None
        try:
            finish = resp["candidates"][0].get("finishReason")
        except Exception:
            pass
        failed_by_id[sid_str] = {
            "sample_id": sid_str, "video_id": sample.get("video_id"),
            "error_type": "no_text",
            "message": f"{exc}; finishReason={finish}"}
        return 0

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    try:
        gen, repaired = _try_parse_json(cleaned)
        if repaired:
            log(f"   sample {sid_str}: recovered JSON by repairing missing "
                f"closing bracket(s)")
    except Exception as exc:
        finish = None
        try:
            finish = resp["candidates"][0].get("finishReason")
        except Exception:
            pass
        failed_by_id[sid_str] = {
            "sample_id": sid_str, "video_id": sample.get("video_id"),
            "error_type": "parse_error",
            "message": f"{str(exc)[:300]}; finishReason={finish}; "
                       f"text_len={len(cleaned)}"}
        return 0

    steps_list = None
    if isinstance(gen, dict):
        steps_list = gen.get("steps_list", [])
    elif isinstance(gen, list):
        # Model returned the array directly instead of {"steps_list": [...]}.
        # Accept it if it looks like a list of step objects.
        if gen and isinstance(gen[0], dict) and "step_caption" in gen[0]:
            steps_list = gen
    if not isinstance(steps_list, list) or not steps_list:
        failed_by_id[sid_str] = {
            "sample_id": sid_str, "video_id": sample.get("video_id"),
            "error_type": "empty_steps",
            "message": f"steps_list missing/empty; type={type(gen).__name__}"}
        return 0

    answer_start = sample.get("answer_start_second")
    answer_end = sample.get("answer_end_second")
    video_length = sample.get("video_length")
    if video_length is None and answer_start is not None \
            and answer_end is not None:
        video_length = answer_end - answer_start

    # Output record — SAME SCHEMA AS ROUND 1 (no provenance fields), so the
    # judge consumes it unchanged and the final dataset stays uniform.
    record = {
        "sample_id": sample.get("sample_id", sid_str),
        "video_id": sample.get("video_id"),
        "video_url": sample.get("video_url"),
        "question": sample.get("question"),
        "question_original": sample.get("question_original"),
        "question_was_rewritten": sample.get("question_was_rewritten", False),
        "answer_start_second": answer_start,
        "answer_end_second": answer_end,
        "video_length": video_length,
        "clip_duration_mmss": sample.get("clip_duration_mmss")
            or (seconds_to_mmss(video_length) if video_length else None),
        "steps_list": steps_list,
    }
    out_path = per_sample_dir / f"sample_{record['sample_id']}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    failed_by_id.pop(sid_str, None)
    return 1


def cleanup_files(client, uploaded_map):
    """Best-effort delete of the per-clip Files API uploads after collect."""
    n = 0
    for sid, fname in list(uploaded_map.items()):
        try:
            client.files.delete(name=fname)
            n += 1
        except Exception:
            pass
    log(f"cleanup: deleted {n} uploaded clip files")


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #

def merge_outputs(per_sample_dir, train_with_steps_path, generation_log_path):
    log("merging per-sample files...")
    files = sorted(per_sample_dir.glob("sample_*.json"),
                   key=lambda p: str(p.stem.split("_", 1)[1]))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    train_with_steps_path.parent.mkdir(parents=True, exist_ok=True)
    train_with_steps_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    generation_log_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    n = len(records)
    avg = sum(len(r.get("steps_list", [])) for r in records) / max(1, n)
    log(f"merged {n} records (mean {avg:.2f} steps) -> {train_with_steps_path}")


# --------------------------------------------------------------------------- #
# State persistence
# --------------------------------------------------------------------------- #

def load_state(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_state(p, state):
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(p)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="regenerate bucket DIR (per-sample judge JSONs) or "
                         "a flat JSON list of those records.")
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--show-previous", action="store_true", default=True,
                    help="Show Gemini its rejected round-1 attempt as "
                         "REFERENCE (default on).")
    ap.add_argument("--no-show-previous", dest="show_previous",
                    action="store_false")
    ap.add_argument("--prep-workers", type=int, default=8,
                    help="Threads for uploading clips during prepare.")
    ap.add_argument("--chunk-size", type=int, default=500,
                    help="Samples per batch chunk. Each chunk is uploaded + "
                         "submitted as its own Gemini batch job as soon as "
                         "it is built, so a crash only loses the in-flight "
                         "chunk. Default 500.")
    ap.add_argument("--max-output-tokens", type=int, default=8192,
                    help="Output token cap per request. Prevents JSON "
                         "truncation (parse_error) on long clips with many "
                         "steps. Raise for very long clips.")
    ap.add_argument("--poll-interval", type=int, default=60)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--keep-uploaded-files", action="store_true",
                    help="Do not delete Files API clip uploads after collect.")
    ap.add_argument("--mode",
                    choices=["run", "submit", "poll", "collect", "merge-only"],
                    default="run")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    per_sample_dir = output_dir / "step_outputs"
    batch_dir = output_dir / "batch_files"
    train_with_steps_path = output_dir / "train_with_steps.json"
    generation_log_path = output_dir / "generation_log.json"
    failed_path = output_dir / "failed_samples.json"
    state_path = output_dir / "batch_state.json"
    for d in (output_dir, per_sample_dir, batch_dir):
        d.mkdir(parents=True, exist_ok=True)

    if failed_path.exists():
        failed_by_id = {r["sample_id"]: r
                        for r in json.loads(failed_path.read_text("utf-8"))}
    else:
        failed_by_id = {}

    def flush_failed():
        tmp = failed_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(list(failed_by_id.values()), indent=2,
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(failed_path)

    if args.mode == "merge-only":
        merge_outputs(per_sample_dir, train_with_steps_path,
                      generation_log_path)
        return

    samples = load_input_samples(args.input)
    if args.limit is not None:
        samples = samples[:args.limit]
    samples_by_id = {str(s["sample_id"]): s for s in samples}
    log(f"loaded {len(samples)} regenerate samples; model={args.model}; "
        f"show_previous={args.show_previous}")

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY env var not set.")
    client = genai.Client(api_key=api_key)

    state = load_state(state_path)
    if state is None:
        state = {"model": args.model, "show_previous": args.show_previous,
                 "chunk_size": args.chunk_size, "chunks": []}
    clips_dir = Path(args.clips_dir)

    # ----- SUBMIT (and submit phase of run) ----- #
    if args.mode in ("run", "submit"):
        prepare_and_submit_chunked(
            samples, clips_dir, client, args, per_sample_dir, batch_dir,
            failed_by_id, state, state_path, flush_failed)
        flush_failed()
        if not state.get("chunks"):
            log("nothing submitted (all cached or failed). Merging.")
            merge_outputs(per_sample_dir, train_with_steps_path,
                          generation_log_path)
            return
        if args.mode == "submit":
            log(f"submitted {len(state['chunks'])} chunk job(s). "
                f"Re-run --mode poll / collect later.")
            return

    chunks = state.get("chunks", [])
    if not chunks:
        raise SystemExit("No chunk jobs in state. Run --mode submit first.")

    if args.mode == "poll":
        poll_chunks(client, chunks)
        return

    if args.mode == "run":
        log(f"waiting for {len(chunks)} chunk job(s) "
            f"(poll every {args.poll_interval}s)...")
        while True:
            if poll_chunks(client, chunks):
                break
            time.sleep(args.poll_interval)

    # ----- COLLECT (mode collect or tail of run) ----- #
    n = collect_chunks(
        client, chunks, samples_by_id, per_sample_dir, failed_by_id,
        state.get("show_previous", True), state, state_path,
        args.keep_uploaded_files)
    flush_failed()

    log("=" * 56)
    log(f"Round-2 batch regeneration: collected={n} "
        f"failed={len(failed_by_id)}  chunks={len(chunks)}")
    if failed_by_id:
        by_type = {}
        for r in failed_by_id.values():
            by_type[r.get("error_type", "unknown")] = \
                by_type.get(r.get("error_type", "unknown"), 0) + 1
        for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
            log(f"   {t}: {c}")
    log("=" * 56)

    merge_outputs(per_sample_dir, train_with_steps_path, generation_log_path)


if __name__ == "__main__":
    main()