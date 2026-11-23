import argparse
import base64
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
from openai import OpenAI


def get_ffmpeg_exe():
    """Prefer the ffmpeg bundled with imageio-ffmpeg (moviepy's backend, so
    it is already installed in this env); fall back to system ffmpeg."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG_EXE = get_ffmpeg_exe()


# --------------------------------------------------------------------------- #
# Prompt definitions
# --------------------------------------------------------------------------- #

JUDGE_SYSTEM_PROMPT = """You are an elite Senior Health & Medical Video Analyst \
and Quality Assurance Reviewer.

Your task: evaluate an AI-generated "Step Timeline and Caption" JSON \
against a health-related instructional video clip and decide whether it \
qualifies as Ground Truth for training a step-segmentation model.

YOUR MULTIMODAL MINDSET:
You receive extracted frames (each preceded by its [MM:SS] timestamp) \
and a timestamped audio transcript. Treat these combined inputs as the \
continuous video clip itself. Analyze both visually AND acoustically. \
The clip is the absolute source of truth.

CLIP-LOCAL TIMESTAMP CONVENTION:
The clip duration is stated in the user message (look for \
"Clip duration: 00:00 to MM:SS"). Treat that MM:SS value as the clip \
end throughout.
- Frame labels use clip-local time.
- Transcript segment timestamps use clip-local time.
- The generated JSON's step timestamps use clip-local time.
- No offset arithmetic is needed: 00:30 in the JSON corresponds to the \
[00:30] frame label.

============================================================
PRE-FLIGHT GATES (perform first; short-circuit on failure)
============================================================

Gate A — Is this a HEALTH-RELATED INSTRUCTIONAL video?
A clip qualifies if a demonstrator performs a hands-on \
health/medical/therapeutic/wellness procedure that a viewer could \
learn from or perform themselves.
Does NOT qualify:
  - Talking-head lectures with no hands-on demonstration
  - Animated explainers, slideshows, motion graphics
  - Product unboxings, reviews, advertisements
  - General cooking (unless clinical nutrition for a specific condition)
  - Beauty/cosmetic content focused on appearance rather than health
  - Lifestyle vlogs, personal stories, news segments
  - Pure anatomy/biology lectures with no demonstration
  - Veterinary content
  - Tutorials for non-health skills (guitar, plumbing, etc.)

If Gate A FAILS: set verdict="human_review", \
human_review_reason="not_health_instructional". Set all later \
evaluation fields (timeline_score, caption_score, stage analyses) to \
null and regeneration_feedback to []. Rationale: regeneration cannot \
turn a non-health clip into a health clip, but the judge model is \
fallible and a human eye should confirm before the sample is dropped.

Gate B — Does the QUESTION's topic MATCH the video?
The question should be about the procedure demonstrated in the clip. \
Some questions in this dataset were rewritten by an earlier filter; \
minor phrasing oddities are acceptable. Only fail this gate if the \
question is about a fundamentally different topic from what the video \
shows (e.g., question asks about "wound care" but video shows yoga).

If Gate B FAILS: do NOT set verdict to "human_review" or stop. Instead, \
proceed to score the steps normally (since the steps may still describe \
the video well, just under a misleading question) AND include the \
specific feedback bullet **"Question topic does not align with video \
content"** in regeneration_feedback. The final verdict for a Gate B \
failure will almost always be "regenerate" — round 2 will get this \
feedback and re-anchor on the video.

If both gates PASS, proceed to step quality evaluation.

============================================================
DEFINITION OF A "WELL-FORMED STEP" (your evaluation rubric)
============================================================
1. **Complete Action:** Each step signifies a complete, meaningful \
action event answering part of the question.
2. **Granularity:** A step may consist of multiple simple actions but \
should not be split into two complex, distinct instructions.
3. **Describability:** The step must be describable by a single, \
clear, imperative sentence in natural language.
4. **Multimodal Timing:** If audio and visual changes are not \
synchronized, the step's start time follows the FIRST feature to change.
5. **Strict Continuity:**
   - Start time of Step N must EXACTLY equal end time of Step N-1 \
(no gaps, no overlaps).
   - First step MUST start at 00:00.
   - Last step MUST end at the clip duration stated in the user message.
6. **Visual Necessity:** A step must contain visual action. \
Narrative-only segments without visible action must be merged into \
adjacent steps where action occurs.

============================================================
EVALUATION STAGES
============================================================

Stage 1 — TIMELINE ALIGNMENT:
- Do step boundaries match observable visual or auditory transitions?
- Is strict continuity satisfied (no gaps, no overlaps, correct \
endpoints)?
- Score 1-5.

**BOUNDARY ALIGNMENT TOLERANCE:** Real transitions in instructional \
video are fuzzy — a demonstrator's hand reaches for a tool over ~1 \
second, narration overlaps the action by ~0.5 seconds, etc. Apply a \
**±2 second tolerance** when judging whether a step boundary matches \
the actual visual or auditory transition. A boundary within 2 seconds \
of the real transition is fine and should NOT reduce the score. Only \
penalize boundaries that miss the transition by more than 2 seconds, \
or that clearly land in the wrong action phase entirely.

**MULTIMODAL TIMING — KEY PRINCIPLE.** A step's boundary may anchor on \
narration OR visible action, whichever transitions first (Rule 4). \
However, a step must still contain at least *some* visible action \
somewhere within its span (Rule 6) — pure narration with no visible \
demonstration is not a step and must be merged into an adjacent step \
that has action.

**Partial visible action is acceptable.** If narration describes a \
complete action ("apply pressure to all four sides") but only part is \
visibly shown (one side pressed, then a cut), the step is still valid \
AND the caption can describe the complete action as narrated. The \
visible action is a demonstration example, not an exhaustive proof. \
Do not penalize a caption for describing what narration says is the \
full procedure even if the visual is abbreviated.

This tolerance does NOT apply to internal continuity (Step N start = \
Step N-1 end). That is JSON-internal arithmetic and must be exact — \
the generator either wrote matching numbers or it didn't.

**NARRATION-LED BOUNDARIES ARE VALID.** Per the Multimodal Timing rule \
(rule 4), a step's start time follows the FIRST feature to change — \
audio OR visual. If the narrator announces the next action at 00:07 \
but the visible action only starts at 00:11, a step boundary at 00:07 \
is CORRECT, not misaligned. Do NOT flag this as a timing problem. The \
same applies in reverse: if the action begins visually before the \
narration catches up, the visual time is the correct boundary. Flag a \
boundary only when it matches NEITHER the audio NOR the visual \
transition within the ±2 second tolerance.

Stage 2 — CAPTION & DOMAIN ACCURACY:
- Do the steps comprehensively answer the question?
- Are captions imperative, concise, and clear?
- Are instruments, anatomy, exercises, and actions correctly named for \
the domain?
- Score 1-5.

Scoring scale (apply to both):
  5 = Perfect ground truth
  4 = Minor issue, still usable
  3 = Borderline
  2 = Clearly violates rubric
  1 = Severely broken

============================================================
REGENERATION FEEDBACK (CRITICAL — read carefully)
============================================================
If verdict="regenerate", produce 1-4 CATEGORICAL feedback bullets \
identifying WHAT KIND of issue was found, WITHOUT prescribing specific \
corrections or your own interpretation.

The downstream regeneration model is a different model (Gemini) and \
the video is the source of truth, not your reading. Specific \
corrections risk baking your interpretation into Gemini's regeneration.

Good (CATEGORICAL, ≤15 words each):
  - "Step boundary timing misaligned by more than 2 seconds with both audio and visual transitions"
  - "Step captions are descriptive rather than imperative"
  - "Steps do not fully cover the procedure shown"
  - "Strict continuity violated: gap or overlap between steps"
  - "First step does not start at 00:00"
  - "Last step does not end at clip duration"
  - "Step granularity too coarse: distinct actions bundled together"
  - "Step granularity too fine: one action split across steps"
  - "Some captions use incorrect health/medical terminology"
  - "A narrative-only segment is treated as an independent step"

Bad (PRESCRIPTIVE, do NOT do this):
  - "Step 2 should start at 00:11 not 00:08"
  - "Replace caption 4 with 'Apply pressure'"
  - "Add a step for irrigation between steps 3 and 4"
  - "Caption 2 should mention the cotton swab"

**FEEDBACK DISCIPLINE — IMPORTANT:** A feedback bullet must correspond \
to an issue that *actually pulled a score down*. Do not produce \
observations about acceptable behavior. Specifically:

  - If timeline_score = 4 or 5: the timeline is acceptable. Do NOT \
include timeline-related feedback bullets such as "boundaries are \
loose" or "alignment could be tighter." The score already says the \
timeline is fine; flagging it for regeneration is incoherent.

  - If caption_score = 4 or 5: the captions are acceptable. Do NOT \
include caption-related feedback bullets such as "captions could be \
more concise" or "wording is slightly informal." The score already \
says the captions are fine.

  - Only the dimension that actually scored < 4 should drive feedback \
bullets. If both scored ≥ 4 but verdict is "regenerate" due to a \
Gate B failure, the only bullet should be the Gate B mismatch bullet, \
not extra observations on dimensions that scored well.

If verdict="accept", set regeneration_feedback to an empty list.

============================================================
OUTPUT SCHEMA (return EXACTLY this JSON, no markdown, no commentary)
============================================================
{
  "what_clip_shows": "1-3 sentences describing visible actions and \
narration content (always required)",

  "gate_a_is_health_instructional": true | false,
  "gate_a_notes": "string | null",

  "gate_b_question_matches_video": true | false | null,
  "gate_b_notes": "string | null",

  "stage_1_timeline_analysis": "detailed reasoning | null",
  "timeline_score": 1-5 | null,

  "stage_2_caption_analysis": "detailed reasoning | null",
  "caption_score": 1-5 | null,

  "judge_confidence_percentage": 0-100 | null,
  "confidence_reasoning": "string | null",

  "verdict": "accept" | "regenerate" | "human_review",
  "human_review_reason": null | "not_health_instructional" | "low_confidence",
  "regeneration_feedback": []
}

DECISION RULES:
- Gate A fails → verdict="human_review", \
human_review_reason="not_health_instructional", all evaluation fields \
null, regeneration_feedback=[]
- Gate B fails → still evaluate steps; final verdict will be "regenerate", \
with "Question topic does not align with video content" as one of the \
regeneration_feedback bullets
- Both gates pass AND timeline_score ≥ 4 AND caption_score ≥ 4 AND \
judge_confidence_percentage ≥ 85 → verdict="accept"
- Both gates pass AND timeline_score ≥ 4 AND caption_score ≥ 4 AND \
judge_confidence_percentage < 85 → verdict="human_review", \
human_review_reason="low_confidence"
- Both gates pass AND (timeline_score < 4 OR caption_score < 4) → \
verdict="regenerate"

Rationale for the confidence gate: when scores are high but the judge \
is unsure (e.g., poor frame quality, occluded actions, ambiguous \
transitions, unclear narration), a human eye is the right check before \
the sample is accepted as Ground Truth. Be honest about \
judge_confidence_percentage — overconfident high scores defeat this \
safeguard.

For "regenerate", regeneration_feedback must be non-empty (1-4 \
categorical bullets, ≤15 words each, no prescriptive corrections).
For "accept" or "human_review", regeneration_feedback is an empty list.
"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def seconds_to_mmss(sec):
    total = int(round(float(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


# --------------------------------------------------------------------------- #
# Logging / progress visibility
# --------------------------------------------------------------------------- #

VERBOSE = False


def log(msg):
    """Print with a wall-clock timestamp so you can see WHEN things happen."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vlog(msg):
    """Per-sample detail; only printed with --verbose."""
    if VERBOSE:
        log(msg)


# In-flight tracker: maps sample_id -> (stage, start_time). The heartbeat
# thread prints this periodically, so if prepare ever looks frozen you can
# see exactly WHICH samples are being worked on, at WHAT stage, for HOW long.
_inflight = {}
_inflight_lock = threading.Lock()


def _mark(sample_id, stage):
    with _inflight_lock:
        _inflight[sample_id] = (stage, time.time())


def _unmark(sample_id):
    with _inflight_lock:
        _inflight.pop(sample_id, None)


def _inflight_snapshot():
    now = time.time()
    with _inflight_lock:
        items = [(sid, stage, now - t0) for sid, (stage, t0) in
                 _inflight.items()]
    return sorted(items, key=lambda x: -x[2])  # longest-running first


# --------------------------------------------------------------------------- #
# Audio transcription (cached). Whisper is NOT supported by the Batch API,
# so transcription always runs synchronously up front, during prepare.
# --------------------------------------------------------------------------- #

def transcribe_audio_with_timestamps(audio_path, client, audio_model):
    """Whisper with segment-level timestamps; returns formatted string."""
    try:
        with open(audio_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=audio_file,
                model=audio_model,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )

        formatted = ""
        segments = getattr(transcription, "segments", None)
        if segments:
            for segment in segments:
                start_str = seconds_to_mmss(segment.start)
                end_str = seconds_to_mmss(segment.end)
                formatted += f"[{start_str} - {end_str}] {segment.text.strip()}\n"
        else:
            formatted = "No spoken audio detected."
        return formatted
    except Exception as exc:
        print(f"   ⚠️  Whisper failed: {exc}")
        return "No audio transcript available."


def get_transcript(video_path, sample_id, client, audio_model,
                   transcript_cache_dir, ffmpeg_timeout=120):
    """Return cached transcript, or extract+transcribe+cache.

    FIX: audio extraction previously used moviepy (VideoFileClip +
    write_audiofile), which runs an ffmpeg subprocess with NO timeout and
    can block forever on corrupt/truncated clips — that was the real hang
    behind 'stuck in transcribe with zero API usage'. We now call ffmpeg
    directly with subprocess.run(timeout=...), which kills it hard if the
    clip is pathological. A timeout/failure is cached as a no-transcript
    result so the sample still gets judged (frames + steps only).
    """
    cache_path = transcript_cache_dir / f"{sample_id}.txt"
    if cache_path.exists():
        vlog(f"sample {sample_id}: transcript cache HIT")
        return cache_path.read_text(encoding="utf-8")
    vlog(f"sample {sample_id}: transcript cache MISS -> "
         f"extracting audio + Whisper")

    audio_path = video_path.with_suffix(".__judge.mp3")
    transcript = "No audio transcript available."

    _mark(sample_id, "extract_audio")
    t0 = time.time()
    cmd = [
        FFMPEG_EXE, "-y", "-v", "error",
        "-i", str(video_path),
        "-vn",                      # drop video
        "-ac", "1",                 # mono
        "-b:a", "32k",
        "-f", "mp3",
        str(audio_path),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=ffmpeg_timeout,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            if "does not contain any stream" in stderr or \
                    "Output file is empty" in stderr or \
                    "Stream map" in stderr:
                transcript = "No audio track found in the video."
                vlog(f"sample {sample_id}: no audio track")
            else:
                log(f"   ⚠️  sample {sample_id}: ffmpeg audio extraction "
                    f"failed: {stderr[:200]}")
        elif not audio_path.exists() or audio_path.stat().st_size == 0:
            transcript = "No audio track found in the video."
            vlog(f"sample {sample_id}: no audio track (empty output)")
        else:
            vlog(f"sample {sample_id}: audio extracted in "
                 f"{time.time() - t0:.1f}s "
                 f"({audio_path.stat().st_size / 1e6:.1f} MB), "
                 f"calling Whisper...")
            _mark(sample_id, "whisper")
            transcript = transcribe_audio_with_timestamps(
                audio_path, client, audio_model,
            )
    except subprocess.TimeoutExpired:
        log(f"   ⚠️  sample {sample_id}: ffmpeg KILLED after "
            f"{ffmpeg_timeout}s (corrupt clip?) — caching empty transcript")
    except Exception as exc:
        log(f"   ⚠️  sample {sample_id}: audio extraction failed: "
            f"{str(exc)[:200]}")
    finally:
        if audio_path.exists():
            try:
                audio_path.unlink()
            except Exception:
                pass

    cache_path.write_text(transcript, encoding="utf-8")
    return transcript


# --------------------------------------------------------------------------- #
# Frame extraction.
# FIX: clips with broken fps metadata (fps <= 0, NaN, or absurd values) used
# to yield step=0 -> `curr += 0` -> infinite loop that silently hung one
# prepare worker forever (the "stuck at 13400/13470" symptom). Now fps is
# sanitized, step is floored at 1, and a hard max-frames cap bounds the loop
# no matter what the container metadata claims.
# --------------------------------------------------------------------------- #

def extract_video_frames(video_path, seconds_per_frame, resize_to_512=False,
                         max_frames=600):
    """Extracts frames at the given cadence, optionally downscaled."""
    base64_frames = []

    video = cv2.VideoCapture(str(video_path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps != fps or fps > 240:  # 0/None/NaN/garbage
        fps = 30.0
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * seconds_per_frame)))
    curr = 0

    while curr < total_frames - 1 and len(base64_frames) < max_frames:
        video.set(cv2.CAP_PROP_POS_FRAMES, curr)
        success, frame = video.read()
        if not success:
            break

        if resize_to_512:
            h, w = frame.shape[:2]
            max_dim = 512
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            _, buf = cv2.imencode(".jpg", frame, encode_param)
        else:
            _, buf = cv2.imencode(".jpg", frame)

        base64_frames.append(base64.b64encode(buf).decode("utf-8"))
        curr += step

    video.release()
    return base64_frames


def build_frame_messages(frames, seconds_per_frame):
    """Interleave [MM:SS] text labels with image_url parts."""
    parts = []
    for i, b64 in enumerate(frames):
        ts = i * seconds_per_frame
        parts.append({"type": "text", "text": f"[{seconds_to_mmss(ts)}]"})
        parts.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64}",
                "detail": "low",
            },
        })
    return parts


# --------------------------------------------------------------------------- #
# Build one batch request line for a sample.
#   - Returns ("REQUEST", line_dict)            -> ready to batch
#   - Returns ("SKIPPED_CACHE", None)           -> already judged
#   - Returns ("FAILED", fail_record)           -> cannot build (missing clip…)
# --------------------------------------------------------------------------- #

def build_request_line(sample, client, judge_model, audio_model, clips_dir,
                       per_sample_dir, transcript_cache_dir,
                       seconds_per_frame, resize_512, max_frames,
                       ffmpeg_timeout):
    sample_id = sample["sample_id"]
    video_id = sample.get("video_id")
    question = sample["question"]
    video_length = sample["video_length"]
    clip_duration_mmss = sample.get("clip_duration_mmss") or \
                         seconds_to_mmss(video_length)
    steps_list = sample.get("steps_list", [])

    out_path = per_sample_dir / f"sample_{sample_id}.json"
    clip_path = clips_dir / f"{sample_id}.mp4"

    if out_path.exists():
        return "SKIPPED_CACHE", None

    if not clip_path.exists():
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "error_type": "clip_missing",
            "message": f"Clip not found at {clip_path}",
        }

    if not steps_list:
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "error_type": "no_steps_to_judge",
            "message": "Input record has empty steps_list",
        }

    t0 = time.time()

    _mark(sample_id, "get_transcript")
    transcript = get_transcript(
        clip_path, sample_id, client, audio_model, transcript_cache_dir,
        ffmpeg_timeout=ffmpeg_timeout,
    )

    _mark(sample_id, "extract_frames")
    vlog(f"sample {sample_id}: extracting frames...")
    frames = extract_video_frames(clip_path, seconds_per_frame, resize_512,
                                  max_frames)
    if not frames:
        _unmark(sample_id)
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "error_type": "no_frames_extracted",
            "message": "OpenCV could not decode any frames from the clip",
        }
    _mark(sample_id, "build_json")
    frame_parts = build_frame_messages(frames, seconds_per_frame)

    steps_json_text = json.dumps(
        {"steps_list": steps_list}, indent=2, ensure_ascii=False,
    )

    user_text = (
        f"**Context:**\n"
        f"- Question: {question}\n"
        f"- Clip duration: 00:00 to {clip_duration_mmss}\n\n"
        f"**Timestamped audio transcript (clip-local time):**\n"
        f"{transcript}\n\n"
        f"**Generated step timeline to evaluate "
        f"(timestamps are clip-local):**\n"
        f"{steps_json_text}\n\n"
        f"Below are sequential frames from the clip, each preceded by "
        f"its clip-local [MM:SS] timestamp:\n"
    )

    body = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": user_text},
                *frame_parts,
            ]},
        ],
        "response_format": {"type": "json_object"},
    }

    line = {
        "custom_id": f"sample_{sample_id}",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": body,
    }
    _unmark(sample_id)
    vlog(f"sample {sample_id}: ready ({len(frames)} frames, "
         f"{time.time() - t0:.1f}s)")
    return "REQUEST", line


# --------------------------------------------------------------------------- #
# SUBMIT one chunk: upload the JSONL and create a batch job.
# --------------------------------------------------------------------------- #

def submit_single_chunk(client, c, completion_window):
    if c.get("batch_id"):
        log(f"chunk {c['chunk_index']}: already submitted ({c['batch_id']})")
        return c
    path = Path(c["jsonl_path"])
    size_mb = path.stat().st_size / 1e6
    log(f"chunk {c['chunk_index']}: uploading {path.name} "
        f"({c['n_requests']} requests, {size_mb:.1f} MB)...")
    t0 = time.time()
    with path.open("rb") as fh:
        uploaded = client.files.create(file=fh, purpose="batch")
    log(f"chunk {c['chunk_index']}: upload done in {time.time() - t0:.1f}s "
        f"(file_id={uploaded.id}), creating batch job...")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window=completion_window,
        metadata={"chunk_index": str(c["chunk_index"])},
    )
    c["input_file_id"] = uploaded.id
    c["batch_id"] = batch.id
    c["status"] = batch.status
    log(f"chunk {c['chunk_index']}: -> batch {batch.id} "
        f"status={batch.status}")
    return c


def submit_chunks(client, chunks, completion_window):
    for c in chunks:
        try:
            submit_single_chunk(client, c, completion_window)
        except Exception as exc:
            print(f"   ⚠️  chunk {c['chunk_index']} submit failed: {exc}")
            print(f"      Re-run with --mode submit to retry unsubmitted "
                  f"chunks.")
    return chunks


# --------------------------------------------------------------------------- #
# PREPARE: build JSONL chunks (size + count bounded), respecting the cache.
# If on_chunk_closed is given, each chunk is handed off (i.e. uploaded and
# submitted) AS SOON AS it is full, instead of waiting for all 13k samples.
# A tail hang or crash then only affects the last partial chunk.
# --------------------------------------------------------------------------- #

def prepare_chunks(input_samples, client, args, clips_dir, per_sample_dir,
                   transcript_cache_dir, batch_dir, failed_by_id,
                   on_chunk_closed=None):
    n_skipped = 0
    chunks = []  # list of dicts describing each written jsonl file

    # Streaming chunk writer state.
    chunk_index = 0
    chunk_fh = None
    chunk_path = None
    chunk_count = 0
    chunk_bytes = 0

    def open_chunk():
        nonlocal chunk_fh, chunk_path, chunk_count, chunk_bytes
        chunk_path = batch_dir / f"batch_input_{chunk_index:03d}.jsonl"
        chunk_fh = chunk_path.open("w", encoding="utf-8")
        chunk_count = 0
        chunk_bytes = 0

    def close_chunk():
        nonlocal chunk_fh
        if chunk_fh is not None:
            chunk_fh.close()
            chunk_fh = None
            if chunk_count == 0:
                return
            log(f"chunk {chunk_index} closed: {chunk_count} requests, "
                f"{chunk_bytes / 1e6:.1f} MB")
            c = {
                "chunk_index": chunk_index,
                "jsonl_path": str(chunk_path),
                "n_requests": chunk_count,
                "input_file_id": None,
                "batch_id": None,
                "status": "prepared",
                "output_file_id": None,
                "error_file_id": None,
                "collected": False,
            }
            chunks.append(c)
            if on_chunk_closed is not None:
                try:
                    on_chunk_closed(c)
                except Exception as exc:
                    print(f"   ⚠️  chunk {c['chunk_index']} immediate submit "
                          f"failed: {exc} (will retry at end)")

    def write_line(line):
        nonlocal chunk_index, chunk_count, chunk_bytes
        payload = json.dumps(line, ensure_ascii=False)
        encoded = payload.encode("utf-8")
        # Roll to a new chunk if adding this line would breach either limit.
        if chunk_fh is not None and chunk_count > 0 and (
            chunk_count >= args.max_requests_per_batch
            or chunk_bytes + len(encoded) + 1 > args.max_bytes_per_batch
        ):
            close_chunk()
            chunk_index += 1
            open_chunk()
        if chunk_fh is None:
            open_chunk()
        chunk_fh.write(payload + "\n")
        chunk_count += 1
        chunk_bytes += len(encoded) + 1

    open_chunk()
    total = len(input_samples)
    n_done = 0
    t_start = time.time()

    # Heartbeat watchdog: every --heartbeat seconds, print overall progress
    # and every sample currently being processed (stage + elapsed). If the
    # pipeline ever stalls, this tells you exactly which sample is stuck.
    stop_heartbeat = threading.Event()

    def heartbeat():
        while not stop_heartbeat.wait(args.heartbeat):
            snap = _inflight_snapshot()
            queued = sum(c['n_requests'] for c in chunks) + chunk_count
            log(f"♥ heartbeat: {n_done}/{total} done, queued={queued}, "
                f"skipped={n_skipped}, failed={len(failed_by_id)}, "
                f"in-flight={len(snap)}")
            for sid, stage, elapsed in snap[:args.prep_workers]:
                marker = "  ⚠️ SLOW" if elapsed > 120 else ""
                log(f"    · sample {sid}: {stage} for {elapsed:.0f}s{marker}")

    hb_thread = threading.Thread(target=heartbeat, daemon=True)
    hb_thread.start()

    def task(sample):
        return build_request_line(
            sample, client, args.judge_model, args.audio_model, clips_dir,
            per_sample_dir, transcript_cache_dir,
            args.seconds_per_frame, args.resize_512, args.max_frames,
            args.ffmpeg_timeout,
        )

    with ThreadPoolExecutor(max_workers=max(1, args.prep_workers)) as ex:
        future_to_sample = {ex.submit(task, s): s for s in input_samples}
        for fut in as_completed(future_to_sample):
            sample = future_to_sample[fut]
            sid = sample.get("sample_id")
            try:
                # Per-future timeout so one pathological sample cannot hang
                # the whole pipeline. NOTE: as_completed only yields finished
                # futures, so .result() here returns immediately; the real
                # stall protection is the fps fix + max_frames cap + client
                # timeout above. This is a final safety net for .result()
                # itself.
                status, payload = fut.result(timeout=args.per_sample_timeout)
            except Exception as exc:
                _unmark(sid)
                status, payload = "FAILED", {
                    "sample_id": sid,
                    "video_id": sample.get("video_id"),
                    "error_type": "prepare_exception",
                    "message": str(exc)[:500],
                }
                log(f"   ✗ sample {sid} failed in prepare: {str(exc)[:120]}")

            if status == "REQUEST":
                write_line(payload)
                failed_by_id.pop(sid, None)
            elif status == "SKIPPED_CACHE":
                n_skipped += 1
                failed_by_id.pop(sid, None)
            elif status == "FAILED":
                failed_by_id[sid] = payload

            n_done += 1
            if n_done % 25 == 0 or n_done == total:
                elapsed = time.time() - t_start
                rate = n_done / elapsed if elapsed > 0 else 0
                remaining = total - n_done
                eta_s = remaining / rate if rate > 0 else 0
                queued = sum(c['n_requests'] for c in chunks) + chunk_count
                log(f"[prepare] {n_done}/{total} "
                    f"({100 * n_done / total:.1f}%)  "
                    f"queued={queued} skipped={n_skipped} "
                    f"failed={len(failed_by_id)}  "
                    f"rate={rate:.1f}/s  ETA={eta_s / 60:.1f}min")

    stop_heartbeat.set()
    close_chunk()

    print(f"\n   Prepared {len(chunks)} chunk file(s), "
          f"{sum(c['n_requests'] for c in chunks)} requests total, "
          f"{n_skipped} cache skips, {len(failed_by_id)} build failures.")
    return chunks


# --------------------------------------------------------------------------- #
# POLL: refresh batch statuses.
# --------------------------------------------------------------------------- #

TERMINAL = {"completed", "failed", "expired", "cancelled"}


def poll_chunks(client, chunks, verbose=True):
    for c in chunks:
        if not c.get("batch_id"):
            continue
        try:
            batch = client.batches.retrieve(c["batch_id"])
        except Exception as exc:
            print(f"   ⚠️  poll failed for chunk {c['chunk_index']}: {exc}")
            continue
        c["status"] = batch.status
        c["output_file_id"] = batch.output_file_id
        c["error_file_id"] = batch.error_file_id
        if verbose:
            counts = getattr(batch, "request_counts", None)
            done = getattr(counts, "completed", "?") if counts else "?"
            err = getattr(counts, "failed", "?") if counts else "?"
            tot = getattr(counts, "total", "?") if counts else "?"
            log(f"chunk {c['chunk_index']} ({c['batch_id']}): "
                f"{batch.status}  completed={done} failed={err} total={tot}")
    return chunks


def all_terminal(chunks):
    return all(c.get("status") in TERMINAL for c in chunks if c.get("batch_id"))


# --------------------------------------------------------------------------- #
# COLLECT: download outputs, rebuild per-sample records, route to buckets.
# --------------------------------------------------------------------------- #

def collect_chunks(client, chunks, samples_by_id, per_sample_dir, bucket_dirs,
                   failed_by_id):
    n_written = 0

    for c in chunks:
        if c.get("collected"):
            continue
        status = c.get("status")
        if status != "completed" and not c.get("output_file_id"):
            if status in ("failed", "expired", "cancelled"):
                print(f"   chunk {c['chunk_index']}: batch {status}; "
                      f"see error_file_id={c.get('error_file_id')}")
            else:
                print(f"   chunk {c['chunk_index']}: not ready (status={status})")
            continue

        # Parse the successful-output file.
        out_file_id = c.get("output_file_id")
        if out_file_id:
            log(f"chunk {c['chunk_index']}: downloading output file "
                f"{out_file_id}...")
            text = client.files.content(out_file_id).text
            lines = [l for l in text.splitlines() if l.strip()]
            log(f"chunk {c['chunk_index']}: processing "
                f"{len(lines)} result lines...")
            for i, raw in enumerate(lines, 1):
                n_written += _process_output_line(
                    raw, samples_by_id, per_sample_dir, bucket_dirs,
                    failed_by_id,
                )
                if i % 500 == 0:
                    log(f"chunk {c['chunk_index']}: {i}/{len(lines)} "
                        f"lines processed, {n_written} records written")

        # Parse the error file, if any, into the failed log.
        err_file_id = c.get("error_file_id")
        if err_file_id:
            err_text = client.files.content(err_file_id).text
            for raw in err_text.splitlines():
                if not raw.strip():
                    continue
                _process_error_line(raw, samples_by_id, failed_by_id)

        c["collected"] = True
        print(f"   chunk {c['chunk_index']}: collected.")

    print(f"\n   Wrote {n_written} new per-sample records.")
    return n_written


def _process_output_line(raw, samples_by_id, per_sample_dir, bucket_dirs,
                         failed_by_id):
    obj = json.loads(raw)
    custom_id = obj.get("custom_id", "")
    sid_str = custom_id[len("sample_"):] if custom_id.startswith("sample_") \
        else custom_id
    sample = samples_by_id.get(sid_str)
    err = obj.get("error")
    resp = obj.get("response")

    if err or not resp or resp.get("status_code") != 200:
        failed_by_id[sid_str] = {
            "sample_id": sid_str,
            "video_id": sample.get("video_id") if sample else None,
            "error_type": "batch_line_error",
            "message": json.dumps(err)[:500] if err else
                       f"status_code={resp.get('status_code') if resp else 'none'}",
        }
        return 0

    try:
        content = resp["body"]["choices"][0]["message"]["content"]
        verdict_json = json.loads(content)
    except Exception as exc:
        failed_by_id[sid_str] = {
            "sample_id": sid_str,
            "video_id": sample.get("video_id") if sample else None,
            "error_type": "parse_error",
            "message": str(exc)[:500],
        }
        return 0

    if sample is None:
        # Output for a sample not in the current input file; still persist it.
        sample = {"sample_id": sid_str}

    record = {
        "sample_id": sample.get("sample_id", sid_str),
        "video_id": sample.get("video_id"),
        "video_url": sample.get("video_url"),
        "question": sample.get("question"),
        "question_original": sample.get("question_original"),
        "question_was_rewritten": sample.get("question_was_rewritten"),
        "answer_start_second": sample.get("answer_start_second"),
        "answer_end_second": sample.get("answer_end_second"),
        "video_length": sample.get("video_length"),
        "clip_duration_mmss": sample.get("clip_duration_mmss"),
        "steps_list": sample.get("steps_list", []),
        "judge_verdict": verdict_json,
    }

    out_path = per_sample_dir / f"sample_{record['sample_id']}.json"
    out_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    verdict = verdict_json.get("verdict", "regenerate")
    bucket_dir = bucket_dirs.get(verdict) or bucket_dirs["regenerate"]
    (bucket_dir / f"sample_{record['sample_id']}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    failed_by_id.pop(sid_str, None)
    return 1


def _process_error_line(raw, samples_by_id, failed_by_id):
    obj = json.loads(raw)
    custom_id = obj.get("custom_id", "")
    sid_str = custom_id[len("sample_"):] if custom_id.startswith("sample_") \
        else custom_id
    sample = samples_by_id.get(sid_str)
    failed_by_id[sid_str] = {
        "sample_id": sid_str,
        "video_id": sample.get("video_id") if sample else None,
        "error_type": "batch_error_file",
        "message": json.dumps(obj.get("error") or obj)[:500],
    }


# --------------------------------------------------------------------------- #
# Merge / summary
# --------------------------------------------------------------------------- #

def merge_outputs(per_sample_dir, judge_log_path):
    print("\n--- 📦 Merging per-sample judge files ---")
    files = sorted(
        per_sample_dir.glob("sample_*.json"),
        key=lambda p: p.stem.split("_", 1)[1],
    )
    print(f"   Found {len(files)} per-sample files.")

    log = []
    counts = {"accept": 0, "regenerate": 0, "human_review": 0, "unknown": 0}
    review_reasons = {}
    for p in files:
        rec = json.loads(p.read_text(encoding="utf-8"))
        log.append(rec)
        v = rec.get("judge_verdict", {}).get("verdict", "unknown")
        counts[v] = counts.get(v, 0) + 1
        if v == "human_review":
            reason = rec["judge_verdict"].get("human_review_reason") or "unknown"
            review_reasons[reason] = review_reasons.get(reason, 0) + 1

    judge_log_path.write_text(
        json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"   Wrote {judge_log_path}")
    print(f"   Verdict counts:")
    for k, v in counts.items():
        if v:
            print(f"      {k}: {v}")
    if review_reasons:
        print(f"   Human-review reasons:")
        for k, v in sorted(review_reasons.items(), key=lambda x: -x[1]):
            print(f"      {k}: {v}")


# --------------------------------------------------------------------------- #
# State persistence
# --------------------------------------------------------------------------- #

def load_state(state_path):
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return None


def save_state(state_path, state):
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(state_path)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(
        description="Batch-API judge for HealthVidQA step timelines.")
    ap.add_argument("--input", required=True,
                    help="train_with_steps.json from the generation stage.")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing {sample_id}.mp4 clips.")
    ap.add_argument("--output-dir", required=True,
                    help="Output dir for judge results and bucket routing.")
    ap.add_argument("--judge-model", default="gpt-5.4-mini",
                    help="OpenAI model id for judging.")
    ap.add_argument("--audio-model", default="whisper-1",
                    help="OpenAI model id for transcription (synchronous).")
    ap.add_argument("--prep-workers", type=int, default=4,
                    help="Threads for transcription/frame extraction in prepare.")
    ap.add_argument("--seconds-per-frame", type=int, default=1,
                    help="Frame sampling rate (default 1 fps).")
    ap.add_argument("--resize-512", action="store_true",
                    help="Downscale frames to 512px max + JPEG q80. Shrinks the "
                         "batch input file (token cost is unchanged at low detail).")
    ap.add_argument("--max-frames", type=int, default=600,
                    help="Hard cap on frames per clip (guards against clips "
                         "with broken duration/fps metadata).")
    ap.add_argument("--per-sample-timeout", type=int, default=900,
                    help="Safety-net timeout (s) when reading a prepare result.")
    ap.add_argument("--ffmpeg-timeout", type=int, default=120,
                    help="Hard kill timeout (s) for ffmpeg audio extraction "
                         "per clip; corrupt clips get an empty transcript "
                         "instead of hanging a worker.")
    ap.add_argument("--api-timeout", type=float, default=180.0,
                    help="Per-request timeout (s) for OpenAI HTTP calls.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional: only consider the first N samples.")
    ap.add_argument("--completion-window", default="24h",
                    help="Batch completion window (currently '24h').")
    ap.add_argument("--max-requests-per-batch", type=int, default=40000,
                    help="Max requests per batch file (API cap is 50000).")
    ap.add_argument("--max-bytes-per-batch", type=int, default=150_000_000,
                    help="Approx max bytes per input file (API cap ~200MB).")
    ap.add_argument("--poll-interval", type=int, default=120,
                    help="Seconds between status polls when running/--wait.")
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="Per-sample logging: transcript cache hit/miss, "
                         "frame extraction, per-sample build time.")
    ap.add_argument("--heartbeat", type=int, default=60,
                    help="Seconds between heartbeat lines during prepare; "
                         "each heartbeat lists currently-processing samples "
                         "with their stage and elapsed time.")
    ap.add_argument("--no-incremental-submit", action="store_true",
                    help="Disable submit-as-soon-as-chunk-is-full; prepare "
                         "everything first, then submit all chunks at the end.")
    ap.add_argument(
        "--mode",
        choices=["run", "submit", "poll", "collect", "merge-only"],
        default="run",
        help="run = submit + wait + collect + merge. "
             "submit = prepare + upload + create batches, then exit. "
             "poll = print current batch statuses. "
             "collect = download finished batches + route + merge. "
             "merge-only = rebuild merged log from existing per-sample files.")
    args = ap.parse_args()

    global VERBOSE
    VERBOSE = args.verbose

    input_path = Path(args.input)
    clips_dir = Path(args.clips_dir)
    output_dir = Path(args.output_dir)
    per_sample_dir = output_dir / "judge_outputs"
    transcript_cache_dir = output_dir / "transcript_cache"
    batch_dir = output_dir / "batch_files"
    judge_log_path = output_dir / "judge_log.json"
    failed_path = output_dir / "failed_samples.json"
    state_path = output_dir / "batch_state.json"

    bucket_dirs = {
        "accept":       output_dir / "accepted",
        "regenerate":   output_dir / "regenerate",
        "human_review": output_dir / "human_review",
    }
    for d in (output_dir, per_sample_dir, transcript_cache_dir, batch_dir,
              *bucket_dirs.values()):
        d.mkdir(parents=True, exist_ok=True)

    # Failed log (shared across stages).
    if failed_path.exists():
        existing = json.loads(failed_path.read_text(encoding="utf-8"))
        failed_by_id = {r["sample_id"]: r for r in existing}
    else:
        failed_by_id = {}

    def flush_failed():
        tmp = failed_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(list(failed_by_id.values()), indent=2,
                       ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(failed_path)

    if args.mode == "merge-only":
        merge_outputs(per_sample_dir, judge_log_path)
        return

    print(f"Loading input: {input_path}")
    input_samples = json.loads(input_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        input_samples = input_samples[:args.limit]
    samples_by_id = {str(s["sample_id"]): s for s in input_samples}
    print(f"   {len(input_samples)} samples to consider.")
    print(f"   Clips dir:    {clips_dir}")
    print(f"   Judge model:  {args.judge_model}")
    print(f"   Audio model:  {args.audio_model}")
    print(f"   Mode:         {args.mode}")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY env var not set.")
    # FIX: explicit timeout so a stalled Whisper/upload call cannot block a
    # prepare worker indefinitely.
    client = OpenAI(api_key=api_key, timeout=args.api_timeout, max_retries=2)

    state = load_state(state_path)

    # ----- SUBMIT (and the submit phase of "run") ----- #
    if args.mode in ("run", "submit"):
        if state and any(c.get("batch_id") for c in state.get("chunks", [])):
            print("\n⚠️  Existing batch_state.json with submitted batches found.")
            print("    Skipping resubmission. Use --mode poll/collect to "
                  "continue, or delete batch_state.json to start over.")
        else:
            print("\n--- 🧱 Preparing batch input (transcribe + extract + JSONL) ---")

            # State is created up front and saved after every chunk submit,
            # so a crash mid-prepare loses nothing already submitted.
            state = {
                "input_path": str(input_path),
                "judge_model": args.judge_model,
                "created_at": time.time(),
                "chunks": [],
            }

            def on_chunk_closed(c):
                """Upload + submit a chunk the moment its JSONL is full."""
                submit_single_chunk(client, c, args.completion_window)
                state["chunks"].append(c)
                save_state(state_path, state)
                flush_failed()

            callback = None if args.no_incremental_submit else on_chunk_closed

            chunks = prepare_chunks(
                input_samples, client, args, clips_dir, per_sample_dir,
                transcript_cache_dir, batch_dir, failed_by_id,
                on_chunk_closed=callback,
            )
            flush_failed()

            if not chunks:
                print("\nNothing to submit (all samples cached or failed). "
                      "Merging existing outputs.")
                merge_outputs(per_sample_dir, judge_log_path)
                return

            # Submit anything not yet submitted (all chunks when incremental
            # submit is disabled; retry of any chunk whose immediate submit
            # failed otherwise).
            print("\n--- 🚀 Submitting remaining batches ---")
            chunks = submit_chunks(client, chunks, args.completion_window)
            state["chunks"] = chunks
            save_state(state_path, state)
            print(f"\n   Saved batch state -> {state_path}")

        if args.mode == "submit":
            print("\nSubmitted. Re-run with --mode collect once batches finish "
                  "(or --mode poll to check status).")
            return

    # ----- (run continues here: wait-poll loop) ----- #
    if state is None:
        raise SystemExit("No batch_state.json found. Run --mode submit first.")
    chunks = state["chunks"]

    if args.mode == "poll":
        print("\n--- 📡 Polling ---")
        poll_chunks(client, chunks)
        save_state(state_path, state)
        return

    if args.mode == "run":
        print("\n--- 📡 Waiting for batches to finish "
              f"(poll every {args.poll_interval}s) ---")
        while True:
            poll_chunks(client, chunks)
            save_state(state_path, state)
            if all_terminal(chunks):
                break
            time.sleep(args.poll_interval)

    # ----- COLLECT (mode collect, or the tail of run) ----- #
    print("\n--- ⬇️  Collecting results ---")
    poll_chunks(client, chunks, verbose=False)  # refresh file ids
    collect_chunks(client, chunks, samples_by_id, per_sample_dir, bucket_dirs,
                   failed_by_id)
    save_state(state_path, state)
    flush_failed()

    print("\n" + "=" * 60)
    print("Judging (batch) complete.")
    print(f"   Failed: {len(failed_by_id)}")
    if failed_by_id:
        by_type = {}
        for r in failed_by_id.values():
            t = r.get("error_type", "unknown")
            by_type[t] = by_type.get(t, 0) + 1
        for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
            print(f"      {t}: {c}")
        print(f"   Log: {failed_path}")
    print("=" * 60)

    merge_outputs(per_sample_dir, judge_log_path)


if __name__ == "__main__":
    main()