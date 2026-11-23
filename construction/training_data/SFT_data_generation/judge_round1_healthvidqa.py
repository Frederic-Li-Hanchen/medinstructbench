import argparse
import base64
import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import cv2
from moviepy import VideoFileClip
from openai import OpenAI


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
# Audio transcription (cached)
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
                   transcript_cache_dir):
    """Return cached transcript, or extract+transcribe+cache."""
    cache_path = transcript_cache_dir / f"{sample_id}.txt"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    audio_path = video_path.with_suffix(".__judge.mp3")
    transcript = "No audio transcript available."
    clip = None
    try:
        clip = VideoFileClip(str(video_path))
        if clip.audio is not None:
            clip.audio.write_audiofile(str(audio_path), bitrate="32k",
                                       logger=None)
            transcript = transcribe_audio_with_timestamps(
                audio_path, client, audio_model,
            )
        else:
            transcript = "No audio track found in the video."
    except Exception as exc:
        print(f"   ⚠️  Audio extraction failed: {exc}")
    finally:
        if clip is not None:
            if clip.audio is not None:
                clip.audio.close()
            clip.close()
        if audio_path.exists():
            try:
                audio_path.unlink()
            except Exception:
                pass

    cache_path.write_text(transcript, encoding="utf-8")
    return transcript


# --------------------------------------------------------------------------- #
# Frame extraction (optional 512px + lower quality)
# --------------------------------------------------------------------------- #

def extract_video_frames(video_path, seconds_per_frame, resize_to_512=False):
    """Extracts frames at the given cadence, optionally downscaled."""
    base64_frames = []

    video = cv2.VideoCapture(str(video_path))
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    step = int(fps * seconds_per_frame)
    curr = 0

    while curr < total_frames - 1:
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
# Per-sample evaluation
# --------------------------------------------------------------------------- #

def evaluate_sample(sample, client, judge_model, audio_model, clips_dir,
                    per_sample_dir, bucket_dirs, transcript_cache_dir,
                    seconds_per_frame_default=1):
    """Judge a single sample. Returns (status, fail_record).

    status ∈ {"SKIPPED_CACHE", "SUCCESS", "FAILED"}.
    """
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

    print(f"\n--- ⚖️  Judging sample {sample_id} (video {video_id}) ---")
    print(f"   Question: {question[:80]}")
    print(f"   Clip:     {clip_path.name}  duration={clip_duration_mmss}  "
          f"steps={len(steps_list)}")

    # Transcript (cached).
    transcript = get_transcript(
        clip_path, sample_id, client, audio_model, transcript_cache_dir,
    )

    # Frames (with fallback degradation on payload errors).
    current_spf = seconds_per_frame_default
    resize_flag = False
    frames = extract_video_frames(clip_path, current_spf, resize_flag)

    system_prompt = JUDGE_SYSTEM_PROMPT

    steps_json_text = json.dumps(
        {"steps_list": steps_list}, indent=2, ensure_ascii=False,
    )

    max_retries = 3
    verdict_json = None
    last_error = None
    for attempt in range(max_retries):
        frame_parts = build_frame_messages(frames, current_spf)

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

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": user_text},
                *frame_parts,
            ]},
        ]

        try:
            response = client.chat.completions.create(
                model=judge_model,
                messages=messages,
                response_format={"type": "json_object"},
            )
            verdict_json = json.loads(response.choices[0].message.content)

            # Log prompt-caching hit rate so we can confirm caching is working.
            usage = getattr(response, "usage", None)
            details = getattr(usage, "prompt_tokens_details", None) if usage else None
            cached = getattr(details, "cached_tokens", 0) if details else 0
            if usage:
                print(f"   tokens: prompt={usage.prompt_tokens} cached={cached}")
            break
        except Exception as exc:
            last_error = exc
            msg = str(exc)
            clean = msg.split("\n")[0][:200] if "<html>" in msg else msg[:200]
            print(f"   ⚠️  API error (attempt {attempt+1}/{max_retries}): {clean}")

            # Fallback: shrink payload by halving frame rate + downscaling.
            if not resize_flag:
                print("   🎬 Applying fallback: 1 frame / 2s, max 512px")
                current_spf = 2
                resize_flag = True
                frames = extract_video_frames(clip_path, current_spf,
                                              resize_flag)
                continue

            if attempt < max_retries - 1:
                time.sleep(5)

    if verdict_json is None:
        return "FAILED", {
            "sample_id": sample_id,
            "video_id": video_id,
            "error_type": "api_error",
            "message": str(last_error)[:500] if last_error else "unknown",
        }

    # Build the per-sample record: input + verdict bundled together.
    record = {
        "sample_id": sample_id,
        "video_id": video_id,
        "video_url": sample.get("video_url"),
        "question": question,
        "question_original": sample.get("question_original"),
        "question_was_rewritten": sample.get("question_was_rewritten"),
        "answer_start_second": sample.get("answer_start_second"),
        "answer_end_second": sample.get("answer_end_second"),
        "video_length": video_length,
        "clip_duration_mmss": clip_duration_mmss,
        "steps_list": steps_list,
        "judge_verdict": verdict_json,
    }

    out_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Route into bucket directory.
    verdict = verdict_json.get("verdict", "regenerate")
    bucket_dir = bucket_dirs.get(verdict)
    if bucket_dir is None:
        print(f"   ⚠️  Unknown verdict '{verdict}'; routing to regenerate")
        bucket_dir = bucket_dirs["regenerate"]
    bucket_path = bucket_dir / f"sample_{sample_id}.json"
    bucket_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Brief status print.
    if verdict == "accept":
        ts = verdict_json.get("timeline_score")
        cs = verdict_json.get("caption_score")
        conf = verdict_json.get("judge_confidence_percentage")
        print(f"   🟢 ACCEPT  (timeline={ts} caption={cs} conf={conf}%)")
    elif verdict == "human_review":
        reason = verdict_json.get("human_review_reason")
        print(f"   🔵 HUMAN_REVIEW ({reason})")
    else:
        n_fb = len(verdict_json.get("regeneration_feedback") or [])
        print(f"   🟡 REGENERATE ({n_fb} feedback bullets)")

    return "SUCCESS", None


# --------------------------------------------------------------------------- #
# Merge / summary
# --------------------------------------------------------------------------- #

def merge_outputs(per_sample_dir, judge_log_path):
    print("\n--- 📦 Merging per-sample judge files ---")
    files = sorted(
        per_sample_dir.glob("sample_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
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
        json.dumps(log, indent=2, ensure_ascii=False),
        encoding="utf-8",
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
# Entry point
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="train_with_steps.json from the generation stage.")
    ap.add_argument("--clips-dir", required=True,
                    help="Directory containing {sample_id}.mp4 clips.")
    ap.add_argument("--output-dir", required=True,
                    help="Output dir for judge results and bucket routing.")
    ap.add_argument("--judge-model", default="gpt-5.4-mini",
                    help="OpenAI model id for judging.")
    ap.add_argument("--audio-model", default="whisper-1",
                    help="OpenAI model id for transcription.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel worker threads. 4 is a safe default.")
    ap.add_argument("--seconds-per-frame", type=int, default=1,
                    help="Frame sampling rate (default 1 fps).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional: only judge the first N samples.")
    ap.add_argument("--merge-only", action="store_true",
                    help="Skip API calls; just rebuild the merged log.")
    args = ap.parse_args()

    input_path = Path(args.input)
    clips_dir = Path(args.clips_dir)
    output_dir = Path(args.output_dir)
    per_sample_dir = output_dir / "judge_outputs"
    transcript_cache_dir = output_dir / "transcript_cache"
    judge_log_path = output_dir / "judge_log.json"
    failed_path = output_dir / "failed_samples.json"

    bucket_dirs = {
        "accept":       output_dir / "accepted",
        "regenerate":   output_dir / "regenerate",
        "human_review": output_dir / "human_review",
    }
    for d in (output_dir, per_sample_dir, transcript_cache_dir,
              *bucket_dirs.values()):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Loading input: {input_path}")
    input_samples = json.loads(input_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        input_samples = input_samples[:args.limit]
    print(f"   {len(input_samples)} samples to consider.")
    print(f"   Clips dir: {clips_dir}")
    print(f"   Judge model: {args.judge_model}")
    print(f"   Audio model: {args.audio_model}")

    if args.merge_only:
        merge_outputs(per_sample_dir, judge_log_path)
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY env var not set.")
    client = OpenAI(api_key=api_key)

    n_success = 0
    n_skipped = 0

    if failed_path.exists():
        existing = json.loads(failed_path.read_text(encoding="utf-8"))
        failed_by_id = {r["sample_id"]: r for r in existing}
    else:
        failed_by_id = {}

    state_lock = threading.Lock()

    def flush_failed():
        tmp = failed_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(list(failed_by_id.values()), indent=2,
                       ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(failed_path)

    def worker(sample):
        sid = sample.get("sample_id")
        try:
            status, fail_record = evaluate_sample(
                sample, client, args.judge_model, args.audio_model,
                clips_dir, per_sample_dir, bucket_dirs, transcript_cache_dir,
                seconds_per_frame_default=args.seconds_per_frame,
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
    finally:
        executor.shutdown(wait=True)
        with state_lock:
            flush_failed()

    print("\n" + "=" * 60)
    print("Judging pass complete.")
    print(f"   API successes: {n_success}")
    print(f"   Cache skips:   {n_skipped}")
    print(f"   Failed:        {len(failed_by_id)}")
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