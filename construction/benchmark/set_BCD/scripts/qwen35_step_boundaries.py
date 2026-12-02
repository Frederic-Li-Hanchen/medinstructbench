"""
Decide step boundaries for the set_BCD samples (892 samples lacking 3
full human annotations) by having Qwen3.5-27B reason over the WhisperX
time-aligned transcript -- no video frames, text-only, using the model's
thinking/reasoning mode.

The step definition (the "Definition of a Well-Formed Step" rules) is
carried over verbatim from the step-definition prompt, except rule 6 (Visual
Necessity), which is reworded because this pipeline has no visual signal:
the model is told to use narration/pacing cues instead of frame content to
judge whether a span is a real step vs. narration-only filler.

Input : set_BCD/manifest.json (892 samples)
        set_BCD/transcripts/{video_id}.json (WhisperX aligned output)
Output: set_BCD/qwen35_step_boundaries/sample_{sid}.json
          -- parsed steps_list
        set_BCD/qwen35_step_boundaries/raw/sample_{sid}_raw.json
          -- full model response incl. reasoning_content, for audit
Resumable: samples whose parsed output already exists are skipped.

Requires a Qwen3.5-27B vLLM server with an OpenAI-compatible endpoint
(default http://localhost:8001/v1).

Run from the benchmark/ folder (needs only `requests`):
  python3 set_BCD/scripts/qwen35_step_boundaries.py --limit 3
  python3 set_BCD/scripts/qwen35_step_boundaries.py
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# Ignore any http(s)_proxy settings: the vLLM endpoint is local.
SESSION = requests.Session()
SESSION.trust_env = False

HERE = "set_BCD"
MANIFEST_PATH = os.environ.get("BENCH_MANIFEST", f"{HERE}/manifest.json")
TRANSCRIPT_DIR = os.environ.get("BENCH_TRANSCRIPTS", f"{HERE}/transcripts")
# Model name, output dir and endpoint are overridable via env so the same
# script can drive Qwen3.5, Qwen3.6, etc. into separate output folders.
OUT_DIR = os.environ.get("STEP_OUT_DIR", f"{HERE}/qwen35_step_boundaries")
RAW_DIR = f"{OUT_DIR}/raw"

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8001/v1/chat/completions")
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen3.5-27B")
CONTEXT_PAD_SEC = 20  # transcript context shown before/after the answer span

SYSTEM_PROMPT = (
    "You are an expert Medical Video Data Creator. Your task is to generate "
    "the \"Ground Truth\" step segmentation (timelines and captions) for "
    "medical instructional videos, working ONLY from a time-aligned speech "
    "transcript (no video frames are available to you). Reason carefully "
    "and step by step before producing your final answer.\n\n"
    "**Output Schema (final answer only):**\n"
    "You must output ONLY valid JSON in the exact format below. Do not "
    "include markdown formatting in the final answer.\n\n"
    "{\n"
    "  \"steps_list\":[\n"
    "    {\n"
    "      \"step_caption\": \"string\",\n"
    "      \"step_caption_start\": \"MM:SS\",\n"
    "      \"step_caption_end\": \"MM:SS\"\n"
    "    }\n"
    "  ]\n"
    "}"
)

USER_PROMPT_TEMPLATE = """Instruction:
Your goal is to generate a comprehensive, step-by-step guide to answer the question: **"{question}"**.
You must perform a multi-step analysis to derive the Ground Truth from the provided TRANSCRIPT of the video. Analyze the segment from **{answer_start} to {answer_end}** acoustically (via the transcript's words and timing) -- no visual information is available.

**Input Context:**
1. **The Question:** "{question}"
2. **Answer Segment:** {answer_start} to {answer_end} (The **Absolute Source of Truth** for content and timing).
3. **Time-aligned transcript** (word-level timestamps aggregated into sentences, MM:SS format, covering the answer segment plus {pad}s of context on each side for continuity; lines outside the answer segment are for context only):

{transcript_block}

**Execution Workflow:**
1. **Transcript Verification:** Read through the transcript covering the answer segment. Identify where step transitions occur based on narration content, imperative phrasing, sequencing words ("first", "next", "now", "then"), and changes in the described action/body part/item.
2. **Caption Generation:** Generate the step caption for each verified step segment.
   - Ensure the caption matches what the narration describes as happening *at that time*, phrased as an instruction (not merely quoting the narrator).
   - Use clear, concise, medically **imperative natural language**.

**Definition of a "Well-Formed Step":**
1. **Atomic Instruction:** Each step is exactly ONE instruction: it directs one sub-goal and can be stated as a single, clear, imperative sentence. If a time range contains actions that would each need their own imperative sentence, they are SEPARATE steps -- split them, even if each is brief or they are closely related.
2. **Do NOT Merge Distinct Instructions:** Never bundle multiple distinct instructions into one step, and never skip a distinct instruction because it is short. Long videos contain many steps; keep splitting at every genuine instruction change all the way to the end of the segment.
3. **Repetitions, Sides and Items:**
   - Performing the same action on a DIFFERENT body side or a DIFFERENT item (the other leg, the other arm, the next strap, the next finger) is a SEPARATE step.
   - Uninterrupted, consecutive repetitions of the identical action in place (breathing cycles, a continuous run of compressions, repeated stirring) are ONE step.
   - If a repetition sequence is interrupted by any other action, the interruption and the resumed repetitions are SEPARATE steps.
4. **Transcript-Only Timing:** You have no video, only the transcript. Use the timing of the words that FIRST signal a new action (e.g. "now flip it over", "next, grab the...") as the step's start, even if the actual physical motion described likely continues slightly past the narration.
5. **Strict Continuity:**
   - Start time of Step N must equal End time of Step N-1 (No gaps).
   - First step starts exactly at {answer_start}.
   - Last step ends exactly at {answer_end}.
6. **Narration Necessity (Merge Content-Free Segments):** A step MUST correspond to a described concrete action. If a time span contains only filler, greetings, warnings, disclaimers, or purely explanatory/background narration with no concrete action being instructed, it must NOT be treated as an independent step. Merge such spans into the adjacent step whose action they precede or follow.
7. **Silence Handling:** If a sub-span of the answer segment has no transcribed speech (a silent demonstration), do NOT skip it or leave a gap. Attribute it to the step whose narration most plausibly bridges over it (usually the step whose instruction was just given, continuing to be performed silently), so the step timeline still fully covers {answer_start} to {answer_end} with no gaps.

Think through the transcript step by step, then produce output EXACTLY in the defined JSON schema as your final answer."""


def sec_to_mmss(sec: float) -> str:
    sec = max(0, round(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def mmss_to_sec(s: str) -> int:
    m, sec = s.split(":")
    return int(m) * 60 + int(sec)


def format_transcript_block(segments, start_sec, end_sec, pad):
    lo, hi = start_sec - pad, end_sec + pad
    lines = []
    lines.append(f"[{sec_to_mmss(start_sec)}] <-- ANSWER SEGMENT START")
    body = []
    for seg in segments:
        if seg["end"] < lo or seg["start"] > hi:
            continue
        marker = "" if (seg["start"] >= start_sec and seg["end"] <= end_sec) else "  (context, outside answer segment)"
        body.append(f"[{sec_to_mmss(seg['start'])}-{sec_to_mmss(seg['end'])}] {seg['text'].strip()}{marker}")
    if not body:
        body.append("(no transcribed speech in this window -- silent/visual-only content)")
    lines.extend(body)
    lines.append(f"[{sec_to_mmss(end_sec)}] <-- ANSWER SEGMENT END")
    return "\n".join(lines)


def extract_final_json(content: str):
    # strip a leading <think>...</think> block if the parser left it in content
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.MULTILINE).strip()
    # grab the outermost {...}
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object found in: {content[:200]!r}")
    return json.loads(content[start:end + 1])


def call_model(question, answer_start, answer_end, transcript_block, timeout=1800):
    user_prompt = USER_PROMPT_TEMPLATE.format(
        question=question, answer_start=answer_start, answer_end=answer_end,
        pad=CONTEXT_PAD_SEC, transcript_block=transcript_block,
    )
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": int(os.environ.get("MAX_TOKENS", 16000)),
    }
    resp = SESSION.post(VLLM_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def process_sample(sample, transcripts_cache):
    sid = sample["sample_id"]
    out_path = f"{OUT_DIR}/sample_{sid}.json"
    if os.path.exists(out_path):
        return sid, "skip", None

    vid = sample["video_id"]
    if vid not in transcripts_cache:
        tpath = f"{TRANSCRIPT_DIR}/{vid}.json"
        if not os.path.exists(tpath):
            return sid, "error", f"missing transcript {tpath}"
        transcripts_cache[vid] = json.load(open(tpath))["segments"]
    segments = transcripts_cache[vid]

    start_sec = sample["answer_start_second"]
    end_sec = sample["answer_end_second"]
    transcript_block = format_transcript_block(segments, start_sec, end_sec, CONTEXT_PAD_SEC)

    try:
        resp = call_model(sample["question"], sample["answer_start"], sample["answer_end"], transcript_block)
        msg = resp["choices"][0]["message"]
        content = msg.get("content", "") or ""
        reasoning = msg.get("reasoning", "") or ""
        finish_reason = resp["choices"][0].get("finish_reason")

        os.makedirs(RAW_DIR, exist_ok=True)
        with open(f"{RAW_DIR}/sample_{sid}_raw.json", "w") as f:
            json.dump({"sample_id": sid, "reasoning_content": reasoning,
                       "content": content, "finish_reason": finish_reason,
                       "usage": resp.get("usage")}, f, indent=1)

        parsed = extract_final_json(content)
        steps = parsed.get("steps_list", [])

        out = {
            "sample_id": sid,
            "annotator_group": sample["annotator_group"],
            "question": sample["question"],
            "video_id": vid,
            "video_length": sample["video_length"],
            "segment_start": sample["answer_start"],
            "segment_end": sample["answer_end"],
            "steps_list": steps,
        }
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        return sid, "ok", len(steps)
    except Exception as e:
        os.makedirs(f"{OUT_DIR}/errors", exist_ok=True)
        with open(f"{OUT_DIR}/errors/sample_{sid}_error.json", "w") as f:
            json.dump({"sample_id": sid, "error": str(e)}, f, indent=1)
        return sid, "error", str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)

    manifest = json.load(open(MANIFEST_PATH))
    if args.limit:
        manifest = manifest[:args.limit]

    transcripts_cache = {}
    n_ok = n_err = n_skip = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_sample, s, transcripts_cache): s["sample_id"] for s in manifest}
        for i, fut in enumerate(as_completed(futures), 1):
            sid, status, info = fut.result()
            if status == "ok":
                n_ok += 1
                print(f"[{i}/{len(manifest)}] sample {sid}: OK ({info} steps)")
            elif status == "skip":
                n_skip += 1
            else:
                n_err += 1
                print(f"[{i}/{len(manifest)}] sample {sid}: ERROR {info}")

    print(f"done in {time.time()-t0:.0f}s: {n_ok} ok, {n_skip} skipped, {n_err} errors")


if __name__ == "__main__":
    main()
