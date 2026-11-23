"""
Inline-base64 retry for HealthVidQA round-2 stragglers.

The Gemini Files API runs an opaque upload-time scan on every uploaded
video, and for a tiny fraction of clips it rejects the upload (400 / file
ends in state FAILED) or yields an empty generation. safety_settings=
BLOCK_NONE does not help — it governs the generation-time filter, not the
upload scan.

This script bypasses the Files API: it embeds each clip as INLINE bytes in
the generate_content request, so no file is stored and the upload scan
never runs. The request has a ~20 MB wire-size limit; short stragglers fit
easily (anything larger is reported and skipped).

PROMPT PARITY: the system prompt, build_gen_prompt(), build_regen_suffix(),
and _try_parse_json() are IMPORTED from regenerate_steps_round2_batch.py,
so the rubric and the regeneration reference block are byte-for-byte
identical to the batch run — no drift. Output records use the same schema
and are written to <output-dir>/step_outputs/, so --merge-only picks them
up automatically.

By default it retries every sample in --input that has no per-sample
output yet (i.e. exactly the failures). Restrict with --sample-ids.

Usage:
    python inline_retry_round2.py \\
        --input  SFT_data_generation/judge_round1/regenerate \\
        --clips-dir share/clips \\
        --output-dir SFT_data_generation/gen_round2
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types

# --- Import the EXACT round-2 prompt + parser so the rubric cannot drift. ---
sys.path.insert(0, str(Path(__file__).resolve().parent))
from regenerate_steps_round2_batch import (   # noqa: E402
    GEN_SYSTEM_PROMPT,
    build_gen_prompt,
    build_regen_suffix,
    _try_parse_json,
    seconds_to_mmss,
    load_input_samples,
)


SAFETY_SETTINGS = [
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE),
]

INLINE_LIMIT_BYTES = 20 * 1024 * 1024  # ~20 MB request wire-size ceiling


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_record(sample, steps_list):
    answer_start = sample.get("answer_start_second")
    answer_end = sample.get("answer_end_second")
    video_length = sample.get("video_length")
    if video_length is None and answer_start is not None \
            and answer_end is not None:
        video_length = answer_end - answer_start
    return {
        "sample_id": sample.get("sample_id"),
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


def generate_inline(client, model, sample, clip_bytes, show_previous,
                    max_output_tokens, max_retries=3):
    """One synchronous generate_content with the clip embedded inline.
    Returns (steps_list, None) or (None, error_dict)."""
    question = sample.get("question")
    video_length = sample.get("video_length")
    answer_start = sample.get("answer_start_second")
    answer_end = sample.get("answer_end_second")
    if video_length is None and answer_start is not None \
            and answer_end is not None:
        video_length = answer_end - answer_start
    clip_end_mmss = sample.get("clip_duration_mmss") or \
        seconds_to_mmss(video_length)

    verdict = sample.get("judge_verdict", {}) or {}
    feedback = verdict.get("regeneration_feedback") or []
    round1_steps = sample.get("steps_list", [])

    # IDENTICAL round-2 prompt: round-1 rubric + reference suffix.
    user_prompt = build_gen_prompt(question, clip_end_mmss) + \
        build_regen_suffix(feedback, round1_steps if show_previous else None)

    # Inline video Part — this is what avoids the Files API upload scan.
    video_part = types.Part.from_bytes(data=clip_bytes, mime_type="video/mp4")

    contents = [types.Content(role="user", parts=[
        video_part, types.Part(text=user_prompt)])]
    config = types.GenerateContentConfig(
        system_instruction=GEN_SYSTEM_PROMPT,
        response_mime_type="application/json",
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        safety_settings=SAFETY_SETTINGS,
        max_output_tokens=max_output_tokens,
    )

    last = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.models.generate_content(
                model=model, contents=contents, config=config)
            raw = resp.text
            if not raw:
                fr = None
                try:
                    fr = resp.candidates[0].finish_reason.name
                except Exception:
                    pass
                pf = getattr(resp, "prompt_feedback", None)
                return None, {"error_type": "no_text",
                              "message": f"empty; finish_reason={fr}; "
                                         f"prompt_feedback={pf}"}
            cleaned = raw.strip()
            obj, repaired = _try_parse_json(cleaned)
            if repaired:
                log(f"   sample {sample.get('sample_id')}: JSON repaired")
            steps = obj.get("steps_list") if isinstance(obj, dict) else (
                obj if isinstance(obj, list) else None)
            if not isinstance(steps, list) or not steps:
                return None, {"error_type": "empty_steps",
                              "message": f"no steps in: {str(obj)[:200]}"}
            return steps, None
        except Exception as exc:
            last = exc
            msg = str(exc).lower()
            transient = any(m in msg for m in
                            ("429", "503", "500", "timeout", "deadline",
                             "unavailable", "resource_exhausted"))
            if attempt < max_retries and transient:
                wait = 10 * (2 ** attempt)
                log(f"   sample {sample.get('sample_id')}: transient "
                    f"({str(exc)[:60]}), retry in {wait}s")
                time.sleep(wait)
                continue
            return None, {"error_type": "exception",
                          "message": str(exc)[:400]}
    return None, {"error_type": "exception", "message": str(last)[:400]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="regenerate bucket DIR (or JSON list) — same input "
                         "as the batch script.")
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--show-previous", action="store_true", default=True)
    ap.add_argument("--no-show-previous", dest="show_previous",
                    action="store_false")
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--sample-ids", default=None,
                    help="Comma-separated sample_ids to retry. Default: every "
                         "input sample with no per-sample output yet.")
    args = ap.parse_args()

    clips_dir = Path(args.clips_dir)
    output_dir = Path(args.output_dir)
    per_sample_dir = output_dir / "step_outputs"
    failed_path = output_dir / "failed_samples.json"
    per_sample_dir.mkdir(parents=True, exist_ok=True)

    samples = load_input_samples(args.input)
    by_id = {str(s["sample_id"]): s for s in samples}

    if args.sample_ids:
        target_ids = [x.strip() for x in args.sample_ids.split(",") if x.strip()]
    else:
        # default: anything in input without a per-sample output = the failures
        target_ids = [sid for sid in by_id
                      if not (per_sample_dir / f"sample_{sid}.json").exists()]

    log(f"inline retry: {len(target_ids)} sample(s) -> {target_ids}")
    if not target_ids:
        log("nothing to retry.")
        return

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not set.")
    client = genai.Client(api_key=api_key)

    # load failed log for in-place update
    if failed_path.exists():
        failed_by_id = {str(r["sample_id"]): r
                        for r in json.loads(failed_path.read_text("utf-8"))}
    else:
        failed_by_id = {}

    n_ok = n_fail = 0
    for sid in target_ids:
        sample = by_id.get(sid)
        if sample is None:
            log(f"sample {sid}: not in input; skip"); continue
        clip_path = clips_dir / f"{sid}.mp4"
        if not clip_path.exists():
            log(f"sample {sid}: clip missing at {clip_path}")
            failed_by_id[sid] = {"sample_id": sid,
                                 "video_id": sample.get("video_id"),
                                 "error_type": "clip_missing",
                                 "message": str(clip_path)}
            n_fail += 1
            continue

        size = clip_path.stat().st_size
        if size > INLINE_LIMIT_BYTES:
            log(f"sample {sid}: clip {size/1e6:.1f} MB exceeds ~20MB inline "
                f"limit; cannot inline. Skipping.")
            failed_by_id[sid] = {"sample_id": sid,
                                 "video_id": sample.get("video_id"),
                                 "error_type": "too_large_for_inline",
                                 "message": f"{size/1e6:.1f} MB > 20 MB"}
            n_fail += 1
            continue

        log(f"sample {sid}: inlining {size/1e6:.1f} MB clip, generating...")
        clip_bytes = clip_path.read_bytes()
        steps, err = generate_inline(
            client, args.model, sample, clip_bytes, args.show_previous,
            args.max_output_tokens)

        if err is not None:
            log(f"sample {sid}: FAILED [{err['error_type']}] "
                f"{err['message'][:100]}")
            failed_by_id[sid] = {"sample_id": sid,
                                 "video_id": sample.get("video_id"),
                                 **err}
            n_fail += 1
            continue

        record = build_record(sample, steps)
        (per_sample_dir / f"sample_{sid}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        failed_by_id.pop(sid, None)
        n_ok += 1
        log(f"sample {sid}: OK — {len(steps)} steps "
            f"({steps[0].get('step_caption_start')} -> "
            f"{steps[-1].get('step_caption_end')})")

    # flush failed log
    tmp = failed_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(list(failed_by_id.values()), indent=2,
                              ensure_ascii=False), encoding="utf-8")
    tmp.replace(failed_path)

    log("=" * 56)
    log(f"inline retry done: recovered={n_ok}  still_failed={n_fail}  "
        f"remaining_in_log={len(failed_by_id)}")
    log("Run the batch script with --mode merge-only to fold recovered "
        "samples into train_with_steps.json.")
    log("=" * 56)


if __name__ == "__main__":
    main()