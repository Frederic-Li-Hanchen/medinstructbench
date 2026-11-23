"""
Step-timeline generation for HealthVidQA (round-2, SYNCHRONOUS Files-API
edition).

The normal, non-batch generator: for each sample it uploads the LOCAL clip
to the Gemini Files API and asks Gemini Pro for a clip-local step timeline.
Use this when the batch path or the inline path won't do — most notably for
clips larger than the ~20 MB inline limit, which the Files API handles
fine at full resolution.

Pipeline position: same regenerate input as the round-2 batch script. By
default it processes every input sample that has no per-sample output yet
(skipping the ~6,000 already generated), so pointed at the regenerate
folder it naturally retries only the stragglers. Restrict with
--sample-ids.

PROMPT PARITY: GEN_SYSTEM_PROMPT, build_gen_prompt(), build_regen_suffix(),
and _try_parse_json() are IMPORTED from regenerate_steps_round2_batch.py —
the rubric and reference block are byte-for-byte identical to the batch
run. Output records use the same schema and land in
<output-dir>/step_outputs/, so --merge-only folds them in.

Outputs:
    step_outputs/sample_{id}.json  : per-sample cache (same schema).
    train_with_steps.json          : merged successes (via --merge-only).
    generation_log.json
    failed_samples.json            : updated in place.

Usage:
    # retry every input sample lacking an output (the stragglers):
    python generate_steps_round2_sync.py \\
        --input  SFT_data_generation/judge_round1/regenerate \\
        --clips-dir share/clips \\
        --output-dir SFT_data_generation/gen_round2

    # just one sample:
    python generate_steps_round2_sync.py --input ... --clips-dir ... \\
        --output-dir ... --sample-ids 14568

    # rebuild the merged file only:
    python generate_steps_round2_sync.py --input ... --clips-dir ... \\
        --output-dir ... --merge-only
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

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
    upload_and_wait,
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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_delete(client, file_name):
    try:
        client.files.delete(name=file_name)
    except Exception:
        pass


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


def call_generate(client, model, file_obj, sample, show_previous,
                  max_output_tokens):
    """One synchronous generate_content against an uploaded file.
    Returns parsed steps_list or raises."""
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

    resp = client.models.generate_content(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=GEN_SYSTEM_PROMPT,
            response_mime_type="application/json",
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            safety_settings=SAFETY_SETTINGS,
            max_output_tokens=max_output_tokens,
        ),
        contents=[types.Content(role="user", parts=[
            types.Part(file_data=types.FileData(
                mime_type="video/mp4", file_uri=file_obj.uri)),
            types.Part(text=user_prompt),
        ])],
    )

    raw = resp.text
    if not raw:
        fr = None
        try:
            fr = resp.candidates[0].finish_reason.name
        except Exception:
            pass
        pf = getattr(resp, "prompt_feedback", None)
        raise RuntimeError(f"empty response; finish_reason={fr}; "
                           f"prompt_feedback={pf}")

    obj, repaired = _try_parse_json(raw.strip())
    if repaired:
        log(f"   sample {sample.get('sample_id')}: JSON repaired")
    steps = obj.get("steps_list") if isinstance(obj, dict) else (
        obj if isinstance(obj, list) else None)
    if not isinstance(steps, list) or not steps:
        raise RuntimeError(f"no steps in: {str(obj)[:200]}")
    return steps


def process_sample(sample, clips_dir, client, model, per_sample_dir,
                   show_previous, max_output_tokens, max_retries=3):
    sid = str(sample["sample_id"])
    out_path = per_sample_dir / f"sample_{sid}.json"
    if out_path.exists():
        return "SKIPPED_CACHE", None

    clip_path = clips_dir / f"{sid}.mp4"
    if not clip_path.exists():
        return "FAILED", {"sample_id": sid, "video_id": sample.get("video_id"),
                          "error_type": "clip_missing",
                          "message": str(clip_path)}

    size_mb = clip_path.stat().st_size / 1e6
    log(f"sample {sid}: uploading {size_mb:.1f} MB clip to Files API...")
    try:
        file_obj = upload_and_wait(client, clip_path)
    except Exception as exc:
        return "FAILED", {"sample_id": sid, "video_id": sample.get("video_id"),
                          "error_type": "upload_failed",
                          "message": str(exc)[:400]}

    try:
        last = None
        for attempt in range(max_retries + 1):
            try:
                steps = call_generate(client, model, file_obj, sample,
                                      show_previous, max_output_tokens)
                record = build_record(sample, steps)
                out_path.write_text(
                    json.dumps(record, indent=2, ensure_ascii=False),
                    encoding="utf-8")
                log(f"sample {sid}: OK — {len(steps)} steps "
                    f"({steps[0].get('step_caption_start')} -> "
                    f"{steps[-1].get('step_caption_end')})")
                return "SUCCESS", None
            except Exception as exc:
                last = exc
                msg = str(exc).lower()
                transient = any(m in msg for m in
                                ("429", "503", "500", "timeout", "deadline",
                                 "unavailable", "resource_exhausted"))
                if attempt < max_retries and transient:
                    wait = 10 * (2 ** attempt)
                    log(f"sample {sid}: transient ({str(exc)[:50]}), "
                        f"retry in {wait}s")
                    time.sleep(wait)
                    continue
                # classify the terminal error
                etype = "no_text" if "empty response" in msg else (
                    "empty_steps" if "no steps" in msg else "exception")
                return "FAILED", {"sample_id": sid,
                                  "video_id": sample.get("video_id"),
                                  "error_type": etype,
                                  "message": str(exc)[:400]}
        return "FAILED", {"sample_id": sid, "video_id": sample.get("video_id"),
                          "error_type": "exception", "message": str(last)[:400]}
    finally:
        safe_delete(client, file_obj.name)


def merge_outputs(per_sample_dir, train_path, gen_log_path):
    log("merging per-sample files...")
    files = sorted(per_sample_dir.glob("sample_*.json"),
                   key=lambda p: str(p.stem.split("_", 1)[1]))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train_path.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                          encoding="utf-8")
    gen_log_path.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    n = len(records)
    avg = sum(len(r.get("steps_list", [])) for r in records) / max(1, n)
    log(f"merged {n} records (mean {avg:.2f} steps) -> {train_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--show-previous", action="store_true", default=True)
    ap.add_argument("--no-show-previous", dest="show_previous",
                    action="store_false")
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=2,
                    help="Parallel workers. Stragglers are few; keep low.")
    ap.add_argument("--sample-ids", default=None,
                    help="Comma-separated sample_ids to (re)generate. Default: "
                         "every input sample with no output yet.")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    clips_dir = Path(args.clips_dir)
    output_dir = Path(args.output_dir)
    per_sample_dir = output_dir / "step_outputs"
    train_path = output_dir / "train_with_steps.json"
    gen_log_path = output_dir / "generation_log.json"
    failed_path = output_dir / "failed_samples.json"
    per_sample_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        merge_outputs(per_sample_dir, train_path, gen_log_path)
        return

    samples = load_input_samples(args.input)
    by_id = {str(s["sample_id"]): s for s in samples}

    if args.sample_ids:
        ids = [x.strip() for x in args.sample_ids.split(",") if x.strip()]
        todo = [by_id[i] for i in ids if i in by_id]
    else:
        todo = [s for s in samples
                if not (per_sample_dir / f"sample_{s['sample_id']}.json").exists()]

    log(f"sync generate: {len(todo)} sample(s) to process; model={args.model}")
    if not todo:
        log("nothing to do (all have outputs).")
        return

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not set.")
    client = genai.Client(api_key=api_key)

    if failed_path.exists():
        failed_by_id = {str(r["sample_id"]): r
                        for r in json.loads(failed_path.read_text("utf-8"))}
    else:
        failed_by_id = {}

    def flush_failed():
        tmp = failed_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(list(failed_by_id.values()), indent=2,
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(failed_path)

    n_ok = n_fail = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(process_sample, s, clips_dir, client, args.model,
                          per_sample_dir, args.show_previous,
                          args.max_output_tokens): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            sid = str(s["sample_id"])
            try:
                status, fail = fut.result()
            except Exception as exc:
                traceback.print_exc()
                status, fail = "FAILED", {"sample_id": sid,
                                          "video_id": s.get("video_id"),
                                          "error_type": "exception",
                                          "message": str(exc)[:400]}
            if status == "SUCCESS":
                n_ok += 1
                failed_by_id.pop(sid, None)
            elif status == "FAILED":
                n_fail += 1
                failed_by_id[sid] = fail
                log(f"sample {sid}: FAILED [{fail['error_type']}] "
                    f"{fail['message'][:90]}")
            flush_failed()

    log("=" * 56)
    log(f"sync generate done: recovered={n_ok} failed={n_fail} "
        f"remaining_in_log={len(failed_by_id)}")
    log("Run --merge-only (here or in the batch script) to fold recovered "
        "samples into train_with_steps.json.")
    log("=" * 56)


if __name__ == "__main__":
    main()