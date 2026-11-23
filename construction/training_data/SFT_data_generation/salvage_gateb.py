"""
Salvage round-2 Gate B failures.

Two tasks, selected by --task:

  question  (for gateb_good.json — good steps, wrong question):
      Generate a natural user question the video answers, using the clip +
      the existing round-2 steps as context. KEEP the round-2 steps. Only
      the question is replaced.

  full      (for gateb_bad.json — bad steps and wrong question):
      Two stages per sample, both from the clip:
        1. generate a natural question the video answers (clip only)
        2. generate the step timeline for that NEW question, using the
           BYTE-IDENTICAL round-1 step prompt (build_gen_prompt) so the
           step rubric is unchanged.
      Replaces BOTH question and steps.

Salvaged records OVERWRITE gen_round2/step_outputs/sample_{id}.json with
provenance stamps, so the existing `--mode merge-only` rebuilds
train_with_steps.json with the fixes folded in. Back up step_outputs/ first
if you want to preserve the pre-salvage round-2 records.

Files API is used (not inline), so large clips upload fine.

Usage:
    # good-steps: question only, keep steps
    python salvage_gateb.py --task question \\
        --input  SFT_data_generation/gen_round2/gateb_good.json \\
        --clips-dir share/clips \\
        --output-dir SFT_data_generation/gen_round2

    # bad-steps: regenerate question + steps
    python salvage_gateb.py --task full \\
        --input  SFT_data_generation/gen_round2/gateb_bad.json \\
        --clips-dir share/clips \\
        --output-dir SFT_data_generation/gen_round2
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regenerate_steps_round2_batch import (   # noqa: E402
    GEN_SYSTEM_PROMPT, build_gen_prompt, _try_parse_json,
    seconds_to_mmss, upload_and_wait,
)


# --- Question-generation prompt (NEW; does not touch the step rubric) ----- #

QUESTION_SYSTEM_PROMPT = """You are a health & medical video analyst. Your \
job is to read a short health/medical instructional video clip and write \
the question that this clip answers, in the exact style of an instructional \
how-to query.

STYLE RULES (match these exactly):
- Phrase the question as "how to <do the procedure>" — NOT "How do I...", \
NOT "How do you...", NOT "What are...". Use the impersonal how-to form.
- Lowercase start, no leading capital, matching the dataset style.
- Be specific to what is actually demonstrated (the technique, the body \
part, the tool, the condition), not generic.
- No trailing question mark is required, but a trailing "?" is acceptable.
- One question only. Correct health/medical terminology.

Examples of the required style:
  "how to perform ear irrigation for earwax removal"
  "how to apply topical minoxidil to the scalp"
  "how to apply kinesiology tape for sacroiliac joint pain"
  "how to give rescue breaths during cpr"

The question must be answerable BY THE VIDEO — describe what is actually \
demonstrated, not what you imagine.

Output ONLY valid JSON, no markdown: {"question": "..."}"""


def build_question_prompt(clip_end_mmss, steps_context=None):
    base = (
        f"This is a health/medical instructional clip running 00:00 to "
        f"{clip_end_mmss}. Watch it fully (visually and acoustically) and "
        f"write the instructional question it answers, in the required "
        f'"how to ..." style (e.g. "how to apply a wrist splint"). Do NOT '
        f'use "How do I" or "How do you" phrasing.\n'
    )
    if steps_context:
        base += (
            "\nFor reference, the procedure shown has been segmented into "
            "these steps (use them to understand the procedure, but write a "
            'natural "how to" question, not a summary of the steps):\n'
            f"{json.dumps({'steps_list': steps_context}, ensure_ascii=False)}\n"
        )
    base += '\nOutput ONLY: {"question": "how to ..."}'
    return base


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


def safe_delete(client, name):
    try:
        client.files.delete(name=name)
    except Exception:
        pass


def clip_end_of(sample):
    vl = sample.get("video_length")
    a, b = sample.get("answer_start_second"), sample.get("answer_end_second")
    if vl is None and a is not None and b is not None:
        vl = b - a
    return sample.get("clip_duration_mmss") or (
        seconds_to_mmss(vl) if vl else "00:00")


def gen_question(client, model, file_obj, clip_end_mmss, steps_context,
                 max_tokens=1024):
    resp = client.models.generate_content(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=QUESTION_SYSTEM_PROMPT,
            response_mime_type="application/json",
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            safety_settings=SAFETY_SETTINGS,
            max_output_tokens=max_tokens,
        ),
        contents=[types.Content(role="user", parts=[
            types.Part(file_data=types.FileData(
                mime_type="video/mp4", file_uri=file_obj.uri)),
            types.Part(text=build_question_prompt(clip_end_mmss, steps_context)),
        ])],
    )
    raw = resp.text
    if not raw:
        fr = None
        try: fr = resp.candidates[0].finish_reason.name
        except Exception: pass
        raise RuntimeError(f"empty question response; finish_reason={fr}")
    raw_stripped = raw.strip()
    try:
        obj, _ = _try_parse_json(raw_stripped)
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            obj = obj[0]
        q = obj.get("question") if isinstance(obj, dict) else None
    except Exception:
        q = None
    # Last resort: the envelope is malformed but the question itself is a
    # simple string field — pull it directly. (Only the first such match.)
    if not q or not isinstance(q, str):
        import re
        m = re.search(r'"question"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_stripped)
        if m:
            q = m.group(1).encode().decode("unicode_escape")
    if not q or not isinstance(q, str):
        raise RuntimeError(f"no question in: {raw_stripped[:150]}")
    return q.strip()


def gen_steps(client, model, file_obj, question, clip_end_mmss,
              max_tokens=8192):
    # IDENTICAL round-1 step prompt (no regen suffix — fresh generation with
    # the corrected question).
    resp = client.models.generate_content(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=GEN_SYSTEM_PROMPT,
            response_mime_type="application/json",
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            safety_settings=SAFETY_SETTINGS,
            max_output_tokens=max_tokens,
        ),
        contents=[types.Content(role="user", parts=[
            types.Part(file_data=types.FileData(
                mime_type="video/mp4", file_uri=file_obj.uri)),
            types.Part(text=build_gen_prompt(question, clip_end_mmss)),
        ])],
    )
    raw = resp.text
    if not raw:
        fr = None
        try: fr = resp.candidates[0].finish_reason.name
        except Exception: pass
        raise RuntimeError(f"empty steps response; finish_reason={fr}")
    obj, _ = _try_parse_json(raw.strip())
    steps = obj.get("steps_list") if isinstance(obj, dict) else (
        obj if isinstance(obj, list) else None)
    if not isinstance(steps, list) or not steps:
        raise RuntimeError(f"no steps in: {str(obj)[:150]}")
    return steps


def process(sample, task, clips_dir, client, model, per_sample_dir,
            max_retries=2):
    sid = str(sample["sample_id"])
    clip_path = clips_dir / f"{sid}.mp4"
    if not clip_path.exists():
        return "FAILED", {"sample_id": sid, "video_id": sample.get("video_id"),
                          "error_type": "clip_missing", "message": str(clip_path)}
    clip_end = clip_end_of(sample)

    try:
        file_obj = upload_and_wait(client, clip_path)
    except Exception as exc:
        return "FAILED", {"sample_id": sid, "video_id": sample.get("video_id"),
                          "error_type": "upload_failed", "message": str(exc)[:300]}

    try:
        for attempt in range(max_retries + 1):
            try:
                if task == "question":
                    new_q = gen_question(client, model, file_obj, clip_end,
                                         sample.get("steps_list", []))
                    rec = dict(sample)
                    rec["question_original_pre_gateb"] = sample.get("question")
                    rec["question"] = new_q
                    rec["question_source"] = "round2_gateB_question_rewrite"
                    # steps unchanged
                else:  # full
                    new_q = gen_question(client, model, file_obj, clip_end, None)
                    new_steps = gen_steps(client, model, file_obj, new_q,
                                          clip_end)
                    rec = dict(sample)
                    rec["question_original_pre_gateb"] = sample.get("question")
                    rec["question"] = new_q
                    rec["steps_list"] = new_steps
                    rec["question_source"] = "round2_gateB_full_regen"
                # strip the helper score fields the split script added
                rec.pop("_round1_timeline_score", None)
                rec.pop("_round1_caption_score", None)
                out = per_sample_dir / f"sample_{sid}.json"
                out.write_text(json.dumps(rec, indent=2, ensure_ascii=False),
                               encoding="utf-8")
                log(f"sample {sid}: OK [{task}] q='{new_q[:55]}' "
                    f"steps={len(rec['steps_list'])}")
                return "SUCCESS", None
            except Exception as exc:
                msg = str(exc).lower()
                transient = any(m in msg for m in
                                ("429", "503", "500", "timeout", "deadline",
                                 "unavailable", "resource_exhausted"))
                if attempt < max_retries and transient:
                    time.sleep(10 * (2 ** attempt)); continue
                etype = ("no_text" if "empty" in msg else
                         "empty_steps" if "no steps" in msg else
                         "no_question" if "no question" in msg else "exception")
                return "FAILED", {"sample_id": sid,
                                  "video_id": sample.get("video_id"),
                                  "error_type": etype, "message": str(exc)[:300]}
    finally:
        safe_delete(client, file_obj.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["question", "full"])
    ap.add_argument("--input", required=True, help="gateb_good.json or gateb_bad.json")
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--output-dir", required=True, help="gen_round2 dir")
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    clips_dir = Path(args.clips_dir)
    out_dir = Path(args.output_dir)
    per_sample_dir = out_dir / "step_outputs"
    salvage_failed = out_dir / f"salvage_failed_{args.task}.json"
    per_sample_dir.mkdir(parents=True, exist_ok=True)

    samples = json.loads(Path(args.input).read_text(encoding="utf-8"))
    log(f"salvage task={args.task}: {len(samples)} samples; model={args.model}")
    if not samples:
        log("nothing to salvage."); return

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not set.")
    client = genai.Client(api_key=api_key)

    failed, n_ok = [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(process, s, args.task, clips_dir, client,
                          args.model, per_sample_dir): s for s in samples}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                status, fail = fut.result()
            except Exception as exc:
                traceback.print_exc()
                status, fail = "FAILED", {"sample_id": str(s["sample_id"]),
                                          "error_type": "exception",
                                          "message": str(exc)[:300]}
            if status == "SUCCESS":
                n_ok += 1
            else:
                failed.append(fail)
                log(f"sample {fail['sample_id']}: FAILED [{fail['error_type']}] "
                    f"{fail['message'][:80]}")

    salvage_failed.write_text(json.dumps(failed, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    log("=" * 56)
    log(f"salvage [{args.task}] done: ok={n_ok} failed={len(failed)} "
        f"(failed log: {salvage_failed})")
    log("Next: re-run merge-only to rebuild train_with_steps.json, then judge.")
    log("=" * 56)


if __name__ == "__main__":
    main()