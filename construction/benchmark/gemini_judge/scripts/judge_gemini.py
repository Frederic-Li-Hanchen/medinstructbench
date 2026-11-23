"""
LLM-as-a-judge with Gemini 3.1 Pro (`gemini-3.1-pro-preview`).

Reviews the Opus fusion output (opus_fusion/runs/fusion: boundaries +
captions) against rubric.py - the same 5 rubrics the human reviewers
use. aggregate.py checks each answer, calculates the 2 / 1 / 0 ratings from its
problems and turns them into decisions by fixed rules.
One-step samples (no interior boundary) are not judged: they are dropped from
the benchmark.

Input - the evidence differs from the fusion's on purpose:
  * the segment WITH AUDIO as a video, cut exactly at the segment start and
    end (from the 2 fps candidates/segment_clips, which carry 1 s of padding on
    each side; re-encoded once with ffmpeg, under
    work/gemini_judge/clips_seg/). Opus fused
    from frames at 1 fps + the WhisperX transcript and never heard the audio;
    Gemini hears it, which is what the onset rule (a step starts when first
    spoken) needs.
  * SEGMENT TIME: the video starts at 00:00, so the steps are given, and the
    judge answers, in the same time base as Gemini's own video timestamps -
    no overlay on the frames (it could hide on-screen instruction text) and
    no offset arithmetic by the model. to_full() converts the judge's times
    back to full-video times (+ segment start) for the human sheets.
  * no transcript: the judge hears the audio
    itself, and ASR errors are not shared with the fusion.
  * the question, the segment, the steps (times + captions), the interior
    boundaries.
Blind: no candidates, sources, human annotations, Opus reasoning or rejection
reasons - only what a human verifier also sees.

Model settings
  * thinking_level high, include_thoughts (thought summaries stored per sample
    for human reviewers)
  * structured output: responseMimeType application/json + responseJsonSchema
  * temperature left at its default (Google recommends 1.0 for Gemini 3)
  * video sampled at --fps (default 1, as Opus saw it; the clips hold 2);
    --media-resolution low|medium|high (default: the API's)
  * Batch API (50%): request JSONL with the clip inline (base64; clips are
    <= 5.2 MB), split into input files <= MAX_CHUNK_BYTES (API limit 2 GB).
    A job that stays pending/running for 48 h expires without results.

Commands (only test / submit / poll / fetch call the API):
  clips    [selection]              cut the segment clips (build also cuts missing ones)
  render   --ids 9,357              write the exact prompt to gemini_judge/render/
  estimate [selection]              projected tokens and cost - no API call
  test     --run NAME --ids 9      judge a few samples live, same request as the batch
  build    --run NAME [selection]   request JSONL chunks
  submit / poll / fetch --run NAME
Selection: --ids 1,2 | --ids-file F [--refill] | --pilot-per-tier N; default all
multi-step samples. --refill replaces ids that are not judgeable (one-step,
failed fusion) with random samples of the same tier, so a pilot keeps its size.

Credentials: GEMINI_API_KEY in the environment
Requires google-genai (tested with 2.12.1).
"""

import argparse
import base64
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent              # gemini_judge/scripts
OUT = HERE.parent                                   # gemini_judge
B = OUT.parent                                      # benchmark/ root
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(B / "common"))
import rubric as R        # noqa: E402
import media as J            # noqa: E402  (mmss, clip_path, CLIP_PAD)

mmss = J.mmss
MMSS = re.compile(r"\b(\d{1,3}):([0-5]\d)\b")

FUSION_RUN = B / "opus_fusion/runs" / os.environ.get("JUDGE_FUSION_RUN", "fusion")   # or a re-fusion run
MANIFESTS = [B / "set_A/manifest.json", B / "set_BCD/manifest.json"]
BENCH = B / "data/samples.json"         # video_id, video_url
RUNS = OUT / "runs"

MODEL = "gemini-3.1-pro-preview"
THINKING_LEVEL = "HIGH"
MAX_OUTPUT_TOKENS = 32768    # thinking + the JSON answer
FPS = 1.0
MEDIA_RESOLUTIONS = {"low": "MEDIA_RESOLUTION_LOW", "medium": "MEDIA_RESOLUTION_MEDIUM",
                     "high": "MEDIA_RESOLUTION_HIGH"}
MAX_CHUNK_BYTES = 1500 * 1024 * 1024    # Batch API input file limit is 2 GB

# Batch API prices for gemini-3.1-pro-preview, prompts <= 200k tokens (50% of $2 / $12 per MTok);
# output includes thinking
PRICE_IN, PRICE_OUT = 1.0, 6.0
# approximate video tokens (Gemini video docs): per frame at low resolution / otherwise, audio per second
TOK_FRAME = {"low": 66, "medium": 258, "high": 258, "default": 258}
TOK_AUDIO_SEC = 32

SEG_DIR = Path("work/gemini_judge/clips_seg")     # segment clips, cut exactly


# ---------------------------------------------------------------------------
# prompt
# ---------------------------------------------------------------------------
def system_prompt():
    return f"""You are reviewing step annotations for a benchmark of medical instructional videos.

Each sample consists of a question, the segment of a video selected as its answer, and a proposed division of that segment into consecutive steps, each with a one-sentence caption. The steps and captions were produced by automatic models. Your job is to check the sample against the rubrics below, by their rules and definitions, and to list its problems. Human reviewers will later apply the same rubrics to the same samples.

You receive the segment as a video with its audio, cut exactly at the segment start and end. Watch and listen to the whole segment, and base every judgment on what it shows and says. Times are positions in this video, written MM:SS from 00:00 at the segment start.

Both kinds of mistake are costly: passing a sample with a real error lets it into the benchmark, and flagging a sound sample spends a human annotator's time on it for nothing.

{R.render_rules(2)}

## The checks

{R.render_cards(3)}

{R.render_answer_md(2)}"""


USER_TEMPLATE = """**Question the video answers:** "{question}"
**Answer segment:** the video above, 00:00 to {seg_end}.

**Proposed steps** (they tile the segment):
{step_block}

**Interior boundaries:**
{boundary_block}

Judge this sample: first the demonstration check; unless it skips them, then the 5 rubrics one by one, in order, each with its problems (steps are numbered 1 to {n_steps}, boundaries 1 to {n_boundaries}). In `note`, give one or two sentences on the main problems, or on why the rubrics were skipped."""


def step_block(steps, lo):
    return "\n".join(f"{i}. {mmss(s['step_start'] - lo)}-{mmss(s['step_end'] - lo)}  \"{s['step_caption']}\""
                     for i, s in enumerate(steps, 1))


def boundary_block(steps, lo):
    return "\n".join(f"- boundary {i} at {mmss(s['step_end'] - lo)} (between step {i} and step {i + 1})"
                     for i, s in enumerate(steps[:-1], 1))


def to_full(text, lo):
    """Rewrite every MM:SS in the judge's text from segment time to full-video time."""
    return MMSS.sub(lambda m: mmss(int(m.group(1)) * 60 + int(m.group(2)) + lo), text or "")


# ---------------------------------------------------------------------------
# samples
# ---------------------------------------------------------------------------
_S = {}


def use_fusion_of(run_dir):
    """Read the steps that this judge run was built from (default: the first fusion run)."""
    global FUSION_RUN
    cfg = json.load(open(run_dir / "config.json")) if (run_dir / "config.json").exists() else {}
    FUSION_RUN = Path(cfg.get("fusion_run") or B / "opus_fusion/runs/fusion")


def load_samples():
    """All samples of the fusion run: sid -> {sample_id, tier, question, video_id, video_url,
    lo, hi, steps, judgeable, why_not}."""
    if _S:
        return _S
    man = {str(s["sample_id"]): s for p in MANIFESTS for s in json.load(open(p))}
    bench = json.load(open(BENCH))
    for p in (FUSION_RUN / "results").glob("sample_*.json"):
        r = json.load(open(p))
        sid = str(r["sample_id"])
        steps = r.get("steps") or []
        why = ("fusion_" + r["status"] if r["status"] != "succeeded"
               else "one_step" if len(steps) < 2 else "")
        m = man[sid]
        _S[sid] = {"sample_id": int(sid), "tier": r["tier"], "question": m["question"],
                   "video_id": bench[sid]["video_id"], "video_url": bench[sid]["video_url"],
                   "lo": m["answer_start_second"], "hi": m["answer_end_second"],
                   "steps": steps, "judgeable": not why, "why_not": why}
    return _S


def select(args):
    S = load_samples()
    ok = sorted((k for k, v in S.items() if v["judgeable"]), key=int)
    if args.ids:
        want = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.ids_file:
        want = [x for x in Path(args.ids_file).read_text().replace(",", "\n").split() if x]
    elif args.pilot_per_tier:
        rng = random.Random(args.seed)
        want = []
        for tier in "ABCD":
            pool = [k for k in ok if S[k]["tier"] == tier]
            want += rng.sample(pool, min(args.pilot_per_tier, len(pool)))
    else:
        want = ok
    unknown = [k for k in want if k not in S]
    if unknown:
        raise SystemExit(f"not in {FUSION_RUN.name}: {unknown[:10]}")
    dropped = [k for k in want if not S[k]["judgeable"]]
    want = [k for k in want if S[k]["judgeable"]]
    if dropped:
        print(f"not judged ({len(dropped)}): " + ", ".join(f"{k} ({S[k]['why_not']}, tier {S[k]['tier']})"
                                                          for k in dropped))
        if getattr(args, "refill", False):
            rng = random.Random(args.seed)
            for k in dropped:
                pool = [x for x in ok if S[x]["tier"] == S[k]["tier"] and x not in want]
                new = rng.choice(pool)
                want.append(new)
                print(f"  refill: {k} -> {new} (tier {S[k]['tier']})")
    return sorted(set(want), key=int)


# ---------------------------------------------------------------------------
# segment clip
# ---------------------------------------------------------------------------
def seg_clip(s):
    """The segment cut exactly from its padded clip (which starts at max(0, lo - CLIP_PAD)); made once.
    Re-encoded, so the cut is frame-accurate and 00:00 of the video is the segment start."""
    out = SEG_DIR / f"sample_{s['sample_id']}.mp4"
    if out.exists():
        return out
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    src = J.clip_path({"sample_id": s["sample_id"], "tier": s["tier"]})
    skip = s["lo"] - max(0.0, s["lo"] - J.CLIP_PAD)
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-ss", f"{skip:g}", "-i", str(src),
                    "-t", f"{s['hi'] - s['lo']:g}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-threads", "2",
                    "-movflags", "+faststart", str(tmp)], check=True, timeout=600)
    tmp.rename(out)
    return out


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


# ---------------------------------------------------------------------------
# request
# ---------------------------------------------------------------------------
def build_request(s, fps=FPS, media_resolution="default"):
    """One GenerateContentRequest (REST field names), as used in the batch JSONL."""
    clip = seg_clip(s)
    steps, lo = s["steps"], s["lo"]
    text = USER_TEMPLATE.format(
        question=s["question"], seg_end=mmss(s["hi"] - lo),
        step_block=step_block(steps, lo), boundary_block=boundary_block(steps, lo),
        n_steps=len(steps), n_boundaries=len(steps) - 1)
    gen = {
        "responseMimeType": "application/json",
        "responseJsonSchema": R.output_schema(),
        "maxOutputTokens": MAX_OUTPUT_TOKENS,
        "thinkingConfig": {"thinkingLevel": THINKING_LEVEL, "includeThoughts": True},
    }
    if media_resolution != "default":
        gen["mediaResolution"] = MEDIA_RESOLUTIONS[media_resolution]
    req = {
        "systemInstruction": {"parts": [{"text": system_prompt()}]},
        "contents": [{"role": "user", "parts": [            # video first, then the text
            {"inlineData": {"mimeType": "video/mp4", "data": base64.b64encode(clip.read_bytes()).decode()},
             "videoMetadata": {"fps": fps}},
            {"text": text}]}],
        "generationConfig": gen,
    }
    meta = {"tier": s["tier"], "lo": s["lo"], "hi": s["hi"], "n_steps": len(steps),
            "clip": str(clip), "clip_bytes": clip.stat().st_size}       # judge times + lo = full-video times
    return req, meta


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
def save_result(run_dir, sid, response=None, error=None, meta=None):
    """`response` is a GenerateContentResponse as a REST dict (batch line or test call)."""
    res = {"sample_id": int(sid), "status": "succeeded", "meta": meta or {}}
    if error is not None:
        res.update(status="error", error=error)
    elif response is not None:
        cand = (response.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        res.update(model=response.get("modelVersion"), finish_reason=cand.get("finishReason"),
                   usage=response.get("usageMetadata"),
                   prompt_feedback=response.get("promptFeedback"),
                   thinking_summary="\n".join(p.get("text", "") for p in parts if p.get("thought")),
                   raw_text=text)
        if not cand:
            res["status"] = "blocked"
        elif cand.get("finishReason") == "MAX_TOKENS":
            res["status"] = "max_tokens"
        elif cand.get("finishReason") not in ("STOP", None):
            res["status"] = "finish_" + str(cand.get("finishReason")).lower()
        else:
            try:
                res["judgment"] = json.loads(text)
            except Exception as e:
                res.update(status="parse_error", error=f"{type(e).__name__}: {e}")
    d = run_dir / "results"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / f"sample_{sid}.json", "w"), indent=1, ensure_ascii=False)
    return res["status"]


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def _client():
    from google import genai
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("set GEMINI_API_KEY (export GEMINI_API_KEY=...)")
    return genai.Client(api_key=key)


def _map(fn, items, workers):
    """Bounded parallel map (12-core host); yields (item, result or exception)."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, x): x for x in items}
        for fut in as_completed(futs):
            try:
                yield futs[fut], fut.result()
            except Exception as e:
                yield futs[fut], e


def cmd_clips(a):
    S = load_samples()
    ids = select(a)
    n_err = 0
    for k, (sid, r) in enumerate(_map(lambda x: seg_clip(S[x]), ids, a.workers), 1):
        if isinstance(r, Exception):
            n_err += 1
            print(f"  sample {sid}: ERROR {type(r).__name__}: {str(r)[:150]}")
        if k % 200 == 0:
            print(f"  {k}/{len(ids)}", flush=True)
    print(f"{len(ids) - n_err} segment clips in {SEG_DIR}, {n_err} errors")


def cmd_render(a):
    S = load_samples()
    d = OUT / "render"
    d.mkdir(parents=True, exist_ok=True)
    (d / "system_prompt.md").write_text(system_prompt())
    (d / "output_schema.json").write_text(json.dumps(R.output_schema(), indent=1))
    for sid in select(a):
        s = S[sid]
        req, meta = build_request(s, a.fps, a.media_resolution)
        dur = duration(meta["clip"])
        shown = json.loads(json.dumps(req))
        shown["systemInstruction"] = "<see system_prompt.md>"
        shown["contents"][0]["parts"][0]["inlineData"]["data"] = f"<{meta['clip_bytes']} bytes: {meta['clip']}>"
        shown["generationConfig"]["responseJsonSchema"] = "<see output_schema.json>"
        (d / f"sample_{sid}.md").write_text(
            f"# Sample {sid} (tier {s['tier']}) - what the judge receives\n\n"
            f"Video: `{meta['clip']}`, {dur:.2f} s = segment {mmss(s['lo'])}-{mmss(s['hi'])} of the full "
            f"video ({s['hi'] - s['lo']} s; 00:00 here = {mmss(s['lo'])}), sampled at {a.fps:g} fps.\n\n"
            f"## User text (after the video)\n\n{req['contents'][0]['parts'][1]['text']}\n\n"
            f"## Request (video, system prompt and schema elided)\n\n```json\n{json.dumps(shown, indent=1)}\n```\n")
        print(f"sample {sid}: {s['tier']}, {len(s['steps'])} steps -> {d}/sample_{sid}.md")
    print(f"system prompt -> {d}/system_prompt.md")


def cmd_estimate(a):
    S = load_samples()
    ids = select(a)
    per_sec = a.fps * TOK_FRAME[a.media_resolution] + TOK_AUDIO_SEC
    secs = sum(S[k]["hi"] - S[k]["lo"] for k in ids)
    tin = secs * per_sec + len(ids) * (len(system_prompt()) // 4 + 800)
    tout = len(ids) * a.out_tokens
    print(f"samples {len(ids)} | video {secs / 3600:.1f} h at ~{per_sec:.0f} tokens/s "
          f"({a.fps:g} fps, media resolution {a.media_resolution})")
    print(f"input ~{tin / 1e6:.1f} MTok | output ~{tout / 1e6:.1f} MTok (assumed {a.out_tokens}/sample incl. "
          f"thinking - measure on the pilot)")
    print(f"projected Batch API cost ~${tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT:,.0f} "
          f"(${PRICE_IN}/${PRICE_OUT} per MTok)")


def cmd_test(a):
    """A few samples live, with exactly the batch request."""
    from google.genai import types
    S = load_samples()
    run = RUNS / a.run
    client = _client()
    for sid in select(a):
        req, meta = build_request(S[sid], a.fps, a.media_resolution)
        cfg = types.GenerateContentConfig.model_validate(
            dict(req["generationConfig"], systemInstruction=req["systemInstruction"]))
        resp = client.models.generate_content(model=MODEL, contents=req["contents"], config=cfg)
        st = save_result(run, sid, response=resp.model_dump(mode="json", by_alias=True, exclude_none=True),
                         meta=meta)
        u = resp.usage_metadata
        print(f"sample {sid}: {st} | prompt {u.prompt_token_count} output {u.candidates_token_count} "
              f"thinking {u.thoughts_token_count}")
    print(f"-> {run}/results")


def batch_dir(run):
    # batch JSONL files are large: set BATCH_ROOT to keep them on another disk
    if os.environ.get("BATCH_ROOT"):
        return Path(os.environ["BATCH_ROOT"]) / "gemini_judge" / run / "batches"
    return RUNS / run / "batches"


def cmd_build(a):
    S = load_samples()
    ids = select(a)
    run = RUNS / a.run
    run.mkdir(parents=True, exist_ok=True)
    bdir = Path(a.batch_dir) if a.batch_dir else batch_dir(a.run)
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True)
    json.dump({"model": MODEL, "thinking_level": THINKING_LEVEL, "fps": a.fps,
               "media_resolution": a.media_resolution,
               "max_output_tokens": MAX_OUTPUT_TOKENS, "n": len(ids), "batch_dir": str(bdir),
               "fusion_run": str(FUSION_RUN), "step_definition": "protocol/step_definition.md"},
              open(run / "config.json", "w"), indent=1)
    (run / "system_prompt.md").write_text(system_prompt())
    (run / "ids.txt").write_text(",".join(ids))

    chunks, fh, size, metas, n_err = [], None, 0, {}, 0

    def new_chunk():
        nonlocal fh, size
        if fh:
            fh.close()
        p = bdir / f"chunk_{len(chunks):03d}.jsonl"
        chunks.append({"chunk": len(chunks), "path": str(p), "n": 0})
        fh, size = open(p, "w"), 0

    build = lambda sid: build_request(S[sid], a.fps, a.media_resolution)
    for k, (sid, r) in enumerate(_map(build, ids, a.workers), 1):
        if isinstance(r, Exception):
            n_err += 1
            print(f"  sample {sid}: ERROR {type(r).__name__}: {str(r)[:150]}")
        else:
            req, meta = r
            line = json.dumps({"key": f"sample_{sid}", "request": req}) + "\n"
            if fh is None or size + len(line) > MAX_CHUNK_BYTES:
                new_chunk()
            fh.write(line)
            size += len(line)
            chunks[-1]["n"] += 1
            metas[sid] = meta
        if k % 100 == 0:
            print(f"  built {k}/{len(ids)}", flush=True)
    if fh:
        fh.close()
    json.dump({"chunks": chunks, "jobs": []}, open(run / "batch_manifest.json", "w"), indent=1)
    json.dump(metas, open(run / "request_meta.json", "w"))
    print(f"built {len(metas)} requests in {len(chunks)} chunk(s), {n_err} errors -> {bdir}")


def cmd_submit(a):
    from google.genai import types
    run = RUNS / a.run
    m = json.load(open(run / "batch_manifest.json"))
    client = _client()
    done = {j["chunk"] for j in m["jobs"]}
    for ch in m["chunks"]:
        if ch["chunk"] in done:
            continue
        up = client.files.upload(file=ch["path"], config=types.UploadFileConfig(
            display_name=f"medvid-judge-{a.run}-{ch['chunk']:03d}", mime_type="jsonl"))
        job = client.batches.create(model=MODEL, src=up.name,
                                    config={"display_name": f"medvid-judge-{a.run}-{ch['chunk']:03d}"})
        m["jobs"].append({"chunk": ch["chunk"], "job_name": job.name, "input_file": up.name,
                          "state": job.state.name, "result_file": None})
        json.dump(m, open(run / "batch_manifest.json", "w"), indent=1)
        print(f"chunk {ch['chunk']}: {job.name} ({ch['n']} requests) {job.state.name}")


DONE_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def cmd_poll(a):
    run = RUNS / a.run
    m = json.load(open(run / "batch_manifest.json"))
    client = _client()
    for j in m["jobs"]:
        job = client.batches.get(name=j["job_name"])
        j["state"] = job.state.name
        if job.state.name == "JOB_STATE_SUCCEEDED":
            j["result_file"] = getattr(job.dest, "file_name", None)
        print(f"chunk {j['chunk']}: {j['job_name']} {j['state']}")
    json.dump(m, open(run / "batch_manifest.json", "w"), indent=1)
    print("all ended" if m["jobs"] and all(j["state"] in DONE_STATES for j in m["jobs"]) else "not all ended")


def cmd_fetch(a):
    run = RUNS / a.run
    m = json.load(open(run / "batch_manifest.json"))
    metas = json.load(open(run / "request_meta.json"))
    client = _client()
    tally, seen = Counter(), set()
    for j in m["jobs"]:
        if j["state"] != "JOB_STATE_SUCCEEDED" or not j.get("result_file"):
            print(f"chunk {j['chunk']}: {j['state']} - no results")
            continue
        for line in client.files.download(file=j["result_file"]).decode().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec["key"].replace("sample_", "")
            if "response" in rec:
                st = save_result(run, sid, response=rec["response"], meta=metas.get(sid))
            else:
                st = save_result(run, sid, error=rec.get("error") or rec.get("status") or "no response",
                                 meta=metas.get(sid))
            tally[st] += 1
            seen.add(sid)
    failed = sorted((set(metas) - seen) | {p.stem.replace("sample_", "") for p in (run / "results").glob("*.json")
                                          if json.load(open(p))["status"] != "succeeded"}, key=int)
    (run / "failed_ids.txt").write_text(",".join(failed))
    print(f"results: {dict(tally)} -> {run}/results")
    if failed:
        print(f"{len(failed)} without a judgment -> {run}/failed_ids.txt "
              f"(re-run: build --run {a.run}_retry --ids-file that file)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def sel(p):
        p.add_argument("--ids", default="")
        p.add_argument("--ids-file", default="")
        p.add_argument("--refill", action="store_true",
                       help="replace non-judgeable ids with random samples of the same tier")
        p.add_argument("--pilot-per-tier", type=int, default=0)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=4)

    def req(p):
        p.add_argument("--fps", type=float, default=FPS)
        p.add_argument("--media-resolution", default="default", choices=["default", *MEDIA_RESOLUTIONS])

    p = sub.add_parser("clips"); sel(p)
    p = sub.add_parser("render"); sel(p); req(p)
    p = sub.add_parser("estimate"); sel(p); req(p); p.add_argument("--out-tokens", type=int, default=4000)
    p = sub.add_parser("test"); sel(p); req(p); p.add_argument("--run", required=True)
    p = sub.add_parser("build"); sel(p); req(p); p.add_argument("--run", required=True)
    p.add_argument("--batch-dir", default="")
    for name in ("submit", "poll", "fetch"):
        sub.add_parser(name).add_argument("--run", required=True)
    a = ap.parse_args()
    {"clips": cmd_clips, "render": cmd_render, "estimate": cmd_estimate, "test": cmd_test, "build": cmd_build,
     "submit": cmd_submit, "poll": cmd_poll, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
