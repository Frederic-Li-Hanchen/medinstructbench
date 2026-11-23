"""
Gemini 3.1 Pro judge for the RECAPTIONED steps.

It judges only the new captions that Opus wrote (opus_fusion/scripts/opus_recaption.py) - the caption itself,
nothing else. The step boundaries, the segment and every other caption are final and are shown only as context;
the judge is told not to assess them and returns exactly one judgment per recaptioned step.

Two checks per new caption, using the human-review rubric definitions from rubric.py verbatim:
  caption_accuracy  rule C1: is what the caption states right for its own time range?
  caption_form      rules C2, C3: is it one clear, imperative sentence with correct terms?
each rated good / small / serious, with the problem and, unless good, a suggested caption.

Input, as in the step judge (judge_gemini.py, imported): the segment WITH AUDIO as a video, cut exactly to the
reviewed segment, in SEGMENT TIME (00:00 = segment start), no transcript; gemini-3.1-pro-preview, thinking HIGH,
structured JSON output, Batch API. Clips: the existing judge clip when the segment is unchanged; otherwise cut
once from the padded segment clip, or from the local source video when the segment was extended past its padding
(work/gemini_judge/clips_recap/).

Commands (only test / submit / poll / fetch call the API):
  render    --recap-runs recaption_test --ids 45,1937      exact prompts -> gemini_judge/render_recaption/
  estimate  --recap-runs recaption                       projected tokens and cost
  test      --run recaption_judge_test --recap-runs recaption_test --ids 45,2758,1076,1937
  build     --run recaption_judge --recap-runs recaption[,recaption_retry]
  submit / poll / fetch --run recaption_judge            (judge_gemini.py's batch commands)
  summarize --run recaption_judge                        validate, SUMMARY.md, flagged.json for human review
Feedback round: build --run recaption_judge_feedback --recap-runs recaption,recaption_retry,recaption_feedback --judge-run recaption_feedback

Run from the benchmark/ folder (requires google-genai):
  python3 gemini_judge/scripts/judge_recaption.py test --run recaption_judge_test --recap-runs recaption_test --ids 45,2758,1076,1937
"""

import argparse
import ast
import base64
import glob
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import judge_gemini as G      # noqa: E402  (model settings, clips, client, batch submit/poll/fetch)

R, J, mmss = G.R, G.J, G.mmss
B = G.B
FINAL = B / "final"
RECAP_RUNS = B / "opus_fusion/runs"
ROUTING = B / "gemini_judge/runs/routing_current.json"
CLIP_DIR = Path("work/gemini_judge/clips_recap")
SOURCE_VIDEO_DIRS = ["data/MedVidQA"]
RATINGS = ["good", "small", "serious"]
CHECKS = ("caption_accuracy", "caption_form")


# ---------------------------------------------------------------------------
# prompt (rubric texts are rubric's, never retyped)
# ---------------------------------------------------------------------------
def rubric_text(rid):
    r = R.BY_ID[rid]
    rules = "\n".join(f"{k}. {v}" for k, v in r["rules"].items())
    return (f"### {r['name']} (`{rid}`)\n\n{r['question']}\n\nRules:\n{rules}\n\n"
            f"- `good`: {r['good']}\n- `small`: {r['small']}\n- `serious`: {r['serious']}")


def system_prompt():
    return f"""You are checking step captions for a benchmark of medical instructional videos.

Each sample is a question and the segment of a video that answers it, divided into consecutive steps with a one-sentence caption each. Human reviewers have fixed the step boundaries, and after that some steps were given a new caption by an automatic model. Your job is to check only those new captions: the steps marked JUDGE THIS CAPTION. Do not judge anything else: the step boundaries, the segment, the number of steps and the other captions are final and are shown only as context. A new caption is not wrong because you would have placed the boundaries differently; judge it against the time range it was written for.

You receive the segment as a video with its audio, cut exactly at the segment start and end. Watch and listen to the whole segment, and base every judgment on what it shows and says. Times are positions in this video, written MM:SS from 00:00 at the segment start.

Both kinds of mistake are costly: passing a wrong caption lets it into the benchmark, and flagging a sound one spends a human annotator's time on it for nothing.

## The two checks for each new caption

{rubric_text("caption_accuracy")}

{rubric_text("caption_form")}

## What to return

For each step marked JUDGE THIS CAPTION, in order, exactly once:
- `step`: its step number.
- `caption_accuracy` and `caption_form`: `good`, `small` or `serious`, as defined above.
- `problem`: what is wrong, in one or two sentences; empty when both checks are `good`.
- `evidence`: what is shown or said in the step's time range that supports your ratings (quote words when they are spoken).
- `suggested_caption`: a corrected caption for the same time range when either check is not `good`, otherwise empty.

In `note`, give one sentence on the new captions overall."""


USER_TEMPLATE = """**Question the video answers:** "{question}"
**Answer segment:** the video above, 00:00 to {seg_end}.

**Steps** (final; they tile the segment):
{step_block}

Judge the caption of step{s} {judge} only."""


def output_schema():
    rating = {"type": "string", "enum": RATINGS}
    s = {"type": "string"}
    item = {"type": "object",
            "properties": {"step": {"type": "integer"}, "caption_accuracy": rating, "caption_form": rating,
                           "problem": s, "evidence": s, "suggested_caption": s},
            "required": ["step", "caption_accuracy", "caption_form", "problem", "evidence", "suggested_caption"],
            "additionalProperties": False}
    return {"type": "object",
            "properties": {"captions": {"type": "array", "items": item}, "note": s},
            "required": ["captions", "note"], "additionalProperties": False}


# ---------------------------------------------------------------------------
# samples: the reviewed steps with the new captions filled in from the recaption run(s)
# ---------------------------------------------------------------------------
_S = {}


def load_samples(recap_runs, judge_run=None):
    """Captions merged per step over recap_runs (later runs override). With judge_run, judge only the steps that
    run captioned (feedback round); every other caption is context."""
    if _S:
        return _S
    rel = {r["sample_id"]: r for r in json.load(open(FINAL / "benchmark.pre_caption.json"))}
    regen = {r["sample_id"]: r for r in json.load(open(FINAL / "CAPTION_REGEN.json"))}
    caps, only = {}, {}
    for run in recap_runs.split(","):                       # later runs override earlier ones, per step
        for p in (RECAP_RUNS / run / "results").glob("sample_*.json"):
            r = json.load(open(p))
            if r["status"] == "succeeded" and r.get("captions"):
                caps.setdefault(r["sample_id"], {}).update(r["captions"])
                if run == judge_run:
                    only[r["sample_id"]] = sorted(int(k) for k in r["captions"])
    old = {}
    for x in json.load(open(ROUTING)):
        if x["sample_id"] in regen:
            st = json.load(open(B / x["steps"]))["steps"]
            st = ast.literal_eval(st) if isinstance(st, str) else st
            old[x["sample_id"]] = (st[0]["step_start"], st[-1]["step_end"])
    for sid, c in caps.items():
        if sid not in regen:
            continue
        r = rel[sid]
        needed = regen[sid]["steps_to_caption"]
        if sorted(int(k) for k in c) != sorted(needed):
            continue
        steps = json.loads(json.dumps(r["steps_list"]))
        for k in needed:
            steps[k - 1]["step_caption"] = c[str(k)]
        if judge_run and sid not in only:
            continue
        _S[sid] = {"sample_id": sid, "tier": r["tier"], "question": r["question"], "video_id": r["video_id"],
                   "lo": r["answer_start_second"], "hi": r["answer_end_second"], "old": old[sid],
                   "steps": steps, "judge": only[sid] if judge_run else needed}
    return _S


def select(a):
    S = load_samples(a.recap_runs, a.judge_run)
    ids = sorted(S)
    if a.ids:
        want = {int(x) for x in a.ids.split(",") if x.strip()}
        missing = want - set(ids)
        if missing:
            sys.exit(f"no valid recaption in {a.recap_runs} for: {sorted(missing)}")
        ids = [i for i in ids if i in want]
    elif a.ids_file:
        want = {int(x) for x in Path(a.ids_file).read_text().replace("\n", ",").split(",") if x.strip()}
        ids = [i for i in ids if i in want]
    return ids


# ---------------------------------------------------------------------------
# clip
# ---------------------------------------------------------------------------
def source_video(video_id):
    for d in SOURCE_VIDEO_DIRS:
        hits = glob.glob(f"{d}/*_dataset/{video_id}.mp4")
        if hits:
            return hits[0]
    return None


def recap_clip(s):
    """The reviewed segment [lo, hi) with audio, 00:00 = segment start. Reuses the judge clip when the
    segment did not change; otherwise cuts it once (padded clip, or the source video past the padding)."""
    lo, hi = s["lo"], s["hi"]
    old_lo, old_hi = s["old"]
    if (lo, hi) == (old_lo, old_hi):
        p = G.SEG_DIR / f"sample_{s['sample_id']}.mp4"
        if p.exists():
            return p
    out = CLIP_DIR / f"sample_{s['sample_id']}_{lo}_{hi}.mp4"
    if out.exists():
        return out
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    if lo >= max(0, old_lo - J.CLIP_PAD) and hi <= old_hi + J.CLIP_PAD:
        src, skip = J.clip_path({"sample_id": s["sample_id"], "tier": s["tier"]}), lo - max(0.0, old_lo - J.CLIP_PAD)
    else:
        src, skip = source_video(s["video_id"]), lo
        if not src:
            raise RuntimeError(f"segment {lo}-{hi} is outside the clip and no local source video")
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-ss", f"{skip:g}", "-i", str(src),
                    "-t", f"{hi - lo:g}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-threads", "2",
                    "-movflags", "+faststart", str(tmp)], check=True, timeout=600)
    tmp.rename(out)
    return out


# ---------------------------------------------------------------------------
# request
# ---------------------------------------------------------------------------
def step_block(s):
    lo, judge = s["lo"], set(s["judge"])
    out = []
    for i, st in enumerate(s["steps"], 1):
        t = f"{mmss(st['step_start_second'] - lo)}-{mmss(st['step_end_second'] - lo)}"
        tag = "  <- JUDGE THIS CAPTION" if i in judge else ""
        out.append(f'{i}. {t}  "{st["step_caption"]}"{tag}')
    return "\n".join(out)


def build_request(s, fps=G.FPS, media_resolution="default"):
    clip = recap_clip(s)
    text = USER_TEMPLATE.format(question=s["question"], seg_end=mmss(s["hi"] - s["lo"]), step_block=step_block(s),
                                s="s" if len(s["judge"]) > 1 else "", judge=", ".join(map(str, s["judge"])))
    gen = {"responseMimeType": "application/json", "responseJsonSchema": output_schema(),
           "maxOutputTokens": G.MAX_OUTPUT_TOKENS,
           "thinkingConfig": {"thinkingLevel": G.THINKING_LEVEL, "includeThoughts": True}}
    if media_resolution != "default":
        gen["mediaResolution"] = G.MEDIA_RESOLUTIONS[media_resolution]
    req = {"systemInstruction": {"parts": [{"text": system_prompt()}]},
           "contents": [{"role": "user", "parts": [
               {"inlineData": {"mimeType": "video/mp4", "data": base64.b64encode(clip.read_bytes()).decode()},
                "videoMetadata": {"fps": fps}},
               {"text": text}]}],
           "generationConfig": gen}
    meta = {"lo": s["lo"], "hi": s["hi"], "judge": s["judge"], "clip": str(clip), "clip_bytes": clip.stat().st_size,
            "captions": {str(k): s["steps"][k - 1]["step_caption"] for k in s["judge"]},
            "times": {str(k): [s["steps"][k - 1]["step_start_second"], s["steps"][k - 1]["step_end_second"]]
                      for k in s["judge"]}}
    return req, meta


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_render(a):
    d = G.OUT / "render_recaption"; d.mkdir(parents=True, exist_ok=True)
    (d / "system_prompt.md").write_text(system_prompt())
    (d / "output_schema.json").write_text(json.dumps(output_schema(), indent=1))
    S = load_samples(a.recap_runs, a.judge_run)
    for sid in select(a):
        req, meta = build_request(S[sid], a.fps, a.media_resolution)
        (d / f"sample_{sid}.md").write_text(f"# Sample {sid}\n\nVideo: {meta['clip']} ({meta['clip_bytes']} bytes), then:\n\n"
                                            + req["contents"][0]["parts"][1]["text"] + "\n")
        print(f"sample {sid}: judge steps {meta['judge']} -> {d}/sample_{sid}.md")


def cmd_estimate(a):
    S = load_samples(a.recap_runs, a.judge_run)
    ids = select(a)
    per_sec = a.fps * G.TOK_FRAME[a.media_resolution] + G.TOK_AUDIO_SEC
    tin = sum((S[i]["hi"] - S[i]["lo"]) * per_sec + 2500 for i in ids)
    tout = len(ids) * a.out_tokens
    print(f"samples {len(ids)} | captions {sum(len(S[i]['judge']) for i in ids)} | input ~{tin / 1e6:.1f} MTok | "
          f"output ~{tout / 1e6:.1f} MTok (assumed {a.out_tokens}/sample incl. thinking)")
    print(f"projected Batch API cost ~${tin / 1e6 * G.PRICE_IN + tout / 1e6 * G.PRICE_OUT:,.0f}")


def cmd_test(a):
    from google.genai import types
    S = load_samples(a.recap_runs, a.judge_run)
    run = G.RUNS / a.run
    client = G._client()
    for sid in select(a):
        req, meta = build_request(S[sid], a.fps, a.media_resolution)
        cfg = types.GenerateContentConfig.model_validate(dict(req["generationConfig"], systemInstruction=req["systemInstruction"]))
        resp = client.models.generate_content(model=G.MODEL, contents=req["contents"], config=cfg)
        st = G.save_result(run, sid, response=resp.model_dump(mode="json", by_alias=True, exclude_none=True), meta=meta)
        u = resp.usage_metadata
        print(f"sample {sid}: {st} | prompt {u.prompt_token_count} output {u.candidates_token_count} thinking {u.thoughts_token_count}")
    summarize(run)


def cmd_build(a):
    S = load_samples(a.recap_runs, a.judge_run)
    ids = select(a)
    run = G.RUNS / a.run; run.mkdir(parents=True, exist_ok=True)
    bdir = G.batch_dir(a.run)
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True)
    json.dump({"model": G.MODEL, "thinking_level": G.THINKING_LEVEL, "fps": a.fps, "media_resolution": a.media_resolution,
               "n": len(ids), "batch_dir": str(bdir), "recap_runs": a.recap_runs, "judge_run": a.judge_run, "judges": "recaptioned steps only"},
              open(run / "config.json", "w"), indent=1)
    (run / "system_prompt.md").write_text(system_prompt())
    (run / "ids.txt").write_text(",".join(map(str, ids)))
    chunks, fh, size, metas, n_err = [], None, 0, {}, 0

    def new_chunk():
        nonlocal fh, size
        if fh:
            fh.close()
        p = bdir / f"chunk_{len(chunks):03d}.jsonl"
        chunks.append({"chunk": len(chunks), "path": str(p), "n": 0})
        fh, size = open(p, "w"), 0

    for k, (sid, r) in enumerate(G._map(lambda i: build_request(S[i], a.fps, a.media_resolution), ids, a.workers), 1):
        if isinstance(r, Exception):
            n_err += 1
            print(f"  sample {sid}: ERROR {type(r).__name__}: {str(r)[:150]}")
        else:
            req, meta = r
            line = json.dumps({"key": f"sample_{sid}", "request": req}) + "\n"
            if fh is None or size + len(line) > G.MAX_CHUNK_BYTES:
                new_chunk()
            fh.write(line); size += len(line); chunks[-1]["n"] += 1
            metas[str(sid)] = meta
        if k % 50 == 0:
            print(f"  built {k}/{len(ids)}", flush=True)
    if fh:
        fh.close()
    json.dump({"chunks": chunks, "jobs": []}, open(run / "batch_manifest.json", "w"), indent=1)
    json.dump(metas, open(run / "request_meta.json", "w"))
    print(f"built {len(metas)} requests in {len(chunks)} chunk(s), {n_err} errors -> {bdir}")


def cmd_submit(a):
    G.cmd_submit(a)


def cmd_poll(a):
    G.cmd_poll(a)


def cmd_fetch(a):
    G.cmd_fetch(a)
    summarize(G.RUNS / a.run)


def validate(judgment, meta):
    """One judgment per judged step, nothing else, valid ratings, a suggestion whenever a check is not good."""
    got = {}
    for c in judgment["captions"]:
        if c["step"] in got:
            raise ValueError(f"step {c['step']} judged twice")
        got[c["step"]] = c
    if sorted(got) != sorted(meta["judge"]):
        raise ValueError(f"judged steps {sorted(got)}, expected {sorted(meta['judge'])}")
    for c in got.values():
        if (c["caption_accuracy"] != "good" or c["caption_form"] != "good") and not c["suggested_caption"].strip():
            raise ValueError(f"step {c['step']}: rated {c['caption_accuracy']}/{c['caption_form']} without a suggested caption")
    return got


def verdict(c):
    worst = max(RATINGS.index(c["caption_accuracy"]), RATINGS.index(c["caption_form"]))
    return ("pass", "minor", "fail")[worst]


def summarize(run, *_):
    run = Path(run)
    rows, tally, invalid = [], Counter(), []
    for p in sorted((run / "results").glob("sample_*.json")):
        r = json.load(open(p))
        sid, meta = r["sample_id"], r.get("meta") or {}
        if r["status"] != "succeeded":
            invalid.append((sid, r["status"])); continue
        try:
            got = validate(r["judgment"], meta)
        except Exception as e:
            invalid.append((sid, f"invalid: {e}")); continue
        for k, c in sorted(got.items()):
            v = verdict(c)
            tally[v] += 1
            tally[f"accuracy_{c['caption_accuracy']}"] += 1; tally[f"form_{c['caption_form']}"] += 1
            t = meta["times"][str(k)]
            rows.append({"sample_id": sid, "step": k, "start_second": t[0], "end_second": t[1],
                         "caption": meta["captions"][str(k)], "verdict": v,
                         "caption_accuracy": c["caption_accuracy"], "caption_form": c["caption_form"],
                         "problem": G.to_full(c["problem"], meta["lo"]), "evidence": G.to_full(c["evidence"], meta["lo"]),
                         "suggested_caption": c["suggested_caption"]})
    flagged = [x for x in rows if x["verdict"] != "pass"]
    json.dump(rows, open(run / "judgments.json", "w"), indent=1, ensure_ascii=False)
    json.dump(flagged, open(run / "flagged.json", "w"), indent=1, ensure_ascii=False)
    n = len(rows)
    pct = lambda k: f"{tally[k]} ({100 * tally[k] / n:.0f}%)" if n else "0"
    lines = [f"# Gemini judge of the Opus recaptions - run `{run.name}`\n",
             f"Captions judged: {n} in {len({x['sample_id'] for x in rows})} samples; samples without a valid judgment: {len(invalid)}.\n",
             "| verdict | captions |", "|---|---|",
             f"| pass (both good) | {pct('pass')} |", f"| minor (worst: small) | {pct('minor')} |", f"| fail (any serious) | {pct('fail')} |\n",
             f"Caption accuracy: good {tally['accuracy_good']}, small {tally['accuracy_small']}, serious {tally['accuracy_serious']}. "
             f"Caption form: good {tally['form_good']}, small {tally['form_small']}, serious {tally['form_serious']}.\n",
             "Flagged captions (minor + fail) are in `flagged.json` with the problem, evidence (full-video times) and a suggested caption.\n"]
    if invalid:
        lines.append("Without a valid judgment (re-run them): " + ", ".join(f"{s} ({w})" for s, w in invalid[:30]) + "\n")
        (run / "failed_ids.txt").write_text(",".join(str(s) for s, _ in invalid))
    for x in flagged[:40]:
        lines.append(f"- #{x['sample_id']} step {x['step']} ({x['verdict']}; accuracy {x['caption_accuracy']}, form {x['caption_form']}): "
                     f"\"{x['caption']}\" - {x['problem']} Suggested: \"{x['suggested_caption']}\"")
    (run / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))
    for x in flagged[:10]:
        print(f"  #{x['sample_id']} step {x['step']} {x['verdict']}: {x['problem']} -> \"{x['suggested_caption']}\"")


def cmd_summarize(a):
    summarize(G.RUNS / a.run)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("render", "estimate", "test", "build", "submit", "poll", "fetch", "summarize"):
        q = sub.add_parser(name)
        q.add_argument("--run", default="recaption_judge")
        q.add_argument("--recap-runs", default="recaption")
        q.add_argument("--ids"); q.add_argument("--ids-file")
        q.add_argument("--fps", type=float, default=G.FPS)
        q.add_argument("--media-resolution", default="default", choices=["default", "low", "medium", "high"])
        q.add_argument("--workers", type=int, default=2)
        q.add_argument("--out-tokens", type=int, default=4000)
        q.add_argument("--judge-run", help="judge only the steps this recaption run wrote (feedback round)")
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
