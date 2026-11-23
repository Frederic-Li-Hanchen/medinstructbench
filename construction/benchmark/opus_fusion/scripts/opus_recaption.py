"""
Recaption the re-timed steps with Claude Opus 5.5.

After human review, 1,450 steps in 663 samples have a new start or end time and no caption agreed in the review
(final/CAPTION_REGEN.json; an agreed caption is used as is). This script writes a new caption for
exactly those steps. It does NOT add, remove or move any step, and it
does NOT touch any other caption: the model sees the whole segment and every step, but only the steps marked
CAPTION NEEDED get a caption back, and `apply` refuses any answer that changes something else.

Same inputs and rules as the fusion run (opus_fuse.py, imported):
  - frames at 1 fps (512 px wide), labelled with their time in the full video, cut exactly to the segment;
    the transcript from word-level timestamps cut to the segment (opus_fuse.transcript_text);
  - the step definition (protocol/step_definition.md) and the caption rules
    (opus_fuse.CAPTION_RULES), both verbatim;
  - claude-opus-5-5, adaptive thinking (summarized), effort high, structured output, cached system prompt,
    Message Batches API.
Frames come from the segment clip (candidates/segment_clips, padded 1 s); a segment extended past that padding
(#1076 starts 2 s earlier) is cut from the local source video instead.
Steps with an agreed caption (also on new times) are shown with it as fixed context, like every kept caption.

Run from the benchmark/ folder (needs ffmpeg):
  PY=python3; S=opus_fusion/scripts/opus_recaption.py
  $PY $S render --ids 45,2758,1937          # no API: exact prompts -> opus_fusion/render_recaption/
  $PY $S estimate                            # no API: projected tokens and cost
  $PY $S test --run recaption_test --ids 45,2758,1076,1937      # live, streaming
  $PY $S build --run recaption --workers 2    # all 663 samples (decode is CPU-bound: keep workers low)
  $PY $S submit --run recaption; $PY $S poll --run recaption; $PY $S fetch --run recaption
  $PY $S build --run recaption_retry --ids-file opus_fusion/runs/recaption/failed_ids.txt   # if any failed
  $PY $S apply --runs recaption[,recaption_retry]   # no API: writes final/benchmark.json

Feedback round: the captions the Gemini judge rated minor or fail are rewritten once more, with
the judge's problem and suggested caption shown under each; all other captions (incl. the new ones that passed) are
fixed context. Only those steps are returned, then rejudged with judge_recaption.py --judge-run.
  $PY $S build --run recaption_feedback --base-runs recaption,recaption_retry \
      --feedback gemini_judge/runs/recaption_judge/judgments_all.json
  $PY $S apply --runs recaption,recaption_retry,recaption_feedback    # later runs override earlier ones, per step
"""

import argparse
import ast
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opus_fuse as O          # noqa: E402  (caption rules, step definition, transcript, frames, constants)

J = O.J
B = O.B                                                   # benchmark/ root
FINAL = B / "final"
RUNS = O.RUNS
ROUTING = B / "gemini_judge/runs/routing_current.json"
SOURCE_VIDEO_DIRS = ["data/MedVidQA"]
MODEL, EFFORT, MAX_TOKENS = O.MODEL, O.EFFORT, 16000

SYSTEM_PROMPT = f"""You are writing step captions for a benchmark of medical instructional videos.

Each sample is a question and the segment of a video that answers it. You receive the segment as frames sampled at 1 frame per second, each labelled with its time in the full video, together with a time-stamped transcript of the speech in the segment. {O.SEGMENT_ONLY} Treat the frames and the transcript together as the video. Times are absolute positions in the full video, written MM:SS.

Human reviewers have corrected the step boundaries of the segment, and those boundaries are final: do not add, remove, merge, split or move any step. Each step is listed with its time range. A step that keeps its caption is shown with it. A step marked CAPTION NEEDED has a new start or end time; write a new caption for it that describes what that step shows and says within its own time range. Return captions only for the steps marked CAPTION NEEDED. The other captions are shown so the captions of a sample read consistently; do not repeat, rewrite or return them.

## The step definition

{O.STEP_DEFINITION}

## Captions

**Caption Generation**:
{O.CAPTION_RULES}"""

USER_TEMPLATE = """**Question the video answers:** "{question}"
**Answer segment:** {seg_start} to {seg_end}. The frames above cover it at 1 frame per second.

**Steps of the segment (the boundaries are final):**
{step_block}

**Time-stamped transcript of the speech in the segment:**
{transcript}

{feedback_note}Write one caption for each step marked CAPTION NEEDED: step{s} {needed}."""

FEEDBACK_NOTE = """For each step marked CAPTION NEEDED, an earlier caption was checked by a reviewer who watched and listened to the video; the problem they found and the caption they suggest are given under the step. Write a corrected caption for that step's own time range. Use the suggestion where it is right, but the video is the final authority: the suggestion may be imperfect too.

"""


def output_schema():
    return {"type": "object",
            "properties": {"captions": {"type": "array", "items": {
                "type": "object",
                "properties": {"step": {"type": "integer"}, "caption": {"type": "string"}},
                "required": ["step", "caption"], "additionalProperties": False}}},
            "required": ["captions"], "additionalProperties": False}


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
_D = {}


def data():
    """final release (pre-caption) + internal statuses + the regeneration list + the pre-review segments."""
    if not _D:
        rel = {r["sample_id"]: r for r in json.load(open(FINAL / "benchmark.pre_caption.json"))}
        internal = {r["sample_id"]: r for r in json.load(open(FINAL / "final_internal.json"))}
        regen = {r["sample_id"]: r for r in json.load(open(FINAL / "CAPTION_REGEN.json"))}
        old_seg = {}
        for x in json.load(open(ROUTING)):
            if x["sample_id"] in regen:
                st = json.load(open(B / x["steps"]))["steps"]
                st = ast.literal_eval(st) if isinstance(st, str) else st
                old_seg[x["sample_id"]] = (st[0]["step_start"], st[-1]["step_end"])
        _D.update(rel=rel, internal=internal, regen=regen, old_seg=old_seg, prev={}, feedback={})
        if FB.get("feedback"):
            _D["prev"] = merged_captions(FB["base_runs"])
            for r in json.load(open(B / FB["feedback"])):
                if r["verdict"] != "pass":
                    _D["feedback"].setdefault(r["sample_id"], {})[r["step"]] = r
    return _D


FB = {}            # set from --feedback / --base-runs


def merged_captions(runs):
    """{sid: {step: caption}} from valid results of the given runs; later runs override earlier ones per step."""
    out = {}
    for run in runs.split(","):
        for p in sorted((RUNS / run / "results").glob("sample_*.json")):
            r = json.load(open(p))
            if r["status"] == "succeeded" and r.get("captions"):
                out.setdefault(r["sample_id"], {}).update({int(k): v for k, v in r["captions"].items()})
    return out


def source_video(video_id):
    for d in SOURCE_VIDEO_DIRS:
        hits = glob.glob(f"{d}/*_dataset/{video_id}.mp4")
        if hits:
            return hits[0]
    return None


def frames_from_video(path, lo, hi, width):
    """Frames at 1 fps over [lo, hi) of a full video, labelled with their full-video time (input seeking)."""
    tmp = tempfile.mkdtemp(prefix="recap_frames_")
    try:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "2", "-ss", f"{lo}", "-t", f"{hi - lo}", "-i", str(path),
                        "-vf", f"fps={J.FPS}:round=near,scale={width}:-2", "-q:v", "4", f"{tmp}/f_%05d.jpg"],
                       check=True, timeout=600)
        out = [(lo + i / J.FPS, open(os.path.join(tmp, n), "rb").read()) for i, n in enumerate(sorted(os.listdir(tmp)))]
        return [f for f in out if f[1][:2] == b"\xff\xd8" and lo <= f[0] < hi][:J.MAX_FRAMES]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def segment_frames(sid, lo, hi, width):
    """Frames of the reviewed segment [lo, hi). The padded clip covers [old_lo - 1, old_hi + 1]; outside it,
    use the local source video."""
    D = data()
    rel = D["rel"][sid]
    old_lo, old_hi = D["old_seg"][sid]
    if lo >= max(0, old_lo - J.CLIP_PAD) and hi <= old_hi + J.CLIP_PAD:
        frames = J.extract_frames(J.clip_path({"sample_id": sid, "tier": rel["tier"]}),
                                  max(0.0, old_lo - J.CLIP_PAD), old_hi - old_lo, width)
        frames = [f for f in frames if lo <= f[0] < hi]
        if frames:
            return frames, "segment_clip"
    src = source_video(rel["video_id"])
    if not src:
        raise RuntimeError(f"segment {lo}-{hi} is outside the clip and no local source video for {rel['video_id']}")
    return frames_from_video(src, lo, hi, width), "source_video"


def step_block(steps, needed, feedback=None):
    lines = []
    for i, s in enumerate(steps, 1):
        t = f"{s['step_start_mmss']}-{s['step_end_mmss']}"
        if i in needed:
            lines.append(f"{i}. {t}  CAPTION NEEDED")
            f = (feedback or {}).get(i)
            if f:
                lines.append(f'   Earlier caption: "{f["caption"]}"\n   Reviewer: {f["problem"].strip()}\n'
                             f'   Suggested caption: "{f["suggested_caption"].strip()}"')
        else:
            lines.append(f'{i}. {t}  "{s["step_caption"]}"')
    return "\n".join(lines)


def build_params(sid, effort=EFFORT, width=J.FRAME_WIDTH, keep=False):
    D = data()
    rel, internal, regen = D["rel"][sid], D["internal"][sid], D["regen"][sid]
    lo, hi = rel["answer_start_second"], rel["answer_end_second"]
    needed = list(regen["steps_to_caption"])
    steps = json.loads(json.dumps(internal["steps"]))
    fb = D["feedback"].get(sid) if FB.get("feedback") else None
    if fb is not None:             # feedback round: only the flagged steps; the other new captions become context
        prev = D["prev"].get(sid, {})
        missing = [k for k in needed if k not in prev and k not in fb]
        if missing:
            raise RuntimeError(f"no earlier caption for steps {missing} in {FB['base_runs']}")
        for k in needed:
            if k not in fb:
                steps[k - 1]["step_caption"] = prev[k]
        needed = sorted(fb)
    frames, frame_src = segment_frames(sid, lo, hi, width)
    if not frames:
        raise RuntimeError("no decodable frames")
    content = []
    for t, img in frames:
        content.append({"type": "text", "text": f"Frame at {J.mmss(t)}:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": J.base64.standard_b64encode(img).decode()}})
    content.append({"type": "text", "text": USER_TEMPLATE.format(
        question=rel["question"], seg_start=J.mmss(lo), seg_end=J.mmss(hi),
        step_block=step_block(steps, set(needed), fb),
        feedback_note=FEEDBACK_NOTE if fb else "",
        transcript=O.transcript_text(rel["video_id"], lo, hi),
        s="s" if len(needed) > 1 else "", needed=", ".join(map(str, needed)))})
    params = {
        "model": MODEL, "max_tokens": MAX_TOKENS,
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": output_schema()}},
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": content}],
    }
    meta = {"needed": needed, "n_steps": len(steps), "lo": lo, "hi": hi, "video_id": rel["video_id"],
            "n_frames": len(frames), "frames_from": frame_src,
            "fixed_captions": {i: s["step_caption"] for i, s in enumerate(steps, 1) if i not in needed}}
    return (params, meta, frames) if keep else (params, meta)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
def validate(answer, meta):
    """Exactly one non-empty caption per needed step, nothing else; flags for review."""
    caps = {}
    for c in answer["captions"]:
        if c["step"] in caps:
            raise ValueError(f"step {c['step']} captioned twice")
        caps[c["step"]] = c["caption"].strip()
    needed = set(meta["needed"])
    if set(caps) != needed:
        raise ValueError(f"captions for steps {sorted(caps)}, expected {sorted(needed)}")
    if any(not v for v in caps.values()):
        raise ValueError("empty caption")
    flags = []
    fixed = {k: v.strip().lower() for k, v in meta["fixed_captions"].items()}
    for k, v in caps.items():
        if v.lower() in fixed.values():
            flags.append(f"step {k}: same text as a kept caption")
        if v.lower() in (caps[j].lower() for j in caps if j < k):
            flags.append(f"step {k}: same text as another new caption")
        if v.count(". ") >= 1:
            flags.append(f"step {k}: more than one sentence")
    leaks = O.caption_leaks([caps[k] for k in sorted(caps)], meta["video_id"], meta["lo"], meta["hi"])
    for i, words in leaks.items():
        flags.append(f"step {sorted(caps)[i]}: uses words said only just outside the segment: {', '.join(words)}")
    return {str(k): caps[k] for k in sorted(caps)}, flags


def save_result(run_dir, sid, status, msg=None, error=None, meta=None):
    res = {"sample_id": int(sid), "status": status, "needed": (meta or {}).get("needed")}
    if msg is not None:
        text = "".join(b.text for b in msg.content if b.type == "text")
        res.update(model=msg.model, stop_reason=msg.stop_reason, usage=J._dump(msg.usage),
                   thinking_summary="\n".join(b.thinking for b in msg.content if b.type == "thinking" and b.thinking),
                   raw_text=text)
        if msg.stop_reason in ("refusal", "max_tokens"):
            res["status"] = msg.stop_reason
        else:
            try:
                res["captions"], res["flags"] = validate(json.loads(text), meta)
            except Exception as e:
                res.update(status="invalid", error=f"{type(e).__name__}: {e}")
    if error is not None:
        res["error"] = error
    d = run_dir / "results"; d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / f"sample_{sid}.json", "w"), indent=1, ensure_ascii=False)
    return res["status"]


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def select(a):
    ids = sorted(data()["regen"])
    if FB.get("feedback"):
        ids = [i for i in ids if i in data()["feedback"]]
    if a.ids:
        want = {int(x) for x in a.ids.split(",") if x.strip()}
        bad = want - set(ids)
        if bad:
            sys.exit(f"not in CAPTION_REGEN.json: {sorted(bad)}")
        ids = [i for i in ids if i in want]
    if a.ids_file:
        want = {int(x) for x in Path(a.ids_file).read_text().replace("\n", ",").split(",") if x.strip()}
        ids = [i for i in ids if i in want]
    return ids


def cmd_render(a):
    d = B / "opus_fusion/render_recaption"; d.mkdir(parents=True, exist_ok=True)
    (d / "system_prompt.md").write_text(SYSTEM_PROMPT)
    (d / "output_schema.json").write_text(json.dumps(output_schema(), indent=1))
    for sid in select(a):
        params, meta, frames = build_params(sid, a.effort, a.frame_width, keep=True)
        (d / f"sample_{sid}.md").write_text(
            f"# Sample {sid}\n\n{meta['n_frames']} labelled frames from the {meta['frames_from'].replace('_', ' ')} "
            f"({J.mmss(frames[0][0])} to {J.mmss(frames[-1][0])}), then:\n\n{params['messages'][0]['content'][-1]['text']}\n")
        print(f"sample {sid}: steps {meta['needed']} of {meta['n_steps']}, {meta['n_frames']} frames ({meta['frames_from']}) -> {d}/sample_{sid}.md")


def cmd_estimate(a):
    D = data()
    per_frame = -(-a.frame_width // 28) * -(-int(a.frame_width * 9 / 16) // 28)
    ids = select(a)
    tin = sum(min(J.MAX_FRAMES, D["rel"][s]["answer_end_second"] - D["rel"][s]["answer_start_second"]) * (per_frame + 8)
              + len(SYSTEM_PROMPT) // 4 + 800 for s in ids)
    tout = len(ids) * a.out_tokens
    print(f"samples {len(ids)} | steps {sum(len(D['regen'][s]['steps_to_caption']) for s in ids)} | "
          f"input ~{tin / 1e6:.1f} MTok | output ~{tout / 1e6:.1f} MTok (assumed {a.out_tokens}/sample)")
    print(f"projected Batch API cost ~${tin / 1e6 * J.PRICE_IN + tout / 1e6 * J.PRICE_OUT:,.0f}")


def cmd_test(a):
    run = RUNS / a.run
    client = J._client()
    for sid in select(a):
        params, meta = build_params(sid, a.effort, a.frame_width)
        with client.messages.stream(**params) as stream:
            msg = stream.get_final_message()
        st = save_result(run, sid, "succeeded", msg=msg, meta=meta)
        r = json.load(open(run / "results" / f"sample_{sid}.json"))
        print(f"sample {sid}: {st} | in {msg.usage.input_tokens} out {msg.usage.output_tokens}")
        for k, v in (r.get("captions") or {}).items():
            print(f"   step {k}: {v}")
        for f in r.get("flags") or []:
            print(f"   FLAG {f}")


def cmd_build(a):
    ids = select(a)
    run = RUNS / a.run; run.mkdir(parents=True, exist_ok=True)
    bdir = O.batch_dir(a.run)
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True)
    json.dump({"model": MODEL, "effort": a.effort, "frame_width": a.frame_width, "n": len(ids), "batch_dir": str(bdir),
               "input": "final/CAPTION_REGEN.json", "feedback": a.feedback, "base_runs": a.base_runs},
              open(run / "config.json", "w"), indent=1)
    (run / "system_prompt.md").write_text(SYSTEM_PROMPT)
    (run / "ids.txt").write_text(",".join(map(str, ids)))
    data()
    chunks, cur, size, metas, n_err = [], [], 0, {}, 0

    def flush():
        nonlocal cur, size
        if cur:
            p = bdir / f"chunk_{len(chunks):03d}.jsonl"
            p.write_text("".join(cur))
            chunks.append({"chunk": len(chunks), "path": str(p), "n": len(cur)})
            cur, size = [], 0

    with ThreadPoolExecutor(max_workers=a.workers) as ex:          # 12-core host: decode stays bounded
        futs = {ex.submit(build_params, sid, a.effort, a.frame_width): sid for sid in ids}
        for k, fut in enumerate(as_completed(futs), 1):
            sid = futs[fut]
            try:
                params, meta = fut.result()
                line = json.dumps({"custom_id": f"sample_{sid}", "params": params}) + "\n"
                if cur and (len(cur) >= J.MAX_BATCH_REQUESTS or size + len(line) > J.MAX_BATCH_BYTES):
                    flush()
                cur.append(line); size += len(line); metas[str(sid)] = meta
            except Exception as e:
                n_err += 1
                print(f"  sample {sid}: ERROR {type(e).__name__}: {str(e)[:150]}")
            if k % 50 == 0:
                print(f"  built {k}/{len(ids)}", flush=True)
    flush()
    json.dump({"chunks": chunks, "batches": []}, open(run / "batch_manifest.json", "w"), indent=1)
    json.dump(metas, open(run / "request_meta.json", "w"))
    print(f"built {len(metas)} requests in {len(chunks)} chunk(s), {n_err} errors -> {bdir}")


def cmd_submit(a):
    O.cmd_submit(a)                      # same manifest format and Batch API calls as the fusion


def cmd_poll(a):
    O.cmd_poll(a)


def cmd_fetch(a):
    run = RUNS / a.run
    m = json.load(open(run / "batch_manifest.json"))
    metas = json.load(open(run / "request_meta.json"))
    client = J._client()
    tally, failed = Counter(), []
    for b in m["batches"]:
        if b.get("status") != "ended":
            print(f"chunk {b['chunk']}: not ended ({b.get('status')}) - run poll first"); continue
        for r in client.messages.batches.results(b["batch_id"]):
            sid = r.custom_id.replace("sample_", "")
            if r.result.type == "succeeded":
                st = save_result(run, sid, "succeeded", msg=r.result.message, meta=metas.get(sid))
            else:
                st = save_result(run, sid, r.result.type, error=J._dump(getattr(r.result, "error", None)), meta=metas.get(sid))
            tally[st] += 1
            if st != "succeeded":
                failed.append(sid)
    (run / "failed_ids.txt").write_text(",".join(sorted(failed, key=int)))
    print(f"results: {dict(tally)} -> {run}/results (failed ids in failed_ids.txt)")


def cmd_apply(a):
    """Fill the empty captions of the pre-caption release from the run results. Later runs override earlier ones.
    Refuses to write if a step to caption is missing (unless --allow-missing) or if anything else would change."""
    D = data()
    got, flags, source = {}, {}, {}
    for run in a.runs.split(","):                       # later runs override earlier ones, per step
        for p in sorted((RUNS / run / "results").glob("sample_*.json")):
            r = json.load(open(p))
            if r["status"] == "succeeded" and r.get("captions"):
                got.setdefault(r["sample_id"], {}).update(r["captions"])
                source.update({(r["sample_id"], k): r.get("source", "opus_recaption") for k in r["captions"]})
                flags.setdefault(r["sample_id"], []).extend(f"{run}: {f}" for f in r.get("flags", []))
    missing = [sid for sid in D["regen"] if sid not in got or sorted(int(k) for k in got[sid]) != sorted(D["regen"][sid]["steps_to_caption"])]
    if missing and not a.allow_missing:
        sys.exit(f"{len(missing)} samples have no valid captions yet (first: {missing[:10]}); rerun them or pass --allow-missing")
    out, internal, n_new = [], [], 0
    for sid, rel in sorted(D["rel"].items()):
        rel = json.loads(json.dumps(rel)); itn = json.loads(json.dumps(D["internal"][sid]))
        if sid in D["regen"] and sid in got:
            needed = D["regen"][sid]["steps_to_caption"]
            assert sorted(int(k) for k in got[sid]) == sorted(needed), sid
            for k in needed:
                assert rel["steps_list"][k - 1]["step_caption"] == "", (sid, k)
                rel["steps_list"][k - 1]["step_caption"] = got[sid][str(k)]
                itn["steps"][k - 1]["step_caption"] = got[sid][str(k)]
                itn["steps"][k - 1]["caption_status"] = source[(sid, str(k))]
                n_new += 1
        before = D["rel"][sid]["steps_list"]
        assert len(before) == len(rel["steps_list"]) and all(
            x["step_start_second"] == y["step_start_second"] and x["step_end_second"] == y["step_end_second"]
            and (x["step_caption"] == y["step_caption"] or x["step_caption"] == "") for x, y in zip(before, rel["steps_list"])), sid
        out.append(rel); internal.append(itn)
    empty = sum(1 for r in out for s in r["steps_list"] if not s["step_caption"])
    name = "benchmark.json" if not empty else "benchmark.partial.json"
    json.dump(out, open(FINAL / name, "w"), ensure_ascii=False, indent=1)
    json.dump(internal, open(FINAL / "final_internal.captioned.json", "w"), ensure_ascii=False, indent=1)
    json.dump({str(k): v for k, v in flags.items() if v}, open(FINAL / "CAPTION_REGEN_flags.json", "w"), indent=1)
    words = [len(c.split()) for v in got.values() for c in v.values()]
    print(f"filled {n_new} captions in {len(got)} samples -> {FINAL / name}; empty captions left: {empty}")
    if words:
        print(f"new captions: mean {sum(words) / len(words):.1f} words, max {max(words)}; "
              f"samples with flags: {sum(1 for v in flags.values() if v)} -> final/CAPTION_REGEN_flags.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("render", "estimate", "test", "build", "submit", "poll", "fetch", "apply"):
        q = sub.add_parser(name)
        q.add_argument("--run", default="recaption")
        q.add_argument("--runs", default="recaption")
        q.add_argument("--ids"); q.add_argument("--ids-file")
        q.add_argument("--effort", default=EFFORT)
        q.add_argument("--frame-width", type=int, default=J.FRAME_WIDTH)
        q.add_argument("--workers", type=int, default=2)
        q.add_argument("--out-tokens", type=int, default=3000)
        q.add_argument("--allow-missing", action="store_true")
        q.add_argument("--feedback", help="judge judgments JSON (feedback round)")
        q.add_argument("--base-runs", default="recaption,recaption_retry", help="earlier recaption runs (feedback round)")
    a = p.parse_args()
    if a.feedback:                                  # before data() is first loaded
        FB.update(feedback=a.feedback, base_runs=a.base_runs)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
