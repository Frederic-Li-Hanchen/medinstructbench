"""
Re-fusion: Opus fuses the major samples again, from its own first run and the LLM judge's review.

The prompt follows opus_fuse.py: the same model settings, frames and transcript cut exactly to the segment, step
definition, caption rules and output fields. What changes is the input that the candidates were:
  * Opus's own first run (fusion), told as its first run: interior boundaries F1, F2, ... with the captions
  * the review by the LLM judge (Gemini), told as an LLM judge's review: problems J1, J2, ... with the check, the
    rule cited, where, the reason (what was seen or heard) and the suggested fix. Severity and decision not shown.
Opus decides the final boundaries itself under the rules: keep or move a first-run boundary, follow a judge
suggestion, or insert one; it accounts for every first-run boundary it does not keep and answers every judge item.

The judge applies three clarifications of the rules that are in its rubric (gemini_judge/scripts/rubric.py),
not in the rules themselves. Its reasons rest on them, so Opus gets them too (JUDGE_NOTES, the judge's wording). The
first fusion prompt stays as it was.

Which samples: decision = major in gemini_judge/runs/full/routing.json (build_routing.py). Each sample's judge
items come from the answer its decision uses (`answer_run`: the first pass, the retry, or the reject re-judge).

One-step results (the same rule as for the first fusion): a sample that re-fusion leaves with one step
is re-fused once more with the same input (`onestep` lists them); still one step -> dropped, otherwise the second
result is used.

After re-fusion: `merge` writes a fusion run with every benchmark sample, the re-fused steps replacing the old ones,
for a fresh, blind Gemini judgment (JUDGE_FUSION_RUN=<merged run> in judge_gemini.py, --ids-file the re-fused ids).
Anything still flagged goes to a human. One round only.

Usage (ANTHROPIC_API_KEY set for submit / poll / fetch):
  python3 opus_refuse.py render --ids 2,16              prompts to opus_fusion/render_refuse/, no API
  python3 opus_refuse.py build  --run refusion [--sample 50 | --ids ...]
  python3 opus_refuse.py submit | poll | fetch | summarize --run refusion
  python3 opus_refuse.py onestep --run refusion    -> runs/refusion/one_step_ids.txt
  python3 opus_refuse.py build  --run refusion_onestep --ids $(cat .../one_step_ids.txt)
  python3 opus_refuse.py merge  --run refusion,refusion_onestep --out fusion_refused
"""

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter

import opus_fuse as F

J = F.J
GEMINI = F.B / "gemini_judge"
sys.path.insert(0, str(GEMINI / "scripts"))
import rubric as R          # noqa: E402  (rubric names, flatten, the judge's wording)

ROUTING = GEMINI / "runs/full/routing.json"
BASE_RUN = "fusion"
BENCH_IDS = F.RUNS / BASE_RUN / "benchmark_ids_after_judge.txt"
REFUSE = ("major",)

# The judge's clarifications, word for word from its rubric (checked below).
JUDGE_NOTES = [
    "The return of one movement (lowering after raising, straightening after bending) is part of that movement's step.",
    "A caption may leave out actions, details or tips: what it leaves out is not a problem.",
    "An action or position that is present in the time range counts as shown, even if it began earlier.",
]
assert all(n in R.render_cards() for n in JUDGE_NOTES)

# Each judge item is written in plain terms: where it is, the judge's reason, and its suggested fix, named by what
# it changes. The judge's rubric names and rule labels (S1, C2) are not shown: they are not in this prompt.
FIX_LABEL = {
    "step_completeness": "Suggested new boundary",
    "step_validity": "Suggested fix",
    "boundary_timing": "Suggested boundary time",
    "caption_accuracy": "Suggested caption",
    "caption_form": "Suggested caption",
}
assert set(FIX_LABEL) == set(R.RUBRIC_IDS)


ORIGINS = [("first_run", "A boundary of your first run, kept or moved; cite it in `first_run_ids`."),
           ("judge", "A boundary the judge suggests and your first run does not have; cite the item in `judge_ids`."),
           ("inserted", "Neither your first run nor the judge has it.")]
JUDGE_RESPONSES = [("adopted", "The final steps follow the suggestion."),
                   ("not_adopted", "The video does not support it, or it asks for something the definition does not."),
                   ("cannot_tell", "The frames and transcript do not let you decide.")]

SYSTEM_PROMPT = f"""You are producing the ground-truth steps for a benchmark of medical instructional videos: the step boundaries and a caption for every step.

Each sample is a question and the segment of a video that answers it. You receive the segment as frames sampled at 1 frame per second, each labelled with its time in the full video, together with a time-stamped transcript of the speech in the segment. {F.SEGMENT_ONLY} Treat the frames and the transcript together as the video. You also receive your own first run on this sample and a review of that run by an LLM judge. Decide the final step boundaries of the segment under the step definition below, using what the video shows and says as the final authority, then caption each step. Times are absolute positions in the full video, written MM:SS.

## The step definition

{F.STEP_DEFINITION}

## How the judge applied the definition

The judge applied the definition and the caption rules with these clarifications; apply them in the same way:
{chr(10).join(f"- {n}" for n in JUDGE_NOTES)}

## Your first run and the judge's review

Your first run gives its interior boundaries as F1, F2, ... and the caption of each step. The LLM judge watched the segment with its audio and lists the problems it found in your first run as J1, J2, ...: the step or boundary it is about, its reason (what it saw or heard, and when), and its suggested fix. Your first run and the judge can both be wrong. Treat both as hypotheses and judge each one by what the video shows and says. A boundary may sit at a slightly different time from where the next step first appears; then place it at that first appearance.

## What to return

Return every interior boundary (not the segment start or end), in time order. For each:
- `t`: the boundary time, MM:SS.
- `first_run_ids`: the first-run boundary or boundaries (F numbers, as integers) this boundary corresponds to; an empty list if none.
- `judge_ids`: the judge item(s) (J numbers, as integers) this boundary follows; an empty list if none.
- `origin`:
{F.labels_md(ORIGINS)}
- `insert_reason`: why the step begins here, when `origin` is `judge` or `inserted`; `not_inserted` for a first-run boundary:
{F.labels_md(F.INSERT_REASONS)}
- `onset_modality`: what marks the start of the step that begins here:
{F.labels_md(F.ONSET)}
- `step_caption`: the caption of the step that begins at this boundary and runs to the next boundary (or to the segment end).
- `evidence`: what is heard (quote the words) or seen at that time.

Then list each first-run boundary you did not keep, with a reason:
{F.labels_md(F.REJECT_REASONS)}

Then answer every judge item, in `judge_responses`: its `judge_id`, a `response`, and `evidence`, what is heard (quote the words) or seen, and when.
{F.labels_md(JUDGE_RESPONSES)}

`first_step_caption` is the caption of the first step, from the segment start to the first boundary (or to the segment end if there is no boundary). In `note`, give one or two sentences on anything a reviewer should know.

## Captions

**Caption Generation**:
{F.CAPTION_RULES}"""

USER_TEMPLATE = """**Question the video answers:** "{question}"
**Answer segment:** {seg_start} to {seg_end}. The frames above cover it at 1 frame per second.

**Your first run:**
{first_run_block}

**The LLM judge's review of your first run:**
{judge_block}

**Time-stamped transcript of the speech in the segment:**
{transcript}

Decide the step boundaries of this segment under the step definition, caption every step, account for every first-run boundary you do not keep, and answer every judge item."""


def output_schema():
    enum = lambda pairs: {"type": "string", "enum": [n for n, _ in pairs]}
    s = {"type": "string"}
    ints = {"type": "array", "items": {"type": "integer"}}
    boundary = {
        "type": "object",
        "properties": {"t": s, "first_run_ids": ints, "judge_ids": ints, "origin": enum(ORIGINS),
                       "insert_reason": enum(F.INSERT_REASONS), "onset_modality": enum(F.ONSET),
                       "step_caption": s, "evidence": s},
        "required": ["t", "first_run_ids", "judge_ids", "origin", "insert_reason", "onset_modality", "step_caption",
                     "evidence"],
        "additionalProperties": False,
    }
    dropped = {"type": "object", "properties": {"first_run_id": {"type": "integer"}, "reason": enum(F.REJECT_REASONS)},
               "required": ["first_run_id", "reason"], "additionalProperties": False}
    response = {"type": "object", "properties": {"judge_id": {"type": "integer"}, "response": enum(JUDGE_RESPONSES),
                                                 "evidence": s},
                "required": ["judge_id", "response", "evidence"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"first_step_caption": s, "boundaries": {"type": "array", "items": boundary},
                           "dropped_first_run": {"type": "array", "items": dropped},
                           "judge_responses": {"type": "array", "items": response}, "note": s},
            "required": ["first_step_caption", "boundaries", "dropped_first_run", "judge_responses", "note"],
            "additionalProperties": False}


def validate(fusion, meta):
    """Flags only; nothing is dropped here. Returns (boundaries with t_sec, flags, first-run boundaries not
    accounted for). Replaces opus_fuse.validate for this script (it checks candidates)."""
    flags, out, prev = [], [], None
    n_first, n_judge = meta["n_first_run"], meta["n_judge"]
    for b in fusion["boundaries"]:
        t, f = F.sec(b["t"]), []
        if t is None or not (meta["lo"] < t < meta["hi"]):
            f.append("outside_segment")
        if prev is not None and t is not None and t <= prev:
            f.append("not_increasing")
        if any(not 1 <= i <= n_first for i in b["first_run_ids"]):
            f.append("unknown_first_run_id")
        if any(not 1 <= i <= n_judge for i in b["judge_ids"]):
            f.append("unknown_judge_id")
        if b["origin"] == "first_run" and not b["first_run_ids"]:
            f.append("first_run_without_id")
        if b["origin"] == "judge" and not b["judge_ids"]:
            f.append("judge_without_id")
        if (b["origin"] == "first_run") != (b["insert_reason"] == "not_inserted"):
            f.append("insert_reason_mismatch")
        out.append(dict(b, t_sec=t, flags=sorted(set(f))))
        flags += f
        prev = t if t is not None else prev
    kept = {i for b in fusion["boundaries"] for i in b["first_run_ids"]}
    unaccounted = sorted(set(range(1, n_first + 1)) - kept - {d["first_run_id"] for d in fusion["dropped_first_run"]})
    if unaccounted:
        flags.append("unaccounted_first_run")
    if set(range(1, n_judge + 1)) - {r["judge_id"] for r in fusion["judge_responses"]}:
        flags.append("unanswered_judge_items")
    caps = [fusion["first_step_caption"]] + [b["step_caption"] for b in fusion["boundaries"]]
    if any(not c.strip() for c in caps):
        flags.append("empty_caption")
    return out, sorted(set(flags)), unaccounted


def to_full(text, lo):
    """The judge works in segment time; the frames and steps here are in full-video time."""
    return re.sub(r"\b(\d{1,3}):([0-5]\d)\b", lambda m: J.mmss(int(m[1]) * 60 + int(m[2]) + lo), text or "")


def routing():
    return {str(d["sample_id"]): d for d in json.load(open(ROUTING))}


def judge_items(sid, route):
    """The judge's problems for a sample, from the answer its decision uses."""
    run = route[sid]["answer_run"]
    if not run:
        return []
    j = json.load(open(GEMINI / "runs" / run / "results" / f"sample_{sid}.json")).get("judgment") or {}
    return R.flatten(j) if j.get("demonstration") != R.SKIP_RUBRICS else []


def base_steps(sid):
    return json.load(open(F.RUNS / BASE_RUN / "results" / f"sample_{sid}.json"))["steps"]


def first_run_block(steps):
    L = [f"Step 1: {steps[0]['step_start_mmss']}-{steps[0]['step_end_mmss']} \"{steps[0]['step_caption']}\""]
    for k, s in enumerate(steps[1:], 1):
        L.append(f"F{k}: {s['step_start_mmss']}")
        L.append(f"Step {k + 1}: {s['step_start_mmss']}-{s['step_end_mmss']} \"{s['step_caption']}\"")
    return "\n".join(L) + "\n(Cite first-run boundaries by their number: F2 is first_run_id 2.)"


def where(c, steps):
    k = c["location_id"]
    if c["location"] == "step" and 1 <= k <= len(steps):
        return f"Step {k} ({steps[k - 1]['step_start_mmss']}-{steps[k - 1]['step_end_mmss']})"
    if c["location"] == "boundary" and 1 <= k < len(steps):
        return f"F{k} ({steps[k]['step_start_mmss']})"
    return f"{c['location']} {k}"


def as_first_run(text, lo):
    """The judge's times in full-video time, and its boundary k as Fk (the name in this prompt)."""
    return re.sub(r"\b[Bb]oundar(?:y|ies) (\d+)\b", r"F\1", to_full(text, lo))


def judge_block(items, steps, lo):
    if not items:
        return "(no problems listed)"
    L = []
    for k, c in enumerate(items, 1):
        fix = as_first_run(c["suggested_fix"], lo)
        L.append(f"- J{k}, {where(c, steps)}: {as_first_run(c['evidence'], lo)}"
                 + (f" {FIX_LABEL[c['rubric']]}: {fix}" if fix else ""))
    return "\n".join(L) + "\n(Cite judge items by their number: J3 is judge_id 3.)"


def build_params_for(route):
    def build_params(sid, effort=F.EFFORT, width=J.FRAME_WIDTH, keep=False):
        rec = F.build_candidates(sid)          # question, segment, tier, video; the candidates are not shown
        lo, hi = rec["lo"], rec["hi"]
        frames = F.segment_frames(sid, rec["tier"], lo, hi, width)
        if not frames:
            raise RuntimeError("no decodable frames")
        steps, items = base_steps(sid), judge_items(sid, route)
        content = []
        for t, data in frames:
            content.append({"type": "text", "text": f"Frame at {J.mmss(t)}:"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": J.base64.standard_b64encode(data).decode()}})
        content.append({"type": "text", "text": USER_TEMPLATE.format(
            question=rec["question"], seg_start=J.mmss(lo), seg_end=J.mmss(hi),
            first_run_block=first_run_block(steps), judge_block=judge_block(items, steps, lo),
            transcript=F.transcript_text(rec["video_id"], lo, hi))})
        params = {
            "model": F.MODEL, "max_tokens": F.MAX_TOKENS,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": output_schema()}},
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
        }
        meta = {"n_frames": len(frames), "tier": rec["tier"], "lo": lo, "hi": hi, "video_id": rec["video_id"],
                "n_first_run": len(steps) - 1, "n_judge": len(items), "answer_run": route[sid]["answer_run"],
                "base_run": BASE_RUN}
        return (params, meta, frames) if keep else (params, meta)
    return build_params


def refuse_ids(route):
    """(major samples with judge items, major samples without any)."""
    major = sorted((s for s, d in route.items() if d["decision"] in REFUSE), key=int)
    with_items = [s for s in major if judge_items(s, route)]
    return with_items, [s for s in major if s not in set(with_items)]


def cmd_summarize(a):
    run = F.RUNS / a.run
    res = [json.load(open(p)) for p in sorted((run / "results").glob("sample_*.json"))]
    ok = [r for r in res if r["status"] == "succeeded"]
    B_ = [b for r in ok for b in r["fusion"]["boundaries"]]
    steps_of = lambda st: [(s["step_start"], s["step_end"], s["step_caption"]) for s in st]
    changed = [r for r in ok if steps_of(r["steps"]) != steps_of(base_steps(r["sample_id"]))]
    n_first = sum(len(base_steps(r["sample_id"])) - 1 for r in ok)
    kept = sum(len({i for b in r["fusion"]["boundaries"] for i in b["first_run_ids"]}) for r in ok)
    L = [f"# Opus re-fusion - run `{a.run}`\n",
         f"Samples {len(res)}: {dict(Counter(r['status'] for r in res))}\n",
         f"- boundaries {len(B_)} (first run {n_first}); first-run boundaries kept or moved {kept}",
         "- origin: " + ", ".join(f"{k} {v}" for k, v in Counter(b["origin"] for b in B_).most_common()),
         "- first-run boundaries dropped, by reason: " + ", ".join(
             f"{k} {v}" for k, v in Counter(d["reason"] for r in ok for d in r["fusion"]["dropped_first_run"]).most_common()),
         "- judge items: " + ", ".join(
             f"{k} {v}" for k, v in Counter(x["response"] for r in ok for x in r["fusion"]["judge_responses"]).most_common()),
         f"- samples changed: {len(changed)} of {len(ok)}; now one step: {sum(len(r['steps']) < 2 for r in ok)}",
         "- validity flags: " + (", ".join(f"{k} {v}" for k, v in Counter(f for r in ok for f in r["flags"]).most_common())
                                or "none")]
    words = [len(st["step_caption"].split()) for r in ok for st in r["steps"]]
    if words:
        L.append(f"- captions: {len(words)}, {sum(words) / len(words):.1f} words on average")
    u = Counter()
    for r in ok:
        for k, v in (r.get("usage") or {}).items():
            if isinstance(v, int):
                u[k] += v
    if u:
        L.append(f"- tokens: input {u['input_tokens']:,}, output {u['output_tokens']:,} "
                 f"(~${u['input_tokens']/1e6*J.PRICE_IN + u['output_tokens']/1e6*J.PRICE_OUT:,.2f} at batch prices)")
    (run / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_onestep(a):
    run = F.RUNS / a.run
    ids = sorted((str(r["sample_id"]) for r in map(lambda p: json.load(open(p)), (run / "results").glob("sample_*.json"))
                  if r["status"] == "succeeded" and len(r["steps"]) < 2), key=int)
    (run / "one_step_ids.txt").write_text(",".join(ids))
    print(f"{len(ids)} one-step result(s) -> {run}/one_step_ids.txt: {','.join(ids)}")


def cmd_merge(a):
    """A fusion run with every benchmark sample. For each sample the result of the last re-fusion run that has it is
    used when it succeeded without a hard validity flag; the first-run steps otherwise. A sample with one step in two
    runs is dropped; one step in a single run means its second run is missing (`onestep`), so it keeps its old steps."""
    hard = {"outside_segment", "not_increasing", "empty_caption"}
    runs, out = a.run.split(","), F.RUNS / a.out
    if out.exists():
        raise SystemExit(f"{out} exists")
    (out / "results").mkdir(parents=True)
    ids = BENCH_IDS.read_text().split(",")
    replaced, kept, dropped, missing_rerun = [], [], [], []
    for sid in ids:
        found = [p for p in (F.RUNS / r / "results" / f"sample_{sid}.json" for r in runs) if p.exists()]
        res = [json.load(open(p)) for p in found]
        one = sum(r["status"] == "succeeded" and len(r["steps"]) < 2 for r in res)
        if one >= 2:
            dropped.append(sid)
            continue
        r, p = (res[-1], found[-1]) if res else (None, None)
        if r and r["status"] == "succeeded" and not hard & set(r["flags"]) and len(r["steps"]) >= 2:
            shutil.copy(p, out / "results" / p.name)
            replaced.append(sid)
        else:
            shutil.copy(F.RUNS / BASE_RUN / "results" / f"sample_{sid}.json", out / "results")
            if r:
                (missing_rerun if one else kept).append(sid)
    for name, xs in (("benchmark_ids", [x for x in ids if x not in set(dropped)]), ("refused_ids", replaced),
                     ("refuse_failed_ids", kept), ("dropped_one_step_ids", dropped), ("one_step_no_rerun_ids", missing_rerun)):
        (out / f"{name}.txt").write_text(",".join(xs))
    json.dump({"base_run": BASE_RUN, "refuse_runs": runs, "n": len(ids) - len(dropped), "n_refused": len(replaced),
               "n_refuse_failed": len(kept), "n_dropped_one_step": len(dropped), "n_one_step_no_rerun": len(missing_rerun)},
              open(out / "config.json", "w"), indent=1)
    print(f"{len(ids) - len(dropped)} samples -> {out}: {len(replaced)} re-fused, {len(kept)} kept their first-run steps "
          f"(failed or flagged), {len(dropped)} dropped (one step twice), {len(missing_rerun)} one step without a rerun yet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["render", "build", "submit", "poll", "fetch", "summarize", "onestep", "merge"])
    ap.add_argument("--run", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--ids", default=""); ap.add_argument("--sample", type=int, default=0,
                                                          help="a random pilot of this many re-fusable samples")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--effort", default=F.EFFORT)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--batch-dir", default="")
    a = ap.parse_args()
    a.frame_width, a.ids_file, a.pilot_per_tier = J.FRAME_WIDTH, "", 0
    if a.cmd == "merge":
        return cmd_merge(a)
    if a.cmd == "onestep":
        return cmd_onestep(a)
    if a.cmd == "summarize":
        return cmd_summarize(a)
    route = routing()
    F.SYSTEM_PROMPT, F.build_params, F.output_schema, F.validate = (
        SYSTEM_PROMPT, build_params_for(route), output_schema, validate)
    if a.cmd in ("render", "build") and not a.ids:
        todo, none = refuse_ids(route)
        print(f"major: {len(todo) + len(none)}; with judge items: {len(todo)}; without (to a human): {len(none)} "
              f"{','.join(none)}")
        if a.sample:
            todo = sorted(random.Random(a.seed).sample(todo, a.sample), key=int)
        a.ids = ",".join(todo)
    if a.cmd == "render":
        d = F.OUT / "render_refuse"; d.mkdir(parents=True, exist_ok=True)
        (d / "system_prompt.md").write_text(SYSTEM_PROMPT)
        (d / "output_schema.json").write_text(json.dumps(output_schema(), indent=1))
        for sid in a.ids.split(","):
            params, meta, _ = F.build_params(sid, a.effort, a.frame_width, keep=True)
            (d / f"sample_{sid}.md").write_text(params["messages"][0]["content"][-1]["text"])
            print(f"sample {sid}: {meta['n_frames']} frames, {meta['n_first_run']} first-run boundaries, "
                  f"{meta['n_judge']} judge items -> {d}/sample_{sid}.md")
    else:
        {"build": F.cmd_build, "submit": F.cmd_submit, "poll": F.cmd_poll, "fetch": F.cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
