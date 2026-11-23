"""
The current decision of every benchmark sample after the full judge, in one file (runs/full/routing.json), and the
benchmark id list without the dropped samples. Re-run after any of the inputs changes.

  full + full_retry         the full judge, with its one retry (aggregate.py --run full --retry-run full_retry)
  reject_rejudge       a fresh judgment of the rejects: still demonstration = no -> dropped,
                            otherwise its decision replaces the reject
  HUMAN                     decisions made by a person, which replace the judge's

Each entry: sample_id, tier, decision, source, answer_run (the judge run whose answer the decision uses, None for a
human decision), reasons.

Stage 3, re-fusion of the major samples (writes runs/routing_current.json, opus_fusion/runs/benchmark_ids_current.txt
and runs/STAGES.md; runs/full/routing.json stays the stage-2 routing that opus_refuse.py reads):

  refusion_merged       Opus re-fusion + its one-step rerun, merged: one step in both runs -> dropped;
                            the steps of every kept sample are in its results/
  refusion_rejudge + _retry
                            the fresh judgment of each re-fused sample, which replaces its stage-2 major decision

Usage: python3 build_routing.py
"""

import json
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
FUSION_RUNS = Path(__file__).resolve().parents[2] / "opus_fusion/runs"
FUSION = FUSION_RUNS / "fusion"
MERGED = FUSION_RUNS / "refusion_merged"
REJUDGE = "refusion_rejudge"
DECISIONS = ("accept", "minor", "major", "reject")
HUMAN = {2406: ("accept", "the judge blocked the prompt text (PROHIBITED_CONTENT); checked by hand")}


def main():
    full = {d["sample_id"]: d for d in json.load(open(RUNS / "full/decisions.json"))}
    rejudge = {d["sample_id"]: d for d in json.load(open(RUNS / "reject_rejudge/decisions.json"))}
    out, dropped = [], []
    for sid, d in sorted(full.items()):
        if sid in HUMAN:
            dec, why = HUMAN[sid]
            out.append({"sample_id": sid, "tier": d["tier"], "decision": dec, "source": "human: " + why,
                        "answer_run": None, "reasons": []})
            continue
        if d["decision"] == "reject":
            r = rejudge[sid]
            if r.get("demonstration") == "no":
                dropped.append(sid)
                continue
            d = dict(r, source="reject_rejudge")
        out.append({"sample_id": sid, "tier": d["tier"], "decision": d["decision"],
                    "source": d.get("source", "full + full_retry"), "answer_run": d["answer_run"],
                    "reasons": d.get("reasons", [])})
    json.dump(out, open(RUNS / "full/routing.json", "w"), indent=1)
    (RUNS / "full/dropped_no_demonstration.txt").write_text(",".join(map(str, dropped)))
    (FUSION / "benchmark_ids_after_judge.txt").write_text(",".join(str(x["sample_id"]) for x in out))
    print(f"{len(out)} samples, {len(dropped)} dropped: {dict(Counter(x['decision'] for x in out))}")
    current = after_refuse(out)
    stages(out, dropped, current)


def ids_of(path):
    t = Path(path).read_text().strip()
    return [int(x) for x in t.split(",")] if t else []


def after_refuse(stage2):
    """Stage 3: the re-fused samples take their fresh decision; one step in both re-fusion runs -> dropped."""
    rejudge = {d["sample_id"]: d for d in json.load(open(RUNS / REJUDGE / "decisions.json"))}
    refused, one_step = set(ids_of(MERGED / "refused_ids.txt")), set(ids_of(MERGED / "dropped_one_step_ids.txt"))
    assert refused == set(rejudge), "the re-judged samples differ from the re-fused ones"
    out = []
    for d in stage2:
        sid = d["sample_id"]
        if sid in one_step:
            continue
        if sid in refused:
            r = rejudge[sid]
            d = {"sample_id": sid, "tier": r["tier"], "decision": r["decision"],
                 "source": f"re-fused, {REJUDGE} (+ retry)", "answer_run": r["answer_run"],
                 "reasons": r.get("reasons", []), "stage2_decision": d["decision"]}
        else:
            d = dict(d, stage2_decision=d["decision"])
        out.append(dict(d, steps=f"opus_fusion/runs/{MERGED.name}/results/sample_{sid}.json"))
    assert [x["sample_id"] for x in out] == ids_of(MERGED / "benchmark_ids.txt"), "routing differs from the merged run"
    json.dump(out, open(RUNS / "routing_current.json", "w"), indent=1)
    (FUSION_RUNS / "benchmark_ids_current.txt").write_text(",".join(str(x["sample_id"]) for x in out))
    print(f"after re-fusion: {len(out)} samples, {len(one_step)} dropped (one step twice): "
          f"{dict(Counter(x['decision'] for x in out))}")
    return out


def stages(stage2, dropped_no_demo, current):
    """runs/STAGES.md: how many samples each stage kept, dropped, and how the decisions changed."""
    tier = {}
    for p in (FUSION / "results").glob("sample_*.json"):
        tier[int(p.stem.split("_")[1])] = json.load(open(p))["tier"]
    tiers = sorted(set(tier.values()))
    fused = ids_of(FUSION / "ids.txt")
    judged = ids_of(FUSION / "benchmark_ids.txt")
    one_step_fusion = sorted(set(fused) - set(judged))
    full = json.load(open(RUNS / "full/decisions.json"))
    one_step_refuse = ids_of(MERGED / "dropped_one_step_ids.txt")
    rejudge = json.load(open(RUNS / REJUDGE / "decisions.json"))

    def row(name, xs, note=""):
        c = Counter(tier[x] for x in xs)
        return f"| {name} | {len(xs):,} | " + " | ".join(f"{c[t]:,}" for t in tiers) + f" | {note} |"

    def dec_row(name, ds):
        c = Counter(d["decision"] for d in ds)
        return f"| {name} | {len(ds):,} | " + " | ".join(f"{c[k]:,}" for k in DECISIONS) + " |"

    head = "| Stage | Samples | " + " | ".join(f"Tier {t}" for t in tiers) + " | Note |"
    sep = "|" + "---|" * (len(tiers) + 3)
    dhead = "| Point | Samples | " + " | ".join(DECISIONS) + " |\n|---|---|" + "---|" * len(DECISIONS)
    lines = [
        "# Benchmark: samples per stage", "",
        "Generated by gemini_judge/scripts/build_routing.py.", "",
        "## Samples kept and dropped", "", head, sep,
        row("Opus fusion input", fused),
        row("dropped: one step in fusion and its rerun", one_step_fusion, "one-step rule"),
        row("Gemini judge input", judged),
        row("dropped: no demonstration in judge and fresh judgment", dropped_no_demo, "no-demonstration rule"),
        row("after the judge", [d["sample_id"] for d in stage2]),
        row("re-fused (stage-2 major)", [d["sample_id"] for d in stage2 if d["decision"] == "major"]),
        row("dropped: one step in re-fusion and its rerun", one_step_refuse, "one-step rule"),
        row("current benchmark", [d["sample_id"] for d in current]), "",
        "## Decisions", "", dhead,
        dec_row("Gemini judge, full + retry", full),
        dec_row("after the judge (rejects re-judged, #2406 by hand)", stage2),
        dec_row("re-fused samples, fresh judgment", rejudge),
        dec_row("current benchmark", current), "",
        "## Current decision by stage-2 decision", "", dhead.replace("Point", "Stage-2 decision"),
    ]
    for k in DECISIONS[:3]:
        lines.append(dec_row(k, [d for d in current if d["stage2_decision"] == k]))
    lines += ["", "## Current decisions by tier", "", dhead.replace("Point", "Tier")]
    for t in tiers:
        lines.append(dec_row(t, [d for d in current if d["tier"] == t]))
    (RUNS / "STAGES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
