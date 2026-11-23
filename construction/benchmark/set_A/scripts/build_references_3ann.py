"""
Full 3-annotator references: gold + 3 human annotators + qwen35 (interior
boundaries = start second of steps 2..N from the LLM step lists, if present).
Overwrites references.json with the qwen refs added.
"""

import json
import os

BASE = "set_A"
MANIFEST = f"{BASE}/manifest.json"
ANN_DIR = "data/annotations"
ANNOTATORS = ["annotator_1", "annotator_2", "annotator_3"]
# truth-discovery consensus of the three annotators for all 2011 tier-A samples
GOLD = "stable_gold_consensus.json"
QWEN_DIRS = {"qwen35": f"{BASE}/qwen35_step_boundaries"}
OUT = f"{BASE}/references.json"


def mmss(s):
    s = s.strip().strip("<>").strip()
    if ":" not in s:
        return None
    try:
        m, sec = s.split(":")
        return int(m) * 60 + int(sec)
    except ValueError:
        return None


def interior(bs, lo, hi):
    return sorted({b for b in bs if b is not None and lo < b < hi})


def main():
    manifest = {s["sample_id"]: s for s in json.load(open(MANIFEST))}
    human_ann = {a: {x["sample_id"]: x for x in
                     json.load(open(f"{ANN_DIR}/merged_unified_{a}.json"))}
                 for a in ANNOTATORS}
    gold = {g["sample_id"]: g for g in json.load(open(GOLD))}

    refs = {}
    for sid, s in manifest.items():
        lo, hi = s["answer_start_second"], s["answer_end_second"]
        e = {"segment_start_sec": lo, "segment_end_sec": hi, "human": {}}
        for a in ANNOTATORS:
            rec = human_ann[a].get(sid)
            if rec is not None:
                bs = [mmss(st["step_caption_boundary"]) for st in rec.get("steps_list", [])]
                e["human"][a] = interior(bs, lo, hi)
        g = gold.get(sid)
        if g is not None:
            gb = [st["boundary_seconds"] if "boundary_seconds" in st
                  else mmss(st.get("step_caption_boundary", "")) for st in g.get("steps_list", [])]
            e["gold"] = interior(gb, lo, hi)
        else:
            e["gold"] = None
        for name, d in QWEN_DIRS.items():
            fp = f"{d}/sample_{sid}.json"
            if os.path.exists(fp):
                steps = json.load(open(fp)).get("steps_list", [])
                bs = [mmss(st["step_caption_start"]) for st in steps[1:]]
                e[name] = interior(bs, lo, hi)
            else:
                e[name] = None
        refs[str(sid)] = e

    json.dump(refs, open(OUT, "w"), indent=1)
    cov = {k: sum(1 for e in refs.values() if e.get(k) not in (None, {}, []))
           for k in ["gold", "qwen35"]}
    cov["human"] = sum(1 for e in refs.values() if e["human"])
    print(f"3-annotator references: {len(refs)} samples, coverage {cov} -> {OUT}")


if __name__ == "__main__":
    main()
