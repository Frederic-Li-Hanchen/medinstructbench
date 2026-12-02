"""
Build reference INTERIOR step-boundary sets for the 892 set_BCD samples,
to evaluate visual change-point detection against.

Two reference families:
  human/  -- per annotator listed in the sample's manifest `annotated_by`,
             the interior boundary seconds they marked (a 0-boundary annotation
             is valid: the annotator saw the whole segment as one step).
             Source: data/annotations/merged_unified_{annotator}.json
  qwen/   -- interior boundaries implied by the LLM step lists
             (start second of steps 2..N), for qwen35.

Interior boundary = a cut strictly inside (segment_start, segment_end);
the segment endpoints themselves are NOT boundaries (every method shares them).

Output: visual_change/references.json
  { sample_id: {
      "segment_start_sec", "segment_end_sec",
      "human": { annotator: [sec, ...] },        # only annotators in annotated_by
      "qwen35": [sec, ...] } }

Run from the benchmark/ folder (stdlib only):
  python3 .../visual_change/scripts/build_references.py
"""

import json
import os
import re

BASE = "set_BCD"
MANIFEST = f"{BASE}/manifest.json"
# merged_unified_* is the clean, complete annotation source:
# plain MM:SS boundaries, 0 malformed, coverage matches the manifest annotator
# groups exactly (202/325/365 for 0/1/2 annotators).
ANN_DIR = "data/annotations"
ANN_PATTERN = "merged_unified_{a}.json"
ANNOTATORS = ["annotator_1", "annotator_2", "annotator_3"]
QWEN_DIRS = {"qwen35": f"{BASE}/qwen35_step_boundaries"}
OUT = f"{BASE}/visual_change/references.json"


def mmss_to_sec(s):
    """Parse '<MM:SS>' -> seconds. Returns None for empty/malformed markers."""
    s = s.strip().strip("<>").strip()
    if ":" not in s:
        return None
    try:
        m, sec = s.split(":")
        return int(m) * 60 + int(sec)
    except ValueError:
        return None


def interior(boundaries, lo, hi):
    """Keep strictly-interior, dedup, sort."""
    return sorted({b for b in boundaries if lo < b < hi})


def main():
    manifest = {s["sample_id"]: s for s in json.load(open(MANIFEST))}

    human_ann = {}
    for a in ANNOTATORS:
        human_ann[a] = {x["sample_id"]: x for x in
                        json.load(open(f"{ANN_DIR}/{ANN_PATTERN.format(a=a)}"))}

    qwen = {}
    for name, d in QWEN_DIRS.items():
        qwen[name] = {}
        for sid in manifest:
            fp = f"{d}/sample_{sid}.json"
            if os.path.exists(fp):
                qwen[name][sid] = json.load(open(fp))

    refs = {}
    for sid, s in manifest.items():
        lo = s["answer_start_second"]
        hi = s["answer_end_second"]
        entry = {"segment_start_sec": lo, "segment_end_sec": hi, "human": {}}

        for a in s.get("annotated_by", []):
            rec = human_ann.get(a, {}).get(sid)
            if rec is None:
                continue  # annotator listed but no annotation record
            bs = [mmss_to_sec(st["step_caption_boundary"])
                  for st in rec.get("steps_list", [])]
            bs = [b for b in bs if b is not None]
            entry["human"][a] = interior(bs, lo, hi)

        for name in QWEN_DIRS:
            rec = qwen[name].get(sid)
            if rec is None:
                entry[name] = None
                continue
            steps = rec.get("steps_list", [])
            # interior boundary = start of steps 2..N
            bs = [mmss_to_sec(st["step_caption_start"]) for st in steps[1:]]
            entry[name] = interior(bs, lo, hi)

        refs[sid] = entry

    with open(OUT, "w") as f:
        json.dump({str(k): v for k, v in refs.items()}, f, indent=1)

    # coverage report
    n_human = sum(1 for e in refs.values() if e["human"])
    n_q35 = sum(1 for e in refs.values() if e.get("qwen35") is not None)
    import statistics as st
    hb = [len(v) for e in refs.values() for v in e["human"].values()]
    print(f"samples: {len(refs)}")
    print(f"  with >=1 human annotator: {n_human}")
    print(f"  with qwen35 ref: {n_q35}")
    print(f"  human interior-boundary count per annotator: "
          f"mean {st.mean(hb):.2f}, median {st.median(hb)}, max {max(hb)}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
