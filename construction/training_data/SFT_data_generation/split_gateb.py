"""
Split round-2 Gate B failures into two salvage lists.

A "Gate B failure" = the round-1 judge found the question doesn't match the
video (gate_b_question_matches_video == False, or the categorical bullet
"Question topic does not align with video content"). Round-2 regeneration
could not fix these because it can't rewrite the question — so they need a
question-level fix now.

Split by STEP QUALITY, using the round-1 judge scores (the only step scores
available pre-round-2-judging — a proxy, since they scored the round-1
steps; noted for provenance):

  good steps (timeline>=4 AND caption>=4) -> gateb_good.json
        Only the question is wrong. Keep the round-2 steps, regenerate the
        QUESTION only.

  bad steps (otherwise)                   -> gateb_bad.json
        Both are broken. Discard and regenerate question AND steps.

Inputs:
  --round2-dir : gen_round2 (reads step_outputs/sample_*.json = current
                 round-2 records that we will salvage)
  --judge1-dir : judge_round1 (reads regenerate/sample_*.json = round-1
                 verdicts with the Gate B flag + scores)

Outputs (written into --round2-dir):
  gateb_good.json, gateb_bad.json  : lists of round-2 records to salvage.
"""

import argparse
import glob
import json
from pathlib import Path


def is_gate_b_failure(verdict):
    if verdict.get("gate_b_question_matches_video") is False:
        return True
    fb = verdict.get("regeneration_feedback") or []
    return any(("does not align" in b.lower() or
                "topic does not" in b.lower()) for b in fb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round2-dir", required=True,
                    help="gen_round2 dir (has step_outputs/).")
    ap.add_argument("--judge1-dir", required=True,
                    help="judge_round1 dir (has regenerate/).")
    ap.add_argument("--score-threshold", type=int, default=4,
                    help="Min timeline AND caption score for 'good steps'.")
    args = ap.parse_args()

    round2_dir = Path(args.round2_dir)
    judge1_dir = Path(args.judge1_dir)
    r2_outputs = round2_dir / "step_outputs"

    # 1) round-1 verdicts (Gate B flag + scores), keyed by sample_id.
    verdicts = {}
    for p in glob.glob(str(judge1_dir / "regenerate" / "sample_*.json")):
        rec = json.loads(Path(p).read_text(encoding="utf-8"))
        sid = str(rec.get("sample_id"))
        verdicts[sid] = rec.get("judge_verdict", {}) or {}

    # 2) current round-2 records (what we salvage), keyed by sample_id.
    r2 = {}
    for p in glob.glob(str(r2_outputs / "sample_*.json")):
        rec = json.loads(Path(p).read_text(encoding="utf-8"))
        r2[str(rec.get("sample_id"))] = rec

    good, bad = [], []
    n_gateb = 0
    for sid, v in verdicts.items():
        if not is_gate_b_failure(v):
            continue
        n_gateb += 1
        r2rec = r2.get(sid)
        if r2rec is None:
            # Gate B sample that has no round-2 output (failed/dropped) — skip;
            # it's already out of the dataset.
            continue
        ts = v.get("timeline_score")
        cs = v.get("caption_score")
        good_steps = (isinstance(ts, int) and isinstance(cs, int)
                      and ts >= args.score_threshold
                      and cs >= args.score_threshold)
        # attach the round-1 scores for provenance/reference
        entry = dict(r2rec)
        entry["_round1_timeline_score"] = ts
        entry["_round1_caption_score"] = cs
        (good if good_steps else bad).append(entry)

    (round2_dir / "gateb_good.json").write_text(
        json.dumps(good, indent=2, ensure_ascii=False), encoding="utf-8")
    (round2_dir / "gateb_bad.json").write_text(
        json.dumps(bad, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Gate B failures found in round-1 verdicts: {n_gateb}")
    print(f"  with a round-2 record to salvage:        {len(good)+len(bad)}")
    print(f"  good steps (question-only rewrite):      {len(good)} "
          f"-> {round2_dir/'gateb_good.json'}")
    print(f"  bad steps  (full regen: question+steps): {len(bad)} "
          f"-> {round2_dir/'gateb_bad.json'}")
    print(f"\nNote: split uses ROUND-1 step scores as a proxy (round-2 steps "
          f"are not yet judged).")


if __name__ == "__main__":
    main()