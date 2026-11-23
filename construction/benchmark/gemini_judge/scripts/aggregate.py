"""
Check the judge's answers against the rubric, calculate each rubric's rating (2 / 1 / 0) from the listed
problems, turn the ratings into decisions by fixed rules, and export sheets for human review.

Decisions, from the lowest calculated rating:
  accept  every rubric rated 2. A random --spot-check fraction per tier (default 10%) is re-reviewed blind by humans.
  minor   the lowest rating is 1. Skips re-fusion: a human approves or declines the judge's fixes.
  major   any rubric rated 0, or demonstration = unsure, or the judge failed or its answer is still invalid after the
          retry. Goes to re-fusion with the judge's problems and fixes, then a fresh judgment; a problem that remains
          goes to a human.
  reject  demonstration = no; the rubrics are ignored. Still `no` after a fresh judgment: dropped.

Validity checks, one reason per failed check (any failure -> judge_invalid):
  missing    a rubric is left out although demonstration is yes or unsure
  location   a problem points at a step or boundary that does not exist
  quote      a part of `rule_quote` (parts are split at "...") is in neither the cited rule under this rubric nor
             this rubric's own definitions, or the quote is too short
  evidence   the evidence has no MM:SS time (not needed for Step Completeness, Caption Accuracy and Caption Form),
             or a time outside the segment (+-2 s)
  fix_time   a time fix (Step Completeness, Boundary Timing) has no time, or one outside the segment
  compress   the thinking or note says scores were compressed toward the center, which the prompt never asks

Invalid or failed samples get one retry: `build --run NAME_retry --ids-file runs/NAME/retry_ids.txt`, then
`aggregate.py --run NAME --retry-run NAME_retry`. What is still invalid goes to a human. Several retry runs are
given comma-separated, in order; each replaces only answers that are still failed or invalid.

Usage:
  python3 aggregate.py --run NAME [--retry-run NAME_retry]   decisions + SUMMARY.md
  python3 aggregate.py --run NAME --sheet minor              CSV: listed fixes (also: major, reject)
  python3 aggregate.py --run NAME --sheet spot_check         CSV: blind, the accepted spot-check samples
  python3 aggregate.py --run NAME --sheet audit --ids-file F CSV: blind, one row per audit sample
  python3 aggregate.py --run NAME --compare OTHER            agreement per rubric and per decision
"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import judge_gemini as J
import rubric as R


def load_results(run_dir):
    return {p.stem.replace("sample_", ""): json.load(open(p))
            for p in (run_dir / "results").glob("sample_*.json")}


def spot_check(decisions, frac, seed):
    rng = random.Random(seed)
    out = []
    for tier in "ABCD":
        acc = sorted(d["sample_id"] for d in decisions if d["tier"] == tier and d["decision"] == "accept")
        if acc:
            out += rng.sample(acc, max(1, round(frac * len(acc))))
    return sorted(out)


def steps_text(s):
    return "\n".join(f"{k}. {st['step_start_mmss']}-{st['step_end_mmss']} {st['step_caption']}"
                     for k, st in enumerate(s["steps"], 1))

DECISIONS = ("accept", "minor", "major", "reject")
MMSS = re.compile(r"\b(\d{1,3}):([0-5]\d)\b")
COMPRESS = re.compile(r"(?i)\bcompress(ed|ing)?\b[^.!?\n]{0,40}\b(scor|rat(e|ing)|evaluation|center|centre|middle|extreme)"
                      r"|\b(scores?|ratings?|evaluations?)\b[^.!?\n]{0,30}\bcompress(ed|ion|ing)?\b"
                      r"|compression guidance|due to compression|avoid\w*\s+(the\s+)?(extreme|highest or lowest)"
                      r"|center of the (\S+ )?scale")


def _norm(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _quote_ok(quote, rule_text):
    parts = [_norm(x) for x in re.split(r"\.{2,}|\u2026", quote)]
    parts = [x for x in parts if x]
    return sum(len(x.split()) for x in parts) >= R.MIN_QUOTE_WORDS and all(x in _norm(rule_text) for x in parts)


def _times_ok(text, seg_len):
    return all(-R.TIMING_TOLERANCE_SEC <= int(m) * 60 + int(s) <= seg_len + R.TIMING_TOLERANCE_SEC
               for m, s in MMSS.findall(text))


def validate(j, sample):
    """[(check, message)] for every failed check."""
    n = len(sample["steps"])
    seg_len = sample["hi"] - sample["lo"]
    limit = {"step": n, "boundary": n - 1}
    errs = []
    for r in R.RUBRICS:
        block = j.get(r["id"])
        if block is None:
            errs.append(("missing", r["id"]))
            continue
        for p in block["problems"]:
            at = f"{r['id']} {r['location']} {p['location_id']}"
            if not 1 <= p["location_id"] <= limit[r["location"]]:
                errs.append(("location", f"{at} out of range"))
            allowed = " ".join([r["rules"].get(p["rule"], ""), r["good"], r["small"], r["serious"]])
            if not _quote_ok(p["rule_quote"], allowed):
                errs.append(("quote", f"{at}: not in {p['rule']}: {p['rule_quote'][:80]}"))
            has_time = MMSS.search(p["evidence"]) or r.get("no_evidence_time")
            if not has_time or not _times_ok(p["evidence"], seg_len):
                errs.append(("evidence", f"{at}: no time, or a time outside the segment"))
            if r["fix_time"] and (not MMSS.search(p["suggested_fix"]) or not _times_ok(p["suggested_fix"], seg_len)):
                errs.append(("fix_time", f"{at}: no time, or a time outside the segment"))
    return errs


def decide(sample, res):
    out = {"sample_id": sample["sample_id"], "tier": sample["tier"], "n_steps": len(sample["steps"]),
           "judge_status": res["status"] if res else "missing"}
    if not res or res["status"] != "succeeded":
        return dict(out, decision="major", reasons=["judge_" + out["judge_status"]])
    j = res["judgment"]
    if j["demonstration"] == R.SKIP_RUBRICS:
        return dict(out, decision="reject", reasons=[f"demonstration:{j['demonstration']}"],
                    demonstration=j["demonstration"], n_issues=0, n_serious=0)
    errs = validate(j, sample)
    if COMPRESS.search(f"{res.get('thinking_summary') or ''} {j.get('note') or ''}"):
        errs.append(("compress", "scores compressed toward the center"))
    if errs:
        return dict(out, decision="major", reasons=["judge_invalid"], demonstration=j["demonstration"],
                    validation_errors=[f"{c}: {m}" for c, m in errs], failed_checks=sorted({c for c, _ in errs}))
    ratings = {rid: R.rating_of(j[rid]["problems"]) for rid in R.RUBRIC_IDS}
    low = min(ratings.values())
    decision = "major" if low == 0 or j["demonstration"] == "unsure" else "minor" if low == 1 else "accept"
    reasons = [f"{rid}:{v}" for rid, v in ratings.items() if v < 2]
    if j["demonstration"] != "yes":
        reasons.append(f"demonstration:{j['demonstration']}")
    problems = R.flatten(j)
    return dict(out, decision=decision, ratings=ratings, reasons=reasons, demonstration=j["demonstration"],
                n_issues=len(problems), n_serious=sum(p["severity"] == "serious" for p in problems))


def summary(run_dir, results, decisions, spot):
    L = [f"# Gemini judge - run `{run_dir.name}`\n",
         f"Samples: {len(decisions)} selected, {len(results)} with a judge result.\n",
         "## Decisions by tier\n",
         "| tier | n | " + " | ".join(DECISIONS) + " |",
         "|---|---|" + "---|" * len(DECISIONS)]
    for tier in list("ABCD") + ["all"]:
        ds = [d for d in decisions if tier == "all" or d["tier"] == tier]
        if ds:
            c = Counter(d["decision"] for d in ds)
            L.append(f"| {tier} | {len(ds)} | " + " | ".join(f"{c[k]} ({100 * c[k] / len(ds):.0f}%)" for k in DECISIONS) + " |")

    rated = [d for d in decisions if "ratings" in d]
    L += ["\n## Ratings per rubric (valid answers)\n", "| rubric | 2 | 1 | 0 |", "|---|---|---|---|"]
    for r in R.RUBRICS:
        c = Counter(d["ratings"][r["id"]] for d in rated)
        L.append(f"| {r['name']} | {c[2]} | {c[1]} | {c[0]} |")

    L.append("\n## Following the rules\n")
    bad = [d for d in decisions if "judge_invalid" in d.get("reasons", [])]
    checks = Counter(c for d in bad for c in d["failed_checks"])
    L.append(f"- invalid answers: {len(bad)} of {len(decisions)}"
             + (f" (samples per failed check: {dict(checks)})" if bad else ""))
    cited = Counter(p["rule"] for x in results.values() if x.get("judgment") for p in R.flatten(x["judgment"]))
    L.append("- problems citing each rule: " + ", ".join(f"{k} {cited[k]}" for k in sorted(R.RULES) if k != "S6"))
    never = [k for k in sorted(R.RULES) if k != "S6" and not cited[k]]
    if never:
        L.append(f"- never cited: {', '.join(never)}")
    L.append(f"- demonstration: {dict(Counter(d.get('demonstration', 'none') for d in decisions))}")

    n = Counter(d["decision"] for d in decisions)
    L.append(f"\n## Next steps\n\n{n['major']} samples to re-fuse and judge again, {n['minor']} sets of fixes for a human "
             f"to approve or decline, {n['reject']} rejects to judge again, {len(spot)} accepted samples in the blind "
             "spot-check.")
    L.append(f"\n## Judge status\n\n{dict(Counter(x['status'] for x in results.values()))}\n")
    u = Counter()
    for x in results.values():
        for k, v in (x.get("usage") or {}).items():
            if isinstance(v, int):
                u[k] += v
    if u:
        out_tok = u["candidatesTokenCount"] + u["thoughtsTokenCount"]
        cost = u["promptTokenCount"] / 1e6 * J.PRICE_IN + out_tok / 1e6 * J.PRICE_OUT
        L.append(f"## Tokens\n\nprompt {u['promptTokenCount']:,} | answer {u['candidatesTokenCount']:,} | "
                 f"thinking {u['thoughtsTokenCount']:,}\n\nApprox. Batch API cost: ${cost:,.2f} "
                 f"(${cost / max(len(results), 1):.3f} per sample)\n")
    (run_dir / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def weighted_kappa(a, b):
    """Quadratic-weighted kappa on the ratings 0, 1, 2."""
    n = len(a)
    if not n:
        return float("nan")
    w = lambda x, y: (x - y) ** 2 / 4
    obs = sum(w(x, y) for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    exp = sum(pa[x] * pb[y] * w(x, y) for x in pa for y in pb) / n ** 2
    return 1 - obs / exp if exp else float("nan")


def compare(run_dir, other_dir, decisions):
    other = {d["sample_id"]: d for d in json.load(open(other_dir / "decisions.json"))}
    shared = [(d, other[d["sample_id"]]) for d in decisions if d["sample_id"] in other]
    conf = Counter((a["decision"], b["decision"]) for a, b in shared)
    L = [f"## Agreement with `{other_dir.name}` ({len(shared)} shared samples)\n",
         f"- same decision: {sum(a['decision'] == b['decision'] for a, b in shared)}/{len(shared)}\n",
         f"| {run_dir.name} \\ {other_dir.name} | " + " | ".join(DECISIONS) + " |",
         "|---|" + "---|" * len(DECISIONS)]
    L += [f"| {x} | " + " | ".join(str(conf[(x, y)]) for y in DECISIONS) + " |" for x in DECISIONS]
    L.append("\nDisagreeing samples: " + ", ".join(str(a["sample_id"]) for a, b in shared if a["decision"] != b["decision"]))
    pairs = [(a, b) for a, b in shared if "ratings" in a and "ratings" in b]
    L += [f"\n## Agreement per rubric ({len(pairs)} samples, both valid)\n",
         "| rubric | same rating | weighted kappa |", "|---|---|---|"]
    for r in R.RUBRICS:
        a = [x["ratings"][r["id"]] for x, _ in pairs]
        b = [y["ratings"][r["id"]] for _, y in pairs]
        same = sum(x == y for x, y in zip(a, b))
        L.append(f"| {r['name']} | {same}/{len(pairs)} | {weighted_kappa(a, b):.2f} |")
    p = run_dir / f"AGREEMENT_{other_dir.name}.md"
    p.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def write_sheet(run_dir, samples, results, decisions, mode, ids):
    rows = []
    dec = {str(d["sample_id"]): d for d in decisions}
    for sid in sorted(ids, key=int):
        s, d = samples[sid], dec.get(sid, {})
        j = (results.get(sid) or {}).get("judgment") or {}
        base = {"sample_id": sid, "tier": s["tier"], "video_url": s["video_url"], "question": s["question"],
                "segment": f"{J.mmss(s['lo'])}-{J.mmss(s['hi'])}", "steps": steps_text(s)}
        if mode in ("audit", "spot_check"):       # blind: one row per sample, judge hidden
            rows.append(dict(base, human_demonstration="", **{f"human_{rid}": "" for rid in R.RUBRIC_IDS}, human_note=""))
            continue
        head = dict(base, judge_decision=d.get("decision", ""), judge_reasons="; ".join(d.get("reasons", [])),
                    judge_note=J.to_full(j.get("note", ""), s["lo"]))
        if mode == "reject":
            rows.append(dict(head, human_confirm_reject=""))   # yes / no (then: the decision instead)
            continue
        problems = R.flatten(j) if j else [{}]
        for k, p in enumerate(problems or [{}]):
            row = dict(head) if k == 0 else {"sample_id": sid}
            row.update(rubric=p.get("rubric", ""), location=f"{p.get('location', '')} {p.get('location_id', '')}".strip(),
                       rule=p.get("rule", ""), severity=p.get("severity", ""),
                       evidence=J.to_full(p.get("evidence", ""), s["lo"]),
                       suggested_fix=J.to_full(p.get("suggested_fix", ""), s["lo"]),
                       human_action="", human_fix="")     # kept suggestion / edited it / own fix / no change needed
            rows.append(row)
    if not rows:
        print("no rows"); return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    p = run_dir / f"human_sheet_{mode}.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--retry-run", default="", help="results of the one retry, for the invalid or failed samples")
    ap.add_argument("--sheet", choices=["minor", "major", "reject", "spot_check", "audit"])
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--spot-check", type=float, default=0.10, help="fraction of accepted samples per tier")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", default="", help="another judge run")
    a = ap.parse_args()
    run_dir = J.RUNS / a.run
    J.use_fusion_of(run_dir)
    samples = J.load_samples()
    results = load_results(run_dir)
    judged = sorted(json.load(open(run_dir / "request_meta.json")), key=int)
    decisions = [decide(samples[sid], results.get(sid)) for sid in judged]
    failed = [str(d["sample_id"]) for d in decisions
              if d["judge_status"] != "succeeded" or "judge_invalid" in d["reasons"]]
    answer_run = {sid: a.run for sid in judged}       # the run whose answer each decision uses
    if a.retry_run:
        for rr in a.retry_run.split(","):
            retried = load_results(J.RUNS / rr)
            results.update({sid: retried[sid] for sid in failed if sid in retried})
            answer_run.update({sid: rr for sid in failed if sid in retried})
            decisions = [decide(samples[sid], results.get(sid)) for sid in judged]
            failed = [str(d["sample_id"]) for d in decisions
                      if d["judge_status"] != "succeeded" or "judge_invalid" in d["reasons"]]
    else:
        (run_dir / "retry_ids.txt").write_text(",".join(failed))
    for d in decisions:
        d["answer_run"] = answer_run[str(d["sample_id"])]
    json.dump(decisions, open(run_dir / "decisions.json", "w"), indent=1)
    for k in ("minor", "major", "reject"):
        pool = sorted((d for d in decisions if d["decision"] == k),
                      key=lambda d: (d.get("demonstration", "yes") == "yes",      # demonstration unsure first
                                     -d.get("n_serious", 0), -d.get("n_issues", 0), d["sample_id"]))
        json.dump(pool, open(run_dir / f"{k}.json", "w"), indent=1)
    spot = spot_check(decisions, a.spot_check, a.seed)
    json.dump(spot, open(run_dir / "spot_check.json", "w"))
    summary(run_dir, results, decisions, spot)
    if a.compare:
        compare(run_dir, J.RUNS / a.compare, decisions)
    if a.sheet in ("minor", "major", "reject"):
        write_sheet(run_dir, samples, results, decisions, a.sheet,
                    [str(d["sample_id"]) for d in decisions if d["decision"] == a.sheet])
    elif a.sheet == "spot_check":
        write_sheet(run_dir, samples, results, decisions, "spot_check", [str(x) for x in spot])
    elif a.sheet == "audit":
        if not a.ids_file:
            raise SystemExit("--sheet audit needs --ids-file (the audit samples)")
        write_sheet(run_dir, samples, results, decisions, "audit",
                    [x for x in Path(a.ids_file).read_text().replace(",", "\n").split() if x])


if __name__ == "__main__":
    main()
