"""
Convert accepted-sample step timelines from CLIP-LOCAL time (each clip starts
at 00:00) to ABSOLUTE video time, using the authoritative segment offsets in
the meta file (HealthVidQA_accepted.json).

For each step:  absolute_second = answer_start_second + clip_local_second
where answer_start_second comes from the META file (source of truth), and the
record's own answer times are verified against the meta.

Output: a new folder mirroring the final dataset, with steps_list expressed in
absolute video time. Each step keeps its caption and gains both absolute MM:SS
and absolute integer seconds. A verification log records any mismatches.
"""
import argparse, glob, json
from pathlib import Path


def mmss_to_seconds(s):
    parts = [int(x) for x in str(s).split(":")]
    if len(parts) == 2:
        m, sec = parts; return m * 60 + sec
    if len(parts) == 3:
        h, m, sec = parts; return h * 3600 + m * 60 + sec
    raise ValueError(f"bad timestamp {s!r}")


def seconds_to_mmss(sec):
    sec = int(round(sec))
    if sec >= 3600:
        h, rem = divmod(sec, 3600); m, s = divmod(rem, 60)
        return f"{h:d}:{m:02d}:{s:02d}"
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def _step_field(st, *names):
    """Return the first present key among `names`, else None."""
    for n in names:
        if n in st and st[n] is not None:
            return st[n]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-dir", default="SFT_data_generation/final_dataset",
                    help="Folder with samples/ (clip-local accepted records).")
    ap.add_argument("--meta", default="share/HealthVidQA_accepted.json",
                    help="Authoritative segment meta file.")
    ap.add_argument("--out", default="SFT_data_generation/final_dataset_absolute")
    args = ap.parse_args()

    # 1) load meta -> authoritative offsets keyed by sample_id (as str)
    meta = {}
    for m in json.loads(Path(args.meta).read_text(encoding="utf-8")):
        meta[str(m["sample_id"])] = m

    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    records = []
    warnings = []
    n = 0

    for p in sorted(glob.glob(str(Path(args.final_dir) / "samples" / "sample_*.json"))):
        rec = json.loads(Path(p).read_text(encoding="utf-8"))
        sid = str(rec["sample_id"])

        mrec = meta.get(sid)
        if mrec is None:
            warnings.append({"sample_id": sid, "issue": "not_in_meta"})
            continue

        # authoritative offset from META
        a_start = mrec["answer_start_second"]
        a_end = mrec["answer_end_second"]
        clip_dur = a_end - a_start

        # verify record's own answer times match meta
        if rec.get("answer_start_second") != a_start or \
           rec.get("answer_end_second") != a_end:
            warnings.append({
                "sample_id": sid, "issue": "answer_time_mismatch",
                "record": [rec.get("answer_start_second"),
                           rec.get("answer_end_second")],
                "meta": [a_start, a_end]})
            # meta wins (it is the source of truth)

        # convert steps to absolute
        abs_steps = []
        bad_step = False
        for st in rec.get("steps_list", []):
            raw_start = _step_field(st, "step_caption_start", "step_start_mmss",
                                    "step_start", "start", "start_time")
            raw_end = _step_field(st, "step_caption_end", "step_end_mmss",
                                  "step_end", "end", "end_time")
            caption = _step_field(st, "step_caption", "caption", "text") or ""
            if raw_start is None or raw_end is None:
                bad_step = True
                warnings.append({"sample_id": sid, "issue": "step_missing_times",
                                 "step_keys": list(st.keys())})
                continue
            cl_start = mmss_to_seconds(raw_start)
            cl_end = mmss_to_seconds(raw_end)
            abs_start = a_start + cl_start
            abs_end = a_start + cl_end
            abs_steps.append({
                "step_caption": caption,
                "step_start_second": abs_start,
                "step_end_second": abs_end,
                "step_start_mmss": seconds_to_mmss(abs_start),
                "step_end_mmss": seconds_to_mmss(abs_end),
            })

        if bad_step:
            # record had at least one unparseable step; keep what converted
            pass

        # sanity: clip-local span should run 0..clip_dur
        steps = rec.get("steps_list", [])
        if steps:
            f_raw = _step_field(steps[0], "step_caption_start", "step_start_mmss",
                                "step_start", "start", "start_time")
            l_raw = _step_field(steps[-1], "step_caption_end", "step_end_mmss",
                                "step_end", "end", "end_time")
            if f_raw is not None and l_raw is not None:
                first_cl = mmss_to_seconds(f_raw)
                last_cl = mmss_to_seconds(l_raw)
                if first_cl != 0:
                    warnings.append({"sample_id": sid,
                                     "issue": "first_step_not_zero",
                                     "first_clip_local": first_cl})
                if abs(last_cl - clip_dur) > 2:
                    warnings.append({"sample_id": sid,
                                     "issue": "last_step_end_off",
                                     "last_clip_local": last_cl,
                                     "clip_duration": clip_dur})

        new_rec = {
            "sample_id": rec["sample_id"],
            "video_id": rec.get("video_id"),
            "video_url": rec.get("video_url"),
            "question": rec.get("question"),
            "answer_start_second": a_start,   # from META (authoritative)
            "answer_end_second": a_end,
            "steps_list": abs_steps,
        }
        (out / "samples" / f"sample_{sid}.json").write_text(
            json.dumps(new_rec, indent=2, ensure_ascii=False), encoding="utf-8")
        records.append(new_rec)
        n += 1

    records.sort(key=lambda r: int(r["sample_id"]) if str(r["sample_id"]).isdigit() else 0)
    json.dump(records, open(out / "ground_truth_absolute.json", "w"),
              indent=2, ensure_ascii=False)
    json.dump(warnings, open(out / "verification_warnings.json", "w"),
              indent=2, ensure_ascii=False)

    print(f"converted {n} samples -> {out}/ground_truth_absolute.json")
    print(f"warnings: {len(warnings)}")
    by_issue = {}
    for w in warnings:
        by_issue[w["issue"]] = by_issue.get(w["issue"], 0) + 1
    for k, v in sorted(by_issue.items(), key=lambda x: -x[1]):
        print(f"   {k}: {v}")
    if warnings:
        print(f"   details -> {out}/verification_warnings.json")


if __name__ == "__main__":
    main()