import json, glob, argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--round1-accepted", default="SFT_data_generation/judge_round1/accepted")
ap.add_argument("--round2-accepted", default="SFT_data_generation/judge_round2/accepted")
ap.add_argument("--out", default="SFT_data_generation/final_dataset")
args = ap.parse_args()

KEEP = ["sample_id", "video_id", "video_url", "question",
        "answer_start_second", "answer_end_second", "steps_list"]

def clean(rec):
    return {k: rec.get(k) for k in KEEP}

out = Path(args.out)
(out / "samples").mkdir(parents=True, exist_ok=True)

seen, dupes, counts = {}, [], {"round1": 0, "round2": 0}

def ingest(src_dir, tag):
    for p in glob.glob(str(Path(src_dir) / "sample_*.json")):
        rec = json.load(open(p))
        sid = str(rec["sample_id"])
        if sid in seen:
            dupes.append((sid, seen[sid], tag)); continue
        seen[sid] = tag
        slim = clean(rec)
        (out / "samples" / f"sample_{sid}.json").write_text(
            json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")
        counts[tag] += 1

ingest(args.round1_accepted, "round1")
ingest(args.round2_accepted, "round2")

recs = [json.load(open(p)) for p in
        glob.glob(str(out / "samples" / "sample_*.json"))]
recs.sort(key=lambda r: int(r["sample_id"]) if str(r["sample_id"]).isdigit()
          else 0)
json.dump(recs, open(out / "ground_truth.json", "w"),
          indent=2, ensure_ascii=False)

print(f"round-1 accepts: {counts['round1']}")
print(f"round-2 accepts: {counts['round2']}")
print(f"TOTAL: {len(recs)}")
print(f"duplicate sample_ids across rounds: {len(dupes)}")
for d in dupes[:10]: print("  dup:", d)
print(f"\nwrote: {out}/ground_truth.json  and  {out}/samples/")