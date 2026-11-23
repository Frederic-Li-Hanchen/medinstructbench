"""
Build the 3-annotator manifest: the 2011 samples WITH 3 full human annotations,
joined with medvidqa.json metadata and resolved to local video paths.
Parallel to set_BCD but for the 3_annotators group.

Run from the benchmark/ folder:
  python3 set_A/scripts/build_manifest_3ann.py
"""

import json
import os

SPLIT = "split_by_annotator_count/3_annotators/sample_ids.txt"
DETAIL = "split_by_annotator_count/3_annotators/sample_ids_detail.json"
META_PATH = "data/MedVidQA/medvidqa.json"
VIDEO_DIRS = ["data/MedVidQA/train_dataset", "data/MedVidQA/val_dataset",
              "data/MedVidQA/test_dataset"]
OUT = "set_A/manifest.json"


def main():
    meta = {m["sample_id"]: m for m in json.load(open(META_PATH))}
    detail = {d["sample_id"]: d for d in json.load(open(DETAIL))}
    video_paths = {}
    for d in VIDEO_DIRS:
        for f in os.listdir(d):
            if f.endswith(".mp4"):
                video_paths.setdefault(f[:-4], os.path.join(d, f))

    ids = [int(l) for l in open(SPLIT) if l.strip()]
    manifest = []
    for sid in ids:
        m = meta[sid]
        vid = m["video_id"]
        if vid not in video_paths:
            continue
        manifest.append({
            "sample_id": sid,
            "annotator_group": "3_annotators",
            "annotated_by": detail.get(sid, {}).get("annotated_by", []),
            "question": m["question"],
            "answer_start": m["answer_start"],
            "answer_end": m["answer_end"],
            "answer_start_second": m["answer_start_second"],
            "answer_end_second": m["answer_end_second"],
            "video_length": m["video_length"],
            "video_id": vid,
            "video_path": video_paths[vid],
        })
    manifest.sort(key=lambda x: x["sample_id"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(manifest, open(OUT, "w"), indent=1)
    vids = {s["video_id"] for s in manifest}
    print(f"3-annotator manifest: {len(manifest)} samples, {len(vids)} videos -> {OUT}")


if __name__ == "__main__":
    main()
