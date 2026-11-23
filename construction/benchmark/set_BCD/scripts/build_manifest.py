"""
Build the set_BCD manifest: the 893 samples that do NOT have 3 full
human annotations (0/1/2-annotator groups), joined with medvidqa.json
metadata and resolved to local video paths.

Run from the benchmark/ folder:
  python3 set_BCD/scripts/build_manifest.py
"""

import json
import os

SPLIT_DIR = "split_by_annotator_count"
META_PATH = "data/MedVidQA/medvidqa.json"
VIDEO_DIRS = [
    "data/MedVidQA/train_dataset",
    "data/MedVidQA/val_dataset",
    "data/MedVidQA/test_dataset",
]
OUT_PATH = "set_BCD/manifest.json"

GROUPS = ["0_annotators", "1_annotator", "2_annotators"]


def main():
    meta = {m["sample_id"]: m for m in json.load(open(META_PATH))}

    video_paths = {}
    for d in VIDEO_DIRS:
        for f in os.listdir(d):
            if f.endswith(".mp4"):
                video_paths.setdefault(f[:-4], os.path.join(d, f))

    manifest = []
    for group in GROUPS:
        detail = json.load(open(os.path.join(SPLIT_DIR, group, "sample_ids_detail.json")))
        for entry in detail:
            sid = entry["sample_id"]
            m = meta[sid]
            vid = m["video_id"]
            manifest.append({
                "sample_id": sid,
                "annotator_group": group,
                "annotated_by": entry.get("annotated_by", []),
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
    with open(OUT_PATH, "w") as f:
        json.dump(manifest, f, indent=1)

    vids = {s["video_id"] for s in manifest}
    print(f"manifest: {len(manifest)} samples, {len(vids)} unique videos -> {OUT_PATH}")


if __name__ == "__main__":
    main()
