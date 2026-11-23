"""
Time-aligned transcription with WhisperX for the set_BCD samples
(the 412 unique videos backing the 893 samples without 3 full human
annotations).

Transcribes the FULL video (more acoustic/linguistic context for the ASR
and alignment models than cutting to the answer span), producing a
word-level and segment-level time-aligned transcript. Qwen3.5 will later
be pointed at just the answer_start..answer_end window within this
transcript.

Output: transcripts/{video_id}.json  (WhisperX aligned result: segments
with per-word start/end/score, plus language).
Resumable: videos whose output already exists are skipped.

Run from the benchmark/ folder in an environment with whisperx:
  python3 set_BCD/scripts/run_whisperx.py
"""

import argparse
import gc
import json
import os

import torch
import whisperx

MANIFEST_PATH = os.environ.get("BENCH_MANIFEST", "set_BCD/manifest.json")
OUTPUT_DIR = os.environ.get("BENCH_TRANSCRIPTS", "set_BCD/transcripts")
DEVICE = "cuda"
COMPUTE_TYPE = "float16"
BATCH_SIZE = int(os.environ.get("WHISPERX_BATCH_SIZE", 16))
ASR_MODEL = "large-v3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--force-language", type=str, default=None,
                     help="Force this language code for all videos (e.g. 'en'). "
                          "Useful for a retry pass over videos whose language was "
                          "misdetected (e.g. a false 'cy' Welsh detection on English "
                          "audio, which has no alignment model and fails).")
    ap.add_argument("--only", type=str, nargs="*", default=None,
                     help="Only process these specific video_ids (for retrying failures).")
    args = ap.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    manifest = json.load(open(MANIFEST_PATH))

    videos = {}
    for s in manifest:
        videos.setdefault(s["video_id"], s["video_path"])
    video_items = sorted(videos.items())
    if args.only:
        wanted = set(args.only)
        video_items = [(vid, p) for vid, p in video_items if vid in wanted]
    if args.limit:
        video_items = video_items[:args.limit]

    todo = [(vid, p) for vid, p in video_items
            if args.only or not os.path.exists(os.path.join(OUTPUT_DIR, f"{vid}.json"))]
    print(f"{len(video_items)} videos total, {len(todo)} remaining")
    if not todo:
        return

    print(f"Loading WhisperX ASR model ({ASR_MODEL})...")
    asr_model = whisperx.load_model(ASR_MODEL, DEVICE, compute_type=COMPUTE_TYPE)

    align_cache = {}  # language -> (model, metadata)

    errors = []
    for i, (vid, path) in enumerate(todo, 1):
        out_path = os.path.join(OUTPUT_DIR, f"{vid}.json")
        try:
            audio = whisperx.load_audio(path)
            transcribe_kwargs = {"batch_size": BATCH_SIZE}
            if args.force_language:
                transcribe_kwargs["language"] = args.force_language
            result = asr_model.transcribe(audio, **transcribe_kwargs)
            lang = result["language"]

            if lang not in align_cache:
                model_a, metadata = whisperx.load_align_model(language_code=lang, device=DEVICE)
                align_cache[lang] = (model_a, metadata)
            model_a, metadata = align_cache[lang]

            aligned = whisperx.align(result["segments"], model_a, metadata, audio, DEVICE,
                                      return_char_alignments=False)

            out = {
                "video_id": vid,
                "language": lang,
                "segments": aligned["segments"],
            }
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)

            print(f"[{i}/{len(todo)}] {vid}: {len(aligned['segments'])} segments")
        except Exception as e:
            print(f"[{i}/{len(todo)}] {vid}: ERROR {e}")
            errors.append({"video_id": vid, "path": path, "error": str(e)})
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    if errors:
        with open(os.path.join(OUTPUT_DIR, "_errors.json"), "w") as f:
            json.dump(errors, f, indent=1)
        print(f"{len(errors)} errors, see transcripts/_errors.json")


if __name__ == "__main__":
    main()
