#!/usr/bin/env python3
"""
Stage 1 of the ASR + LLM cascade baseline: timestamped transcription with WhisperX.

Transcribes each *full* video referenced by the GT directory once (Whisper
large-v3 + VAD + wav2vec2 forced alignment) and caches the result as
<output-dir>/<video_id>.json.  Clip cropping happens later, per sample, in
run_cascade_inference.py, so one transcript serves every sample of a video.
Word-level timestamps are kept so that segments straddling a clip boundary can
be trimmed precisely; the LLM itself only sees segment-level lines.

Runs in the WhisperX container (docker/docker-whisperx/), not the training image:
WhisperX pins its own torch version.

Usage:
    .venv-whisperx/bin/python baselines/cascade/transcribe_whisperx.py \\
        --gt-dir         data/medinstructbench/test \\
        --video-base-dir data/videos \\
        --output-dir     data/transcripts_whisperx
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path


def find_video(video_id: str, video_base_dir: str) -> str | None:
    """Same lookup as inference/run_qwen25omni.py."""
    flat = os.path.join(video_base_dir, f"{video_id}.mp4")
    if os.path.exists(flat):
        return flat
    for subdir in ("test_dataset", "val_dataset", "train_dataset"):
        path = os.path.join(video_base_dir, subdir, f"{video_id}.mp4")
        if os.path.exists(path):
            return path
    return None


def video_ids_from_gt(gt_dir: str) -> list[str]:
    ids = set()
    for path in Path(gt_dir).glob("*.json"):
        with open(path) as f:
            vid = json.load(f).get("video_id")
        if vid:
            ids.add(vid)
    return sorted(ids)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-dir", required=True, help="GT directory; defines which videos to transcribe.")
    p.add_argument("--video-base-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", default="large-v3", help="Whisper model name (default: large-v3).")
    p.add_argument("--language", default="en",
                   help="Fixed language code (default: en); empty string for auto-detection.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--compute-type", default="float16", help="float16 (GPU) or int8 (CPU tests).")
    p.add_argument("--device", default="cuda")
    p.add_argument("--vad-method", default="pyannote", choices=["pyannote", "silero"])
    p.add_argument("--max-videos", type=int, default=0, help="Cap the number of videos (0 = all).")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import whisperx  # imported late so --help works outside the container

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    language = args.language or None

    video_ids = video_ids_from_gt(args.gt_dir)
    if args.max_videos:
        video_ids = video_ids[:args.max_videos]
    print(f"Videos to transcribe: {len(video_ids)}")

    print(f"Loading Whisper {args.model} ({args.compute_type}, VAD={args.vad_method}) ...")
    model = whisperx.load_model(args.model, args.device, compute_type=args.compute_type,
                                language=language, vad_method=args.vad_method)
    align_cache = {}

    n_done = n_skip = n_err = 0
    for i, vid in enumerate(video_ids, 1):
        out_path = out_dir / f"{vid}.json"
        if out_path.exists() and not args.overwrite:
            n_skip += 1
            continue
        video_path = find_video(vid, args.video_base_dir)
        if video_path is None:
            print(f"[{i}/{len(video_ids)}] [WARN] video not found: {vid}")
            n_err += 1
            continue

        t0 = time.time()
        try:
            audio = whisperx.load_audio(video_path)
            result = model.transcribe(audio, batch_size=args.batch_size, language=language)
            lang = result.get("language", language or "en")
            if lang not in align_cache:
                align_cache[lang] = whisperx.load_align_model(language_code=lang, device=args.device)
            align_model, metadata = align_cache[lang]
            aligned = whisperx.align(result["segments"], align_model, metadata, audio,
                                     args.device, return_char_alignments=False)
            segments = [
                {
                    "start": s.get("start"),
                    "end": s.get("end"),
                    "text": s.get("text", "").strip(),
                    "words": [
                        {k: w[k] for k in ("word", "start", "end") if k in w}
                        for w in s.get("words", [])
                    ],
                }
                for s in aligned["segments"]
            ]
            with open(out_path, "w") as f:
                json.dump({
                    "video_id": vid,
                    "language": lang,
                    "asr_model": f"whisperx/{args.model}",
                    "audio_duration_sec": round(len(audio) / 16000, 2),
                    "segments": segments,
                }, f, indent=1)
            n_done += 1
            print(f"[{i}/{len(video_ids)}] {vid}: {len(segments)} segments "
                  f"({len(audio) / 16000:.0f}s audio, {time.time() - t0:.1f}s)", flush=True)
        except Exception as e:
            n_err += 1
            print(f"[{i}/{len(video_ids)}] [ERROR] {vid}: {type(e).__name__}: {e}", flush=True)
            with open(out_dir / f"{vid}_error.json", "w") as f:
                json.dump({"video_id": vid, "error": f"{type(e).__name__}: {e}"}, f, indent=2)
        finally:
            gc.collect()

    print(f"\nDone: {n_done} transcribed, {n_skip} already present, {n_err} failed → {out_dir}/")


if __name__ == "__main__":
    main()
