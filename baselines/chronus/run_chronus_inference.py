#!/usr/bin/env python3
"""
ChronusOmni baseline (Chen et al., 2025): zero-shot audio-visual dense captioning on the test clips.

Wraps the official code (https://github.com/YJCX330/Chronus, cloned into
third_party/Chronus) and the released checkpoint, runs it on each test *clip*
(video frames and audio restricted to [segment_start, segment_end]) and writes
predictions in the same format as the Omni inference, so that
compute_evaluation_metrics.py works unchanged.

Faithful to the official inference script (inference/eval.py):
  * the same environment settings, set before importing the package (resolutions,
    FORCE_NO_DOWNSAMPLE, and LOAD_VISION_EARLY — without it the vision encoder is
    rebuilt uninitialised after the checkpoint is loaded)
  * official loader (audio encoders rebuilt from the original Whisper large-v3 and
    BEATs files), model cast to bf16
  * 64 uniformly sampled frames with "second{t}" timestamps, any-res video processing
  * audio at 16 kHz in 30 s Whisper chunks (max 20), qwen_1_5 template with
    <speech><image>, greedy decoding, max 1024 new tokens
Adaptation for this benchmark: frames and audio are taken from the clip only, with
clip-relative timestamps; predicted times are clamped to the clip and shifted back
to absolute video time.

Prompt variants (--prompt-variant):
  * native (default): ChronusOmni's LongVALE dense-captioning question
    (data/test/longvale_test_captioning.json), answered as "From second{a} to second{b}, ..."
  * native_question: the sample's question, then the native instruction
  * v4: the paper's prompt (audio-visual variant, JSON output; training/prompts.py)

ChronusOmni uses audio and video: compare it with the a+v Omni configuration.
Runs in the isolated environment .venv-chronus/ (Python 3.10, torch 2.3 cu118,
transformers 4.49, flash-attn 2.6).

Usage:
    .venv-chronus/bin/python baselines/chronus/run_chronus_inference.py \\
        --gt-dir         data/medinstructbench/test \\
        --video-base-dir data/videos_h264 \\
        --model-path     hf_weights/ChronusOmni \\
        --output-dir     output/chronusomni
"""

import os

# Official environment settings (inference/eval.py) — must be set before importing chronus.
for _k, _v in {
    "LOWRES_RESIZE": "384x32", "HIGHRES_BASE": "0x32", "VIDEO_RESIZE": "0x64",
    "VIDEO_MAXRES": "448", "VIDEO_MINRES": "288", "MAXRES": "1536", "MINRES": "0",
    "FORCE_NO_DOWNSAMPLE": "1", "LOAD_VISION_EARLY": "1", "PAD2STRIDE": "1",
}.items():
    os.environ[_k] = _v

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from decord import VideoReader, cpu  # noqa: E402
from PIL import Image  # noqa: E402

PAD_TOKEN_ID = 151643  # as in inference/eval.py
SAMPLE_RATE = 16000
CHUNK_LIM = 480000     # 30 s Whisper chunks
MAX_CHUNKS = 20

EVENT_RE = re.compile(
    r"from\s*second\s*\{?\s*([\d.]+)\s*\}?\s*(?:to|-)\s*second\s*\{?\s*([\d.]+)\s*\}?\s*[,:.]?\s*(.*?)"
    r"(?=\s*from\s*second|\Z)",
    flags=re.IGNORECASE | re.DOTALL,
)


# =========================================================================
# Helpers
# =========================================================================

def timestamp_to_seconds(ts: str) -> float:
    m, s = ts.strip().split(":")
    return int(m) * 60 + int(s)


def sec_to_mmss(total_sec: float) -> str:
    s = round(total_sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def find_video(video_id: str, base_dirs: list[str]) -> str | None:
    """Search the base dirs in order (flat layout, then MedVidQA split subdirs)."""
    for base in base_dirs:
        for path in [os.path.join(base, f"{video_id}.mp4")] + [
            os.path.join(base, sub, f"{video_id}.mp4") for sub in ("test_dataset", "val_dataset", "train_dataset")
        ]:
            if os.path.exists(path):
                return path
    return None


def _shared_prompts():
    """The paper's prompt (training/prompts.py): plain string building, importable in every
    baseline environment. Returns create_prompt / create_system_prompt with the signatures of
    the original scripts; only prompt_type "v4" exists."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
    from prompts import system_prompt, user_prompt

    def create_prompt(question, answer_start, answer_end, modal_type="av", prompt_type="v4", context=None):
        assert prompt_type == "v4", prompt_type
        return user_prompt(question, answer_start, answer_end, modal_type, transcript=context)

    def create_system_prompt(modal_type="av", prompt_type="v4"):
        assert prompt_type == "v4", prompt_type
        return system_prompt(modal_type)

    return create_prompt, create_system_prompt


def load_create_prompt():
    """The paper's prompt (v4, audio-visual variant), with its system part prepended."""
    create_prompt, create_system_prompt = _shared_prompts()

    def prompt_with_system(question, answer_start, answer_end, modal_type, prompt_type):
        # This model's chat format has no system slot we control, so the system
        # prompt is prepended to the instruction.
        system = create_system_prompt(modal_type=modal_type, prompt_type=prompt_type)
        user = create_prompt(question, answer_start, answer_end, modal_type=modal_type, prompt_type=prompt_type)
        return user if system is None else f"{system}\n\n{user}"

    return prompt_with_system


def build_instruction(variant: str, native: str, question: str, clip_dur: float, create_prompt=None) -> str:
    if variant == "native":
        return native
    if variant == "native_question":
        return f"This video answers the question: '{question}'. {native}"
    if variant == "v4":
        return create_prompt(question, "00:00", sec_to_mmss(clip_dur), modal_type="av", prompt_type=variant)
    raise ValueError(f"unknown prompt variant: {variant}")


def load_clip_audio(video_path: str, clip_start: float, clip_dur: float):
    """Clip audio → (mels, lengths, chunks, wavs); same chunking as load_audio() in inference/eval.py."""
    import whisper  # openai-whisper, as in the official script
    wav, _ = librosa.load(video_path, sr=SAMPLE_RATE, offset=clip_start, duration=clip_dur)
    if wav.ndim > 1:
        wav = wav[:, 0]
    wav = wav.astype(np.float32)

    chunks, wavs = [], []
    if len(wav) <= CHUNK_LIM:
        padded = whisper.pad_or_trim(wav)
        chunks.append(padded)
        wavs.append(torch.from_numpy(padded).unsqueeze(0))
    else:
        for i in range(0, len(wav), CHUNK_LIM):
            chunk = wav[i:i + CHUNK_LIM]
            if len(chunk) < CHUNK_LIM:
                chunk = whisper.pad_or_trim(chunk)
            chunks.append(chunk)
            wavs.append(torch.from_numpy(chunk).unsqueeze(0))
    mels = torch.cat([whisper.log_mel_spectrogram(c, n_mels=128).permute(1, 0).unsqueeze(0) for c in chunks], dim=0)
    wavs = torch.cat(wavs, dim=0)
    if mels.shape[0] > MAX_CHUNKS:
        mels, wavs = mels[:MAX_CHUNKS], wavs[:MAX_CHUNKS]
    lengths = torch.LongTensor([mels.shape[1]] * mels.shape[0])
    n_chunks = torch.LongTensor([mels.shape[0]])
    return mels, lengths, n_chunks, wavs


def load_clip_frames(video_path: str, clip_start: float, clip_dur: float, frame_num: int, tokenizer):
    """Frames + "second{t}" timestamp tokens; same sampling as inference/eval.py, inside the clip."""
    vr = VideoReader(video_path, ctx=cpu(0))
    fps = float(vr.get_avg_fps())
    first = min(int(round(clip_start * fps)), len(vr) - 1)
    last = max(min(int(round((clip_start + clip_dur) * fps)), len(vr)) - 1, first)
    total = last - first + 1
    if total > frame_num:
        frame_idx = np.linspace(first, last, frame_num, dtype=int).tolist()
    else:
        frame_idx = list(range(first, last + 1))
    frames = [Image.fromarray(f) for f in vr.get_batch(frame_idx).asnumpy()]
    duration = total / fps
    interval = duration / max(min(total, frame_num) - 1, 1)
    timestamps = [
        torch.tensor(tokenizer("second{" + "{:.1f}".format(interval * i) + "}")["input_ids"]).cuda()
        for i in range(len(frame_idx))
    ]
    return frames, timestamps, interval


def parse_events(text: str, variant: str, clip_dur: float) -> tuple[list[tuple[float, float, str]], str | None]:
    """Clip-relative (start, end, caption) events from the model output."""
    if variant == "v4":
        body = text.strip()
        if body.startswith("```"):
            lines = body.split("\n")[1:]
            body = "\n".join(lines[:-1] if lines and lines[-1].strip() == "```" else lines)
        try:
            steps = json.loads(body).get("steps_list", [])
            return [(timestamp_to_seconds(s["step_caption_start"]), timestamp_to_seconds(s["step_caption_end"]),
                     s.get("step_caption", "")) for s in steps], None
        except Exception as e:
            return [], f"{type(e).__name__}: {e}"
    events = [(float(a), float(b), cap.strip().rstrip(".").strip()) for a, b, cap in EVENT_RE.findall(text)]
    return events, None if events else "no 'From second{a} to second{b}' event found"


def to_steps(events, clip_start: float, clip_dur: float) -> list[dict]:
    clamp = lambda t: max(0.0, min(t, clip_dur))  # noqa: E731
    events = sorted(((clamp(s), clamp(e), c) for s, e, c in events), key=lambda ev: ev[0])
    return [
        {"step_caption": c, "step_caption_start": sec_to_mmss(clip_start + s), "step_caption_end": sec_to_mmss(clip_start + e)}
        for s, e, c in events
    ]


# =========================================================================
# Main
# =========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--video-base-dir", nargs="+", required=True,
                   help="One or more video dirs, searched in order (put replacement videos first).")
    p.add_argument("--model-path", required=True, help="ChronusOmni checkpoint directory.")
    p.add_argument("--chronus-root", default="third_party/Chronus", help="Clone of the Chronus repository.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prompt-variant", default="native", choices=["native", "native_question", "v4"])
    p.add_argument("--frame-num", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--subset-seed", type=int, default=None,
                   help="With --max-samples: draw a random subset with this seed instead of the first N.")
    p.add_argument("--sample-ids", type=int, nargs="*", default=None, help="Run only these sample ids.")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    chronus_root = Path(args.chronus_root).resolve()
    sys.path.insert(0, str(chronus_root))
    from chronus.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_SPEECH_TOKEN, IMAGE_TOKEN_INDEX
    from chronus.conversation import SeparatorStyle, conv_templates
    from chronus.datasets.preprocess import tokenizer_speech_image_token
    from chronus.mm_utils import KeywordsStoppingCriteria, process_anyres_video
    from chronus.model.builder import load_pretrained_model

    native_instruction = json.load(open(chronus_root / "data" / "test" / "longvale_test_captioning.json"))[0]["question"]
    create_prompt = load_create_prompt() if args.prompt_variant == "v4" else None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = sorted((json.load(open(f)) for f in Path(args.gt_dir).glob("*.json")), key=lambda s: s["sample_id"])
    if args.sample_ids:
        samples = [s for s in samples if s["sample_id"] in set(args.sample_ids)]
    elif args.max_samples:
        if args.subset_seed is not None:
            samples = sorted(random.Random(args.subset_seed).sample(samples, min(args.max_samples, len(samples))),
                             key=lambda s: s["sample_id"])
        else:
            samples = samples[:args.max_samples]
    todo = [s for s in samples
            if args.overwrite or not (out_dir / f"sample_{s['sample_id']}_output.json").exists()]
    print(f"Samples: {len(samples)}  (to run: {len(todo)})  | prompt variant: {args.prompt_variant}")
    if not todo:
        return

    # ---- Model (official loader; audio-encoder paths redirected to the checkpoint files) ----
    model_dir = Path(args.model_path).resolve()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        str(model_dir), None,
        speech_encoder=str(model_dir / "large-v3.pt"),
        music_encoder=str(model_dir / "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"),
    )
    model = model.to("cuda").eval()
    model = model.bfloat16()

    first = todo[0]
    print("Instruction (first sample):\n" + build_instruction(
        args.prompt_variant, native_instruction, first["question"],
        timestamp_to_seconds(first["segment_end"]) - timestamp_to_seconds(first["segment_start"]), create_prompt))

    n_ok = n_err = 0
    t_start = time.time()
    for i, s in enumerate(todo, 1):
        sid, vid = s["sample_id"], s["video_id"]
        out_path = out_dir / f"sample_{sid}_output.json"
        err_path = out_dir / f"sample_{sid}_error.json"
        try:
            video_path = find_video(vid, args.video_base_dir)
            if video_path is None:
                raise FileNotFoundError(f"video not found: {vid}.mp4")
            clip_start = timestamp_to_seconds(s["segment_start"])
            clip_dur = timestamp_to_seconds(s["segment_end"]) - clip_start

            frames, timestamps, interval = load_clip_frames(video_path, clip_start, clip_dur, args.frame_num, tokenizer)
            mels, lengths, n_chunks, wavs = load_clip_audio(video_path, clip_start, clip_dur)

            qs = DEFAULT_SPEECH_TOKEN + DEFAULT_IMAGE_TOKEN + "\n" + build_instruction(
                args.prompt_variant, native_instruction, s["question"], clip_dur, create_prompt)
            conv = conv_templates["qwen_1_5"].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            input_ids = tokenizer_speech_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX,
                                                     return_tensors="pt").unsqueeze(0).to("cuda")
            attention_mask = input_ids.ne(PAD_TOKEN_ID).long().to("cuda")
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            stopping = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

            image_processor.do_resize = False
            image_processor.do_center_crop = False
            video = torch.cat([process_anyres_video(f, image_processor).unsqueeze(0) for f in frames], dim=0)
            video = video.bfloat16().to("cuda")

            with torch.inference_mode():
                output_ids = model.generate(
                    inputs=input_ids, images=[video], images_highres=[video], modalities="video",
                    speech=[mels.bfloat16().to("cuda")], speech_lengths=[lengths.to("cuda")],
                    speech_chunks=[n_chunks.to("cuda")], speech_wav=[wavs.bfloat16().to("cuda")],
                    attention_mask=attention_mask, use_cache=True, stopping_criteria=[stopping],
                    do_sample=False, temperature=0, top_p=None, num_beams=1,
                    max_new_tokens=args.max_new_tokens, timestamp=[timestamps], time_interval=[interval],
                )
            text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            if text.endswith(stop_str):
                text = text[:-len(stop_str)].strip()

            events, parse_error = parse_events(text, args.prompt_variant, clip_dur)
            result = {
                "sample_id": sid, "video_id": vid, "question": s["question"],
                "segment_start": s["segment_start"], "segment_end": s["segment_end"],
                "model_output": to_steps(events, clip_start, clip_dur),
                "raw_output": text,
                "prompt_variant": args.prompt_variant,
                "audio_chunks": int(n_chunks.item()),
            }
            if parse_error:
                result["structuring_error"] = parse_error
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)
            if err_path.exists():
                os.remove(err_path)
            n_ok += 1
        except Exception as e:
            n_err += 1
            print(f"[ERROR] sample {sid}: {type(e).__name__}: {e}", flush=True)
            with open(err_path, "w") as f:
                json.dump({"sample_id": sid, "video_id": vid, "error": f"{type(e).__name__}: {e}"}, f, indent=2)
        finally:
            torch.cuda.empty_cache()
        if i % 25 == 0 or i == len(todo):
            rate = (time.time() - t_start) / i
            print(f"[{i}/{len(todo)}] ok={n_ok} err={n_err}  {rate:.1f}s/sample, "
                  f"ETA {rate * (len(todo) - i) / 60:.0f} min | peak GPU mem "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    print(f"\nDone: {n_ok} written, {n_err} errors → {out_dir}/")


if __name__ == "__main__":
    main()
