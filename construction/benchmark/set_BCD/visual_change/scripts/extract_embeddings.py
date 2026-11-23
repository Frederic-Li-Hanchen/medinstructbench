"""
Extract per-timestamp frame/clip embeddings over each sample's ANSWER SEGMENT
(+ context padding) at a fixed target rate (default 2 FPS), for one encoder.

Image encoders (siglip2, dinov3, dinov2): embed each sampled frame.
Video encoders (vjepa2, internvideo2, videomae): for each target timestamp,
sample a short clip window centered on it and embed -> motion-aware feature.

Output: visual_change/embeddings/{model}/sample_{sid}.npz with
  emb   : float32 (T, D)   L2-normalization deferred to the CPD stage
  times : float32 (T,)     timestamp (seconds) of each embedding
  seg_start, seg_end : ints (answer segment bounds, seconds)
Resumable: samples whose npz already exists are skipped.

Run from the benchmark/ folder:
  python3 extract_embeddings.py --model siglip2 [--limit N] [--workers-decode 4]
"""

import argparse
import json
import os

os.environ.setdefault("HF_HOME", "hf_cache")

import numpy as np
import torch

from frame_reader import open_reader

BASE = "set_BCD"
MANIFEST = os.environ.get("BENCH_MANIFEST", f"{BASE}/manifest.json")
EMB_ROOT = os.environ.get("BENCH_EMB_ROOT", f"{BASE}/visual_change/embeddings")

TARGET_FPS = 2.0
PAD_SEC = 4.0            # context padding on each side of the answer segment
IMG_BATCH = 64          # frames per forward pass for image encoders
CLIP_FRAMES = 16        # frames sampled per clip window for video encoders
CLIP_SPAN = 3.0         # seconds spanned by each video-encoder clip window

# ---------------------------------------------------------------- model specs
# kind: "image" | "video"; repo: HF id; gated: needs HF_TOKEN
# dtype: fp16 is fine for most, but DINOv3 overflows to NaN in fp16 -> bf16.
MODELS = {
    "siglip2":      {"kind": "image", "repo": "google/siglip2-so400m-patch14-384", "gated": False, "dtype": "float16"},
    "dinov3":       {"kind": "image", "repo": "facebook/dinov3-vitl16-pretrain-lvd1689m", "gated": True, "dtype": "bfloat16"},
    "dinov3_s":     {"kind": "image", "repo": "facebook/dinov3-vits16-pretrain-lvd1689m", "gated": True, "dtype": "bfloat16"},
    "dinov3_b":     {"kind": "image", "repo": "facebook/dinov3-vitb16-pretrain-lvd1689m", "gated": True, "dtype": "bfloat16"},
    "dinov3_hplus": {"kind": "image", "repo": "facebook/dinov3-vith16plus-pretrain-lvd1689m", "gated": True, "dtype": "bfloat16"},
    "dinov3_7b":    {"kind": "image", "repo": "facebook/dinov3-vit7b16-pretrain-lvd1689m", "gated": True, "dtype": "bfloat16"},
    "dinov2":       {"kind": "image", "repo": "facebook/dinov2-giant", "gated": False, "dtype": "float16"},
    "vjepa2":       {"kind": "video", "repo": "facebook/vjepa2-vitg-fpc64-256", "gated": False, "dtype": "float16"},
    "internvideo2": {"kind": "video", "repo": "OpenGVLab/InternVideo2-Stage2_1B-224p-f4", "gated": True, "dtype": "float16"},
    "videomae":     {"kind": "video", "repo": "MCG-NJU/videomae-large", "gated": False, "dtype": "float16"},
}


def load_image_encoder(repo, dtype=torch.float16):
    from transformers import AutoProcessor, AutoModel
    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo, dtype=dtype).to("cuda").eval()

    @torch.no_grad()
    def embed(frames_uint8):  # list/array of HWC uint8 -> (N, D)
        outs = []
        for i in range(0, len(frames_uint8), IMG_BATCH):
            batch = [f for f in frames_uint8[i:i + IMG_BATCH]]
            inp = proc(images=batch, return_tensors="pt").to("cuda")
            inp = {k: (v.to(dtype) if v.dtype == torch.float32 else v) for k, v in inp.items()}
            out = model.get_image_features(**inp) if hasattr(model, "get_image_features") else None
            if out is None:
                vout = model(**inp)
                out = getattr(vout, "pooler_output", None)
                if out is None:
                    out = vout.last_hidden_state.mean(dim=1)
            outs.append(out.float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    return embed


def load_video_encoder(repo, dtype=torch.float16):
    from transformers import AutoVideoProcessor, AutoModel
    proc = AutoVideoProcessor.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo, dtype=dtype).to("cuda").eval()

    VID_BATCH = 8  # clips per forward pass

    @torch.no_grad()
    def embed(clips_uint8):  # list of (F,H,W,C) uint8 clips -> (N, D)
        # pre-process each clip; the video key varies by model
        # (V-JEPA2 -> 'pixel_values_videos', others -> 'pixel_values')
        pvs = []
        vkey = None
        for clip in clips_uint8:
            inp = proc(list(clip), return_tensors="pt")
            if vkey is None:
                vkey = "pixel_values_videos" if "pixel_values_videos" in inp else "pixel_values"
            pvs.append(inp[vkey])  # (1, ...)
        outs = []
        for i in range(0, len(pvs), VID_BATCH):
            pv = torch.cat(pvs[i:i + VID_BATCH], dim=0).to("cuda")
            pv = pv.to(dtype) if pv.dtype == torch.float32 else pv
            kwargs = {vkey: pv}
            if hasattr(model, "get_vision_features"):
                h = model.get_vision_features(**kwargs)
            else:
                h = model(**kwargs).last_hidden_state
            outs.append(h.float().mean(dim=1).cpu().numpy())  # mean-pool tokens
        return np.concatenate(outs, axis=0)

    return embed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    spec = MODELS[args.model]
    out_dir = f"{EMB_ROOT}/{args.model}"
    os.makedirs(out_dir, exist_ok=True)

    manifest = json.load(open(MANIFEST))
    if args.limit:
        manifest = manifest[:args.limit]

    print(f"loading {args.model} ({spec['repo']}, {spec['kind']}, {spec['dtype']}) ...")
    dtype = getattr(torch, spec["dtype"])
    loader = load_image_encoder if spec["kind"] == "image" else load_video_encoder
    embed = loader(spec["repo"], dtype=dtype)

    n_ok = n_skip = n_err = 0
    for i, s in enumerate(manifest, 1):
        sid = s["sample_id"]
        out_path = f"{out_dir}/sample_{sid}.npz"
        if os.path.exists(out_path):
            n_skip += 1
            continue
        try:
            seg_lo, seg_hi = s["answer_start_second"], s["answer_end_second"]
            reader = open_reader(s["video_path"])  # decord, PyAV fallback for AV1
            vdur = reader.duration or (seg_hi + PAD_SEC)

            lo = max(0.0, seg_lo - PAD_SEC)
            hi = min(vdur, seg_hi + PAD_SEC)
            times = np.arange(lo, hi, 1.0 / TARGET_FPS)

            if spec["kind"] == "image":
                frames = reader.frames_at(times)  # (T,H,W,C) uint8
                emb = embed(frames)
            else:
                clips = []
                for t in times:
                    ct = np.linspace(t - CLIP_SPAN / 2, t + CLIP_SPAN / 2, CLIP_FRAMES)
                    clips.append(reader.frames_at(ct))
                emb = embed(clips)

            np.savez_compressed(out_path, emb=emb.astype(np.float32),
                                times=times.astype(np.float32),
                                seg_start=seg_lo, seg_end=seg_hi)
            n_ok += 1
            if i % 25 == 0 or n_ok <= 3:
                print(f"[{i}/{len(manifest)}] sample {sid}: {emb.shape[0]} embs dim {emb.shape[1]}")
        except Exception as e:
            n_err += 1
            print(f"[{i}/{len(manifest)}] sample {sid}: ERROR {type(e).__name__}: {str(e)[:150]}")

    print(f"done: {n_ok} ok, {n_skip} skipped, {n_err} errors -> {out_dir}")


if __name__ == "__main__":
    main()
