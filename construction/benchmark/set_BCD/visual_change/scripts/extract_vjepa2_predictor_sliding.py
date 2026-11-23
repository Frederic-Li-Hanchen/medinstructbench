"""
SLIDING-WINDOW V-JEPA2 predictor surprise -> CONSTANT temporal resolution,
independent of segment length (fixes the fixed-32-points limitation of the
single-clip predictor).

Instead of stretching one 64-frame clip over the whole segment, we slide a
64-frame clip of fixed real-time span W = 32 * step_sec across the segment
(step_sec = seconds per tubelet, default 1.0 -> W=32s, ~window1s motion).
Clips overlap by half; from every clip except the first we keep only the
SECOND-HALF tubelets, which have >=16 slices of within-clip causal context,
so the stitched profile has clean causal surprise everywhere at fixed
resolution step_sec.

Also supports V-JEPA2 size variants via --model {vitl,vith,vitg}.

Output: embeddings_predictor/vjepa2_pred_slide_{model}/sample_{sid}.npz
  surprise_causal_h1/h2/h3, surprise_local, times, seg_start, seg_end
Resumable.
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
PRED_ROOT = os.environ.get("BENCH_PRED_ROOT", f"{BASE}/visual_change/embeddings_predictor")

REPOS = {
    "vitl": "facebook/vjepa2-vitl-fpc64-256",
    "vith": "facebook/vjepa2-vith-fpc64-256",
    "vitg": "facebook/vjepa2-vitg-fpc64-256",
}
TRUST_REMOTE = set()          # models needing custom remote code (none)


def apply_masks_local(x, masks):
    """Model-agnostic V-JEPA apply_masks: gather tokens at index masks.
    x:(B,N,D), masks: list of (B,K) long index tensors -> (len*B, K, D)."""
    out = []
    for m in masks:
        idx = m.unsqueeze(-1).expand(-1, -1, x.size(-1))
        out.append(torch.gather(x, 1, idx))
    return torch.cat(out, dim=0)

FRAMES = 64
TUBELET = 2
N_T = FRAMES // TUBELET          # 32
PAD_SEC = 2.0
LOCAL_W = 4
HORIZONS = [1, 2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(REPOS), default="vitg")
    ap.add_argument("--step-sec", type=float, default=1.0)  # seconds per tubelet
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    repo = REPOS[args.model]
    W = N_T * args.step_sec                # clip real-time span
    stride = W / 2.0                       # 50% overlap
    OUT_DIR = f"{PRED_ROOT}/vjepa2_pred_slide_{args.model}"
    os.makedirs(OUT_DIR, exist_ok=True)

    from transformers import AutoModel, AutoVideoProcessor
    apply_masks = apply_masks_local
    trc = args.model in TRUST_REMOTE
    model = AutoModel.from_pretrained(repo, dtype=torch.float16,
                                      trust_remote_code=trc).cuda().eval()
    proc = AutoVideoProcessor.from_pretrained(repo, trust_remote_code=trc)

    def slice_idx(tau, n_sp):
        return np.arange(tau * n_sp, (tau + 1) * n_sp)

    manifest = json.load(open(MANIFEST))
    if args.limit:
        manifest = manifest[:args.limit]

    n_ok = n_skip = n_err = 0
    for i, s in enumerate(manifest, 1):
        sid = s["sample_id"]
        out_path = f"{OUT_DIR}/sample_{sid}.npz"
        if os.path.exists(out_path):
            n_skip += 1
            continue
        try:
            seg_lo, seg_hi = s["answer_start_second"], s["answer_end_second"]
            reader = open_reader(s["video_path"])
            vdur = reader.duration or (seg_hi + PAD_SEC)
            lo = max(0.0, seg_lo - PAD_SEC)
            hi = min(vdur, seg_hi + PAD_SEC)

            # clip start positions covering [lo, hi]
            starts = [lo]
            while starts[-1] + W < hi:
                starts.append(starts[-1] + stride)

            all_t = {h: [] for h in HORIZONS}
            all_local = []
            all_times = []
            for ci, p in enumerate(starts):
                c_lo, c_hi = p, min(p + W, hi)
                ftimes = np.linspace(c_lo, c_hi, FRAMES)
                frames = reader.frames_at(ftimes)
                inp = proc(list(frames), return_tensors="pt").to("cuda")
                with torch.no_grad():
                    seq = model(**inp, skip_predictor=True).last_hidden_state
                N = seq.shape[1]
                n_sp = N // N_T
                tub_times = np.array([ftimes[t * TUBELET:(t + 1) * TUBELET].mean()
                                      for t in range(N_T)])

                def pred_err(ctx, tgt, actual):
                    if len(ctx) == 0:
                        return np.nan
                    ci_ = torch.as_tensor(np.concatenate([slice_idx(t, n_sp) for t in ctx]),
                                          device="cuda").long().unsqueeze(0)
                    with torch.no_grad():
                        po = model.predictor(seq, context_mask=[ci_], target_mask=[tgt])
                    pred = po.last_hidden_state[:, -actual.shape[1]:, :]
                    return float(torch.mean((pred.float() - actual.float()) ** 2))

                # from clip 0 keep all tubelets; later clips keep 2nd half only
                keep_lo = 0 if ci == 0 else N_T // 2
                for tau in range(keep_lo, N_T):
                    tgt = torch.as_tensor(slice_idx(tau, n_sp), device="cuda").long().unsqueeze(0)
                    actual = apply_masks(seq, [tgt])
                    for h in HORIZONS:
                        all_t[h].append(pred_err(list(range(0, tau - h + 1)), tgt, actual))
                    a, b = max(0, tau - LOCAL_W), min(N_T, tau + LOCAL_W + 1)
                    all_local.append(pred_err([t for t in range(a, b) if t != tau], tgt, actual))
                    all_times.append(tub_times[tau])

            # sort by time, dedup near-identical timestamps
            order = np.argsort(all_times)
            times = np.array(all_times)[order]
            save = {}
            for h in HORIZONS:
                save[f"surprise_causal_h{h}"] = np.array(all_t[h])[order].astype(np.float32)
            save["surprise_causal"] = save["surprise_causal_h1"]
            save["surprise_local"] = np.array(all_local)[order].astype(np.float32)
            save["times"] = times.astype(np.float32)
            save["seg_start"] = seg_lo
            save["seg_end"] = seg_hi
            np.savez_compressed(out_path, **save)
            n_ok += 1
            if n_ok <= 3 or i % 50 == 0:
                print(f"[{i}/{len(manifest)}] sample {sid}: {len(times)} points "
                      f"({len(starts)} clips, seg {seg_hi-seg_lo}s)")
        except Exception as e:
            n_err += 1
            print(f"[{i}/{len(manifest)}] sample {sid}: ERROR {type(e).__name__}: {str(e)[:150]}")

    print(f"done: {n_ok} ok, {n_skip} skipped, {n_err} errors -> {OUT_DIR}")


if __name__ == "__main__":
    main()
