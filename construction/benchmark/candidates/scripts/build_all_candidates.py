"""
Build fusion candidates + support vectors for ALL 2903 samples
(set_BCD 892 + set_A 2011), from the three locked-in sources:

  transcript : Qwen3.5-27B step boundaries
  dinov3     : DINOv3-L(300M,bf16) 2FPS -> ruptures KernelCPD(rbf) pen=2.0 smooth=3
  vjepa2     : V-JEPA2-vitg predictor surprise, sliding step=1s,
               causal horizon-3 -> CoSeg-grad (savgol f7, order 3)

Clustering: width-constrained at 2.0s (cluster can never span >2s; width measured
from the cluster minimum, so no chaining). Support = DISTINCT sources (set
semantics), so an over-segmenting source cannot inflate its own vote.

Support vector per candidate (deliberately lean, no confidence field):
    {"t": "MM:SS" or "MM:SS-MM:SS", "support": [sources...]}
The span is an EVIDENCE window (where sources fired) -- NOT a claim that the
true boundary lies inside it (measured: it contains gold only 5% of the time).

Output: candidates/candidates_{set}.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "set_BCD/visual_change/scripts")
import cpd_methods as C
from run_predictor_cpd import get_profiles, coseg_boundaries

FS = "set_BCD"
TA = "set_A"
OUT_DIR = "Fusion"

SETS = {
    "fourth": {
        "manifest": f"{FS}/manifest.json",
        "qwen": f"{FS}/qwen35_step_boundaries",
        "dino": f"{FS}/visual_change/embeddings/dinov3",
        "pred": f"{FS}/visual_change/embeddings_predictor/vjepa2_pred_slide_vitg",
    },
    "threeann": {
        "manifest": f"{TA}/manifest.json",
        "qwen": f"{TA}/qwen35_step_boundaries",
        "dino": f"{TA}/embeddings/dinov3",
        "pred": f"{TA}/embeddings_predictor/vjepa2_pred_slide_vitg",
    },
}

CLUSTER_TOL = 2.0
DINO_CFG = C.CPDConfig(pen=2.0, smooth_win=3, normalize=True)
NICE = {"qwen35": "transcript", "dinov3": "dinov3", "vjepa2": "vjepa2"}


def mmss(sec):
    sec = max(0, int(round(sec)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def parse_mmss(s):
    m, sec = s.split(":")
    return int(m) * 60 + int(sec)


def qwen_boundaries(path, lo, hi):
    if not os.path.exists(path):
        return None
    steps = json.load(open(path)).get("steps_list", [])
    bs = []
    for st in steps[1:]:                      # interior = starts of steps 2..N
        try:
            v = parse_mmss(st["step_caption_start"])
        except Exception:
            continue
        if lo < v < hi:
            bs.append(float(v))
    return sorted(set(bs))


def dino_boundaries(path, lo, hi):
    if not os.path.exists(path):
        return None
    z = np.load(path)
    try:
        return C.detect("ruptures_rbf", z["emb"], z["times"], lo, hi, DINO_CFG)
    except Exception:
        return []


def vjepa_boundaries(path, lo, hi):
    if not os.path.exists(path):
        return None
    z = np.load(path)
    p = get_profiles(z)
    prof = p.get("causal_h3", p["causal"])
    return coseg_boundaries(prof, z["times"], lo, hi, 7, 3, "grad")


def cluster(pool, tol=CLUSTER_TOL):
    """pool: sorted [(t, src)] -> list of clusters."""
    clusters, cur = [], []
    for t, s in pool:
        if cur and (t - cur[0][0]) > tol:      # width from cluster MIN
            clusters.append(cur); cur = []
        cur.append((t, s))
    if cur:
        clusters.append(cur)
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    args = ap.parse_args()
    cfg = SETS[args.set]
    os.makedirs(OUT_DIR, exist_ok=True)

    manifest = json.load(open(cfg["manifest"]))
    out = {}
    stats = {"n": 0, "cands": 0, "missing": 0}
    for s in manifest:
        sid = s["sample_id"]
        lo, hi = s["answer_start_second"], s["answer_end_second"]
        b = {
            "qwen35": qwen_boundaries(f"{cfg['qwen']}/sample_{sid}.json", lo, hi),
            "dinov3": dino_boundaries(f"{cfg['dino']}/sample_{sid}.npz", lo, hi),
            "vjepa2": vjepa_boundaries(f"{cfg['pred']}/sample_{sid}.npz", lo, hi),
        }
        if any(v is None for v in b.values()):
            stats["missing"] += 1
        pool = sorted((float(t), k) for k, v in b.items() if v for t in v)
        cands = []
        for cl in cluster(pool):
            ts = [t for t, _ in cl]
            srcs = sorted({k for _, k in cl})
            t_lo, t_hi = mmss(min(ts)), mmss(max(ts))
            cands.append({
                "t": t_lo if t_lo == t_hi else f"{t_lo}-{t_hi}",
                "support": [NICE[k] for k in srcs],
            })
        out[str(sid)] = {
            "sample_id": sid,
            "question": s["question"],
            "video_path": s["video_path"],
            "segment_start": s["answer_start"],
            "segment_end": s["answer_end"],
            "segment_start_sec": lo,
            "segment_end_sec": hi,
            "candidates": cands,
        }
        stats["n"] += 1
        stats["cands"] += len(cands)

    path = f"{OUT_DIR}/candidates_{args.set}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"{args.set}: {stats['n']} samples, {stats['cands']} candidates "
          f"({stats['cands']/max(stats['n'],1):.1f}/sample), "
          f"{stats['missing']} samples missing a source -> {path}")


if __name__ == "__main__":
    main()
