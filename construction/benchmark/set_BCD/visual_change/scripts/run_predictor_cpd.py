"""
Peak-pick the V-JEPA2 predictor surprise profiles into boundary predictions and
evaluate vs human + Qwen references, sweeping prominence / min-separation /
smoothing for both the 'causal' and 'local' surprise variants.

Writes cpd_outputs/vjepa2pred_summary.json. build_all_candidates.py imports
get_profiles() and coseg_boundaries() from this file.
"""

import argparse
import glob
import itertools
import json
import os

import numpy as np
from scipy.signal import find_peaks, argrelextrema, savgol_filter
from scipy.ndimage import uniform_filter1d

import eval_boundaries as E

BASE = "set_BCD"
REFS = os.environ.get("BENCH_REFS", f"{BASE}/visual_change/references.json")


def _clean(profile):
    p = profile.astype(float).copy()
    if np.isnan(p).any():                      # cold-start NaN -> profile min
        p[np.isnan(p)] = np.nanmin(p)
    return p


def _zscore(p):
    return (p - p.mean()) / (p.std() + 1e-9)


def _baseline_norm(p, w=5):
    """Refinement #2: divide out local predictability baseline (rolling median),
    so what remains is the surprise spike relative to local difficulty."""
    from scipy.ndimage import median_filter
    base = median_filter(p, size=max(3, w), mode="nearest")
    return p - base


def get_profiles(z):
    """Base + derived surprise profiles (post-hoc refinements #2, #3) +
    multi-step horizon variants (#1) when present in the npz."""
    causal = _clean(z["surprise_causal"])
    local = _clean(z["surprise_local"])
    out = {"causal": causal, "local": local}
    out["causal_bn"] = _baseline_norm(causal)          # #2 baseline-normalized
    out["local_bn"] = _baseline_norm(local)
    out["combined"] = _zscore(causal) + _zscore(local)  # #3 causal (+) local
    out["combined_bn"] = _zscore(_baseline_norm(causal)) + _zscore(_baseline_norm(local))
    # #1 multi-step horizons, if this npz has them
    for h in (2, 3):
        key = f"surprise_causal_h{h}"
        if key in z:
            out[f"causal_h{h}"] = _clean(z[key])
    return out


def peak_boundaries(profile, times, lo, hi, prom, min_sep_sec, smooth):
    """Original: find_peaks with global prominence."""
    p = _clean(profile)
    if smooth > 1:
        p = uniform_filter1d(p, smooth, mode="nearest")
    dt = np.median(np.diff(times)) if len(times) > 1 else 0.5
    distance = max(1, int(round(min_sep_sec / dt)))
    idx, _ = find_peaks(p, prominence=prom * (p.std() + 1e-9), distance=distance)
    return sorted(float(times[i]) for i in idx if lo < times[i] < hi)


def coseg_boundaries(profile, times, lo, hi, filt_win, order, on):
    """CoSeg-style: filter the error trajectory, then take local extrema.

    on='grad' -> local maxima of the gradient (steepest RISE in surprise);
    on='peak' -> local maxima of the filtered surprise itself.
    'order' = half-width (frames) of the local window an extremum must dominate.
    """
    p = _clean(profile)
    n = len(p)
    fw = filt_win if filt_win % 2 == 1 else filt_win + 1
    if 5 <= fw <= n:
        try:
            p = savgol_filter(p, fw, 2)        # denoise, preserve peak shape
        except Exception:
            pass
    sig = np.gradient(p) if on == "grad" else p
    idx = argrelextrema(sig, np.greater, order=max(1, order))[0]
    return sorted(float(times[i]) for i in idx if lo < times[i] < hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tols", type=float, nargs="+", default=[2.0, 3.0, 5.0])
    ap.add_argument("--pred-dir",
                    default=f"{BASE}/visual_change/embeddings_predictor/vjepa2_pred")
    ap.add_argument("--model-name", default="vjepa2pred")
    args = ap.parse_args()
    tols = args.tols
    refs = json.load(open(REFS))
    OUT = f"{BASE}/visual_change/cpd_outputs/{args.model_name}_summary.json"

    files = sorted(glob.glob(f"{args.pred_dir}/sample_*.npz"),
                   key=lambda p: int(os.path.basename(p)[7:-4]))
    print(f"{args.model_name}: {len(files)} surprise profiles from {args.pred_dir}")

    # detect horizon variants available in the data
    horizon_vars = []
    if files:
        z0 = np.load(files[0])
        horizon_vars = [f"causal_h{h}" for h in (2, 3) if f"surprise_causal_h{h}" in z0]

    # each grid entry: (label, profile_name, extractor(prof,times,lo,hi))
    variants = (["causal", "local", "causal_bn", "local_bn", "combined", "combined_bn"]
                + horizon_vars)
    grid = []
    # original find_peaks (on base variants only, to bound grid size)
    for variant, prom, ms, sm in itertools.product(
            ["causal", "local"], [0.3, 0.5, 0.8, 1.2], [2.0, 3.0], [1, 3]):
        grid.append((f"pred{variant}_p{prom}_ms{ms}_s{sm}", variant,
                     (lambda pr, ti, lo, hi, prom=prom, ms=ms, sm=sm:
                      peak_boundaries(pr, ti, lo, hi, prom, ms, sm))))
    # CoSeg-style (filter -> gradient/peak -> local extrema) on ALL variants
    for variant, on, fw, order in itertools.product(
            variants, ["grad", "peak"], [5, 7], [1, 2, 3]):
        grid.append((f"coseg_{variant}_{on}_f{fw}_o{order}", variant,
                     (lambda pr, ti, lo, hi, fw=fw, order=order, on=on:
                      coseg_boundaries(pr, ti, lo, hi, fw, order, on))))

    acc = {label: {t: {r: {"p": [], "r": [], "f": []}
                       for r in ["human", "gold", "qwen35"]} for t in tols}
           for label, *_ in grid}

    for fp in files:
        sid = str(int(os.path.basename(fp)[7:-4]))
        if sid not in refs:
            continue
        ref = refs[sid]
        z = np.load(fp)
        times = z["times"]
        lo, hi = float(z["seg_start"]), float(z["seg_end"])
        human = ref["human"]
        profiles = get_profiles(z)
        for label, variant, extractor in grid:
            prof = profiles[variant]
            pred = extractor(prof, times, lo, hi)
            for t in tols:
                h = E.eval_against_human(pred, human, t)
                if h:
                    acc[label][t]["human"]["p"].append(h[0])
                    acc[label][t]["human"]["r"].append(h[1])
                    acc[label][t]["human"]["f"].append(h[2])
                for name in ["gold", "qwen35"]:
                    e = E.eval_against_single(pred, ref.get(name), t)
                    if e:
                        acc[label][t][name]["p"].append(e[0])
                        acc[label][t][name]["r"].append(e[1])
                        acc[label][t][name]["f"].append(e[2])

    summary = []
    for label, *_ in grid:
        row = {"config": label}
        for t in tols:
            for r in ["human", "gold", "qwen35"]:
                d = acc[label][t][r]
                row[f"F1_{r}@{t:g}"] = round(float(np.mean(d["f"])), 4) if d["f"] else None
                row[f"P_{r}@{t:g}"] = round(float(np.mean(d["p"])), 4) if d["p"] else None
                row[f"R_{r}@{t:g}"] = round(float(np.mean(d["r"])), 4) if d["r"] else None
        summary.append(row)

    json.dump({"model": "vjepa2pred", "n_samples": len(files),
               "tols": tols, "summary": summary}, open(OUT, "w"), indent=1)

    tk = tols[len(tols) // 2]
    ranked = sorted(summary, key=lambda r: (r.get(f"F1_human@{tk:g}") or -1), reverse=True)
    print(f"\nTop V-JEPA2-predictor configs by F1_human@{tk:g}:")
    for r in ranked[:8]:
        print(f"  {r['config']:26} F1_hum={r.get(f'F1_human@{tk:g}')}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
