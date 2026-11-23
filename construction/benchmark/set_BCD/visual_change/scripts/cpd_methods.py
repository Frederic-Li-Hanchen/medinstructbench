"""
Change-point detection methods operating on a per-timestamp embedding sequence
(T, D) to predict INTERIOR step-boundary timestamps within an answer segment.

Methods implemented:
  adjcos      -- adjacent-window mean-embedding cosine-distance profile + peak pick
  foote       -- Foote self-similarity-matrix novelty (checkerboard kernel) + peak pick
  ruptures_rbf-- ruptures KernelCPD(rbf), penalty-based (unknown #bkps)
  ruptures_nk -- ruptures KernelCPD(rbf) with fixed n_bkps (oracle/borrowed count)
  ruptures_pelt / ruptures_window / ruptures_binseg -- ablation backends

All methods:
  * optionally L2-normalize, temporally smooth, and PCA-reduce first
  * only propose boundaries strictly inside the answer segment
  * map embedding-index boundaries back to seconds via `times`

Shared knobs live in CPDConfig; detect() returns a sorted list of boundary secs.
"""

from dataclasses import dataclass

import numpy as np


# ------------------------------------------------------------- preprocessing
def l2norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def smooth(X, win):
    if win <= 1:
        return X
    k = np.ones(win) / win
    return np.stack([np.convolve(X[:, d], k, mode="same") for d in range(X.shape[1])], axis=1)


def maybe_pca(X, ncomp):
    if not ncomp or ncomp >= min(X.shape):
        return X
    from sklearn.decomposition import PCA
    return PCA(n_components=ncomp, random_state=0).fit_transform(X)


@dataclass
class CPDConfig:
    normalize: bool = True
    smooth_win: int = 1        # temporal moving-average window (frames)
    pca: int = 0               # 0 = off
    # peak-pick knobs (adjcos / foote)
    win: int = 3               # adjacent-window size (frames) for adjcos
    kernel_size: int = 8       # foote checkerboard half-size (frames)
    peak_prominence: float = 0.10   # relative to profile std
    min_sep_sec: float = 2.0        # min spacing between peaks (seconds)
    # ruptures knobs
    pen: float = 1.0           # penalty for penalty-based ruptures
    n_bkps: int = None         # fixed number of breakpoints (ruptures_nk)
    # distribution-divergence knobs (mmd / energy)
    mmd_gamma: float = 1.0     # RBF bandwidth multiplier on the median heuristic
    # multi-scale novelty knobs
    scales: tuple = (2, 4, 8)  # adjacent-window sizes (frames) combined
    scale_combine: str = "mean"  # how to combine per-scale novelty: mean|max


def _prep(emb, cfg):
    X = emb.astype(np.float64)
    if cfg.normalize:
        X = l2norm(X)
    X = smooth(X, cfg.smooth_win)
    X = maybe_pca(X, cfg.pca)
    return X


def _profile_peaks(profile, times, seg_lo, seg_hi, cfg):
    """Peak-pick a 1-D novelty/distance profile -> interior boundary seconds."""
    from scipy.signal import find_peaks
    prom = cfg.peak_prominence * (profile.std() + 1e-9)
    dt = np.median(np.diff(times)) if len(times) > 1 else 0.5
    distance = max(1, int(round(cfg.min_sep_sec / dt)))
    idx, _ = find_peaks(profile, prominence=prom, distance=distance)
    secs = [float(times[i]) for i in idx if seg_lo < times[i] < seg_hi]
    return sorted(secs)


# ------------------------------------------------------------------ methods
def adjcos(emb, times, seg_lo, seg_hi, cfg):
    X = _prep(emb, cfg)
    T = len(X)
    w = cfg.win
    prof = np.zeros(T)
    for t in range(T):
        a = X[max(0, t - w):t]
        b = X[t:min(T, t + w)]
        if len(a) == 0 or len(b) == 0:
            continue
        ma, mb = a.mean(0), b.mean(0)
        cos = np.dot(ma, mb) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-8)
        prof[t] = 1.0 - cos
    return _profile_peaks(prof, times, seg_lo, seg_hi, cfg)


def foote(emb, times, seg_lo, seg_hi, cfg):
    X = _prep(emb, cfg)
    Xn = l2norm(X)
    S = Xn @ Xn.T                      # cosine self-similarity matrix
    L = cfg.kernel_size
    # Gaussian-tapered checkerboard kernel of size 2L x 2L
    g = np.arange(-L, L)
    gg = np.exp(-(g[:, None] ** 2 + g[None, :] ** 2) / (2 * (L / 2.0) ** 2))
    sign = np.sign(np.outer(g + 0.5, g + 0.5))   # +/- checkerboard
    kernel = sign * gg
    T = len(X)
    nov = np.zeros(T)
    for t in range(T):
        lo, hi = t - L, t + L
        if lo < 0 or hi > T:
            continue
        nov[t] = np.sum(S[lo:hi, lo:hi] * kernel)
    nov = np.clip(nov, 0, None)
    return _profile_peaks(nov, times, seg_lo, seg_hi, cfg)


# ---------------------------------------------------------- distribution divergence
def _pairwise_sq_dists(A, B):
    # ||a-b||^2 for all pairs
    aa = np.sum(A * A, axis=1)[:, None]
    bb = np.sum(B * B, axis=1)[None, :]
    return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)


def _mmd2_rbf(A, B, gamma):
    """Biased MMD^2 between two point sets with an RBF kernel."""
    dab = _pairwise_sq_dists(A, B)
    daa = _pairwise_sq_dists(A, A)
    dbb = _pairwise_sq_dists(B, B)
    # median-heuristic bandwidth from pooled pairwise distances, scaled by gamma
    med = np.median(dab[dab > 0]) if np.any(dab > 0) else 1.0
    s = gamma * med + 1e-12
    kab = np.exp(-dab / s).mean()
    kaa = np.exp(-daa / s).mean()
    kbb = np.exp(-dbb / s).mean()
    return max(kaa + kbb - 2.0 * kab, 0.0)


def _energy_dist(A, B):
    """Energy distance between two point sets."""
    dab = np.sqrt(_pairwise_sq_dists(A, B)).mean()
    daa = np.sqrt(_pairwise_sq_dists(A, A)).mean()
    dbb = np.sqrt(_pairwise_sq_dists(B, B)).mean()
    return max(2.0 * dab - daa - dbb, 0.0)


def _divergence_profile(emb, cfg, kind):
    """Two-sample divergence between the window before vs after each t.

    Unlike adjcos (which compares window *means*), this compares the whole
    *distributions* of embeddings in each window -> sensitive to shape/spread
    changes and to gradual drift accumulated across the window.
    """
    X = _prep(emb, cfg)
    T = len(X)
    w = cfg.win
    prof = np.zeros(T)
    for t in range(T):
        a = X[max(0, t - w):t]
        b = X[t:min(T, t + w)]
        if len(a) < 2 or len(b) < 2:
            continue
        prof[t] = (_mmd2_rbf(a, b, cfg.mmd_gamma) if kind == "mmd"
                   else _energy_dist(a, b))
    return prof


def mmd(emb, times, seg_lo, seg_hi, cfg):
    return _profile_peaks(_divergence_profile(emb, cfg, "mmd"),
                          times, seg_lo, seg_hi, cfg)


def energy(emb, times, seg_lo, seg_hi, cfg):
    return _profile_peaks(_divergence_profile(emb, cfg, "energy"),
                          times, seg_lo, seg_hi, cfg)


# ------------------------------------------------------------- multi-scale novelty
def multiscale(emb, times, seg_lo, seg_hi, cfg):
    """Combine adjacent-window cosine novelty across several window sizes.

    Short scales catch abrupt cuts; long scales accumulate gradual/smooth
    drift that a single small window misses. Per-scale profiles are z-scored
    then combined (mean or max) so no scale dominates by magnitude.
    """
    X = _prep(emb, cfg)
    Xn = l2norm(X)
    T = len(X)
    per_scale = []
    for w in cfg.scales:
        prof = np.zeros(T)
        for t in range(T):
            a = Xn[max(0, t - w):t]
            b = Xn[t:min(T, t + w)]
            if len(a) == 0 or len(b) == 0:
                continue
            ma, mb = a.mean(0), b.mean(0)
            prof[t] = 1.0 - np.dot(ma, mb) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-8)
        # z-score so scales are comparable
        prof = (prof - prof.mean()) / (prof.std() + 1e-9)
        per_scale.append(prof)
    stacked = np.stack(per_scale, axis=0)
    combined = stacked.max(axis=0) if cfg.scale_combine == "max" else stacked.mean(axis=0)
    return _profile_peaks(combined, times, seg_lo, seg_hi, cfg)


def _ruptures(emb, times, seg_lo, seg_hi, cfg, backend):
    import ruptures as rpt
    X = _prep(emb, cfg)
    T = len(X)
    if T < 3:
        return []
    if backend == "rbf":
        algo = rpt.KernelCPD(kernel="rbf", min_size=2).fit(X)
        bkps = algo.predict(pen=cfg.pen)
    elif backend == "nk":
        k = cfg.n_bkps
        if not k or k < 1:
            return []
        algo = rpt.KernelCPD(kernel="rbf", min_size=2).fit(X)
        bkps = algo.predict(n_bkps=min(k, T - 1))
    elif backend == "pelt":
        algo = rpt.Pelt(model="rbf", min_size=2).fit(X)
        bkps = algo.predict(pen=cfg.pen)
    elif backend == "window":
        algo = rpt.Window(width=max(3, cfg.win * 2), model="rbf").fit(X)
        bkps = algo.predict(pen=cfg.pen)
    elif backend == "binseg":
        algo = rpt.Binseg(model="rbf", min_size=2).fit(X)
        bkps = algo.predict(pen=cfg.pen)
    else:
        raise ValueError(backend)
    # ruptures returns indices of segment ENDS incl. T; interior = drop final
    secs = [float(times[i]) for i in bkps if i < T and seg_lo < times[i] < seg_hi]
    return sorted(set(secs))


METHODS = {
    "adjcos": adjcos,
    "foote": foote,
    "mmd": mmd,
    "energy": energy,
    "multiscale": multiscale,
    "ruptures_rbf": lambda e, t, lo, hi, c: _ruptures(e, t, lo, hi, c, "rbf"),
    "ruptures_nk": lambda e, t, lo, hi, c: _ruptures(e, t, lo, hi, c, "nk"),
    "ruptures_pelt": lambda e, t, lo, hi, c: _ruptures(e, t, lo, hi, c, "pelt"),
    "ruptures_window": lambda e, t, lo, hi, c: _ruptures(e, t, lo, hi, c, "window"),
    "ruptures_binseg": lambda e, t, lo, hi, c: _ruptures(e, t, lo, hi, c, "binseg"),
}


def detect(method, emb, times, seg_lo, seg_hi, cfg):
    return METHODS[method](emb, times, seg_lo, seg_hi, cfg)
