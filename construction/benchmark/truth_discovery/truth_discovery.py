"""
Truth discovery for step transitions annotated by several annotators.

For each clip, the transitions marked by annotator j are modelled as draws from a
Gaussian mixture whose means are the consensus transitions X*_k, shared by all
annotators, and whose precision lambda_j(t) is the reliability of annotator j on
clip t. EM alternates between
  E-step: responsibilities of each mark for each consensus transition, and the
          precision-weighted update of the consensus transitions;
  M-step: per-annotator precision, pooled with a Gaussian kernel over the clips
          annotated before and after clip t (clips are processed in annotation
          order, i.e. sorted by sample_id), and capped at precision_cap.
The number of transitions K_t is set to the largest count of any annotator and
pruned after convergence: transitions with total responsibility below
pruning_threshold are removed and transitions closer than merge_threshold seconds
are merged. Consensus transitions are kept within the segment bounds.

The method runs in two phases. Phase 1 runs on every annotated clip and takes,
for each annotator, the median precision over the clips annotated by all
annotators. Phase 2 re-runs on the clips annotated by all annotators and uses
this value when the kernel window of a clip holds no mark of that annotator.

Input: one JSON file per annotator, all covering the same samples, each a list of
  {"sample_id", "segment_start" (MM:SS), "segment_end" (MM:SS),
   "steps_list": [{"step_caption_boundary": MM:SS}, ...]}
where step_caption_boundary is the onset of a step. Other fields of the first file are
copied to the output, which holds one record per clip annotated by all annotators.

Usage (from benchmark/):
  python3 truth_discovery/truth_discovery.py
  python3 truth_discovery/truth_discovery.py --annotations a1.json a2.json a3.json --out consensus.json
The defaults of the hyperparameters are the values used to build the benchmark.
"""

import argparse
import json

import numpy as np


DEFAULTS = dict(
    window_radius=15,           # W: kernel half-width, in clips
    max_iters=10,
    convergence_threshold=2.0,  # s, largest shift of a consensus transition
    pruning_threshold=0.3,      # minimum total responsibility of a transition
    precision_cap=8.0,          # lambda_max
    lambda0=1.0,                # initial precision (sigma = 1 s)
    merge_threshold=0.5,        # s
)


# ---------------------------------------------------------------------------
# Input / output
# ---------------------------------------------------------------------------

def time_to_sec(time_str):
    if not time_str:
        return None
    parts = time_str.split(':')
    return int(parts[0]) * 60 + int(parts[1])


def sec_to_time(sec):
    if sec is None or np.isnan(sec):
        return None
    sec_rounded = int(round(sec))
    return f"{sec_rounded // 60:02d}:{sec_rounded % 60:02d}"


def load_annotations(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return sorted(data, key=lambda x: x['sample_id'])


def segment_bounds(record):
    start_str = record.get('segment_start')
    end_str = record.get('segment_end')
    if start_str and isinstance(start_str, str) and ':' in start_str:
        seg_start = time_to_sec(start_str)
    else:
        seg_start = record.get('segment_start_second', 0)
    if end_str and isinstance(end_str, str) and ':' in end_str:
        seg_end = time_to_sec(end_str)
    elif record.get('video_length'):
        seg_end = float(record['video_length'])
    else:
        seg_end = record.get('segment_end_second', 3600)
    return float(seg_start), float(seg_end)


def extract_annotations(annotator_data_list):
    """Marks of every annotator, with the segment bounds of each clip."""
    J = len(annotator_data_list)
    assert J >= 2, "Truth discovery needs at least 2 annotators."
    N = len(annotator_data_list[0])
    for j in range(1, J):
        assert len(annotator_data_list[j]) == N, "All annotators must cover the same samples."
        assert ([r['sample_id'] for r in annotator_data_list[j]]
                == [r['sample_id'] for r in annotator_data_list[0]]), "sample_id mismatch."

    timestamps, seg_starts, seg_ends = {}, [], []
    for t in range(N):
        seg_start, seg_end = segment_bounds(annotator_data_list[0][t])
        seg_starts.append(seg_start)
        seg_ends.append(seg_end)
        for j in range(J):
            ts = []
            for s in annotator_data_list[j][t].get('steps_list', []):
                val = time_to_sec(s.get('step_caption_boundary'))
                if val is not None:
                    ts.append(float(val))
            ts.sort()
            timestamps[(j, t)] = ts
    return timestamps, seg_starts, seg_ends, N, J


def format_output(result, reference_data, only_full_coverage=True):
    out = []
    for t in range(result['N']):
        cov = int(result['coverage'][t])
        if only_full_coverage and cov < result['J']:
            continue
        record = {k: v for k, v in reference_data[t].items() if k != 'steps_list'}
        record['n_annotators'] = cov
        truths = result['final_truths'].get(t, [])
        record['steps_list'] = [{'step_caption_boundary': sec_to_time(x),
                                 'boundary_seconds': round(x, 2)} for x in truths]
        out.append(record)
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def log_gaussian(y, mu, precision):
    if precision <= 1e-15:
        return -700.0
    return 0.5 * np.log(precision / (2.0 * np.pi)) - 0.5 * precision * (y - mu) ** 2


def compute_coverage(timestamps, N, J):
    """Number of annotators with at least one mark on each clip."""
    coverage = np.zeros(N, dtype=int)
    for t in range(N):
        coverage[t] = sum(1 for j in range(J) if len(timestamps[(j, t)]) > 0)
    return coverage


def initialize(timestamps, N, J, coverage, min_coverage, lambda0, lambda_global=None,
               init_from_global=False):
    """K_t = largest count of any annotator; X* at evenly spaced quantiles of all marks."""
    K, active, X_star = [], [], {}
    for t in range(N):
        if coverage[t] < min_coverage:
            K.append(0)
            continue
        counts = [len(timestamps[(j, t)]) for j in range(J)]
        K_t = max([c for c in counts if c > 0], default=0)
        K.append(K_t)
        if K_t == 0:
            continue
        all_ts = sorted(x for j in range(J) for x in timestamps[(j, t)])
        active.append(t)
        for k in range(K_t):
            idx = min(int((k + 1) / (K_t + 1) * len(all_ts)), len(all_ts) - 1)
            X_star[(t, k)] = all_ts[idx]

    if init_from_global and lambda_global is not None:
        precision = np.tile(np.asarray(lambda_global, dtype=float)[:, None], (1, N))
    else:
        precision = np.full((J, N), lambda0)
    return K, active, X_star, precision


def e_step(timestamps, X_star, precision, K, active, seg_starts, seg_ends, J):
    """Responsibilities, then the precision-weighted update of X*."""
    responsibilities = {}
    max_shift = 0.0
    for t in active:
        K_t = K[t]
        for j in range(J):
            ts = timestamps[(j, t)]
            r = np.zeros((len(ts), K_t))
            for i, y in enumerate(ts):
                log_probs = np.array([log_gaussian(y, X_star[(t, k)], precision[j, t])
                                      for k in range(K_t)])
                probs = np.exp(log_probs - np.max(log_probs))
                total = probs.sum()
                r[i, :] = probs / total if total > 0 else 1.0 / K_t
            responsibilities[(j, t)] = r

        for k in range(K_t):
            num = den = 0.0
            for j in range(J):
                ts = timestamps[(j, t)]
                r = responsibilities[(j, t)]
                lam = precision[j, t]
                for i in range(len(ts)):
                    w = lam * r[i, k]
                    num += w * ts[i]
                    den += w
            if den > 1e-10:
                new_val = np.clip(num / den, seg_starts[t], seg_ends[t])
            else:
                new_val = X_star[(t, k)]
            max_shift = max(max_shift, abs(new_val - X_star[(t, k)]))
            X_star[(t, k)] = new_val
    return responsibilities, max_shift


def m_step(timestamps, X_star, responsibilities, K, active, precision, J, N,
           window_radius, precision_cap, lambda0, lambda_global=None):
    """Per-annotator precision, pooled over neighbouring clips with a Gaussian kernel."""
    n_eff_raw = np.zeros((J, N))
    s_raw = np.zeros((J, N))
    for t in active:
        for j in range(J):
            ts = timestamps[(j, t)]
            if not ts:
                continue
            r = responsibilities[(j, t)]
            n_eff = s_err = 0.0
            for k in range(K[t]):
                x_k = X_star[(t, k)]
                for i in range(len(ts)):
                    n_eff += r[i, k]
                    s_err += r[i, k] * (ts[i] - x_k) ** 2
            n_eff_raw[j, t] = n_eff
            s_raw[j, t] = s_err

    sigma_w = window_radius / 2.0
    for j in range(J):
        fallback = lambda_global[j] if lambda_global is not None else lambda0
        for t in range(N):
            n_num = s_num = w_sum = 0.0
            for t2 in range(max(0, t - window_radius), min(N - 1, t + window_radius) + 1):
                if K[t2] == 0:
                    continue
                w = np.exp(-((t2 - t) ** 2) / (2.0 * sigma_w ** 2))
                n_num += w * n_eff_raw[j, t2]
                s_num += w * s_raw[j, t2]
                w_sum += w
            n_eff = n_num / w_sum if w_sum > 0 else 0.0
            s_err = s_num / w_sum if w_sum > 0 else 0.0
            if n_eff > 1e-10 and s_err > 1e-10:
                precision[j, t] = min(n_eff / s_err, precision_cap)
            elif n_eff > 1e-10:
                precision[j, t] = precision_cap
            else:
                precision[j, t] = fallback
    return precision


def prune_and_merge(responsibilities, X_star, K, active, J, pruning_threshold,
                    merge_threshold):
    final_truths = {}
    for t in active:
        kept = []
        for k in range(K[t]):
            R_k = sum(responsibilities[(j, t)][:, k].sum() for j in range(J)
                      if responsibilities[(j, t)].shape[0] > 0)
            if R_k >= pruning_threshold:
                kept.append((X_star[(t, k)], R_k))
        kept.sort(key=lambda x: x[0])
        merged = kept[:1]
        for pos, R in kept[1:]:
            prev_pos, prev_R = merged[-1]
            if pos - prev_pos < merge_threshold:
                merged[-1] = ((prev_R * prev_pos + R * pos) / (prev_R + R), prev_R + R)
            else:
                merged.append((pos, R))
        final_truths[t] = [pos for pos, _ in merged]
    return final_truths


def run_em(annotator_data_list, min_coverage=1, lambda_global=None, init_from_global=False,
           verbose=False, **params):
    p = {**DEFAULTS, **params}
    timestamps, seg_starts, seg_ends, N, J = extract_annotations(annotator_data_list)
    coverage = compute_coverage(timestamps, N, J)
    K, active, X_star, precision = initialize(timestamps, N, J, coverage, min_coverage,
                                              p['lambda0'], lambda_global, init_from_global)
    if verbose:
        print(f"  clips: {N}, active: {len(active)}, initial transitions: "
              f"{sum(K[t] for t in active)}")

    responsibilities = None
    for it in range(p['max_iters']):
        responsibilities, max_shift = e_step(timestamps, X_star, precision, K, active,
                                             seg_starts, seg_ends, J)
        precision = m_step(timestamps, X_star, responsibilities, K, active, precision, J, N,
                           p['window_radius'], p['precision_cap'], p['lambda0'], lambda_global)
        if verbose:
            print(f"  iter {it + 1:2d}  max shift {max_shift:.3f} s")
        if it > 0 and max_shift < p['convergence_threshold']:
            break

    final_truths = prune_and_merge(responsibilities, X_star, K, active, J,
                                   p['pruning_threshold'], p['merge_threshold'])
    return {'final_truths': final_truths, 'precision': precision, 'coverage': coverage,
            'active': active, 'seg_starts': seg_starts, 'seg_ends': seg_ends, 'N': N, 'J': J}


def global_precision(precision, coverage, active, J, min_cov, fallback):
    """Median precision of each annotator over the clips annotated by min_cov annotators."""
    lam = np.full(J, fallback)
    for j in range(J):
        vals = [precision[j, t] for t in active if coverage[t] >= min_cov]
        if vals:
            lam[j] = float(np.median(vals))
    return lam


def run_truth_discovery(annotator_data_list, verbose=False, **params):
    J = len(annotator_data_list)
    p = {**DEFAULTS, **params}
    if verbose:
        print("Phase 1: all annotated clips")
    phase1 = run_em(annotator_data_list, min_coverage=1, verbose=verbose, **p)
    lam_global = global_precision(phase1['precision'], phase1['coverage'], phase1['active'],
                                  J, min_cov=J, fallback=p['lambda0'])
    if verbose:
        print(f"Phase 2: clips annotated by all {J} annotators")
    return run_em(annotator_data_list, min_coverage=J, lambda_global=lam_global,
                  verbose=verbose, **p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--annotations', nargs='+',
                    default=[f'data/annotations/merged_unified_annotator_{i}.json' for i in (1, 2, 3)],
                    help='one JSON file per annotator, covering the same samples')
    ap.add_argument('--out', default='stable_gold_consensus.json', help='output consensus JSON')
    for name, val in DEFAULTS.items():
        ap.add_argument('--' + name, type=type(val), default=val)
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    data = [load_annotations(p) for p in args.annotations]
    params = {k: getattr(args, k) for k in DEFAULTS}
    result = run_truth_discovery(data, verbose=not args.quiet, **params)
    out = format_output(result, reference_data=data[0])
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=4, ensure_ascii=False)
    print(f"{len(out)} consensus records -> {args.out}")


if __name__ == '__main__':
    main()
