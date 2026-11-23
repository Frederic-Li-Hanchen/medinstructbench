"""
Boundary-detection evaluation utilities.

A predicted boundary matches a reference boundary if they fall within a
tolerance window (seconds). Matching is 1-to-1 (greedy nearest), so extra
predictions are penalised as false positives and missed references as false
negatives. Reports precision / recall / F1.

For multi-annotator human references, we score against EACH annotator that
labelled the sample and average the per-annotator F1 (standard practice), so a
sample with 2 annotators contributes the mean of its 2 F1s.
"""

import numpy as np


def match_f1(pred, ref, tol):
    """1-to-1 greedy match within tol -> (precision, recall, f1, tp)."""
    pred = sorted(pred)
    ref = sorted(ref)
    if len(pred) == 0 and len(ref) == 0:
        return 1.0, 1.0, 1.0, 0            # both say "no interior boundary"
    if len(pred) == 0:
        return 0.0, 0.0, 0.0, 0
    if len(ref) == 0:
        return 0.0, 1.0, 0.0, 0            # predictions exist, no ref -> P=0
    used_ref = set()
    tp = 0
    # greedy: for each pred, take nearest unused ref within tol
    for p in pred:
        best, bestd = None, tol + 1e-9
        for j, r in enumerate(ref):
            if j in used_ref:
                continue
            d = abs(p - r)
            if d <= bestd:
                best, bestd = j, d
        if best is not None:
            used_ref.add(best)
            tp += 1
    precision = tp / len(pred)
    recall = tp / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1, tp


def eval_against_human(pred, human_refs, tol):
    """human_refs: {annotator: [secs]}. Returns mean per-annotator (p,r,f1)."""
    if not human_refs:
        return None
    ps, rs, fs = [], [], []
    for _, ref in human_refs.items():
        p, r, f, _ = match_f1(pred, ref, tol)
        ps.append(p); rs.append(r); fs.append(f)
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(fs))


def eval_against_single(pred, ref, tol):
    if ref is None:
        return None
    p, r, f, _ = match_f1(pred, ref, tol)
    return p, r, f


def aggregate(rows, key):
    """Mean of a metric column over rows where it is not None."""
    vals = [row[key] for row in rows if row.get(key) is not None]
    return float(np.mean(vals)) if vals else None
