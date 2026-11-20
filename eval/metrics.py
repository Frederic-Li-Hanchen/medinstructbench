"""Metrics of MedInstructBench: step segmentation and captioning of a video clip.

A prediction and its ground truth are both lists of steps:
    {"step_caption": "...", "step_caption_start": "MM:SS", "step_caption_end": "MM:SS"}
with timestamps in the time of the full video (minutes may exceed 59).

Per clip, with n predicted steps and m ground-truth steps:
- IoU: steps are matched one to one by caption similarity (Hungarian assignment on BERTScore
  F1, min(n, m) pairs); mean temporal IoU of the matched pairs. Unmatched steps are ignored.
- Time-matched IoU: same, but the assignment maximises temporal IoU (independent of captions).
- Merged IoU (mIoU): the steps of the finer partition are grouped, in temporal order, into
  one contiguous group per step of the coarser one; mean IoU of the best grouping. A pure
  merger or split of steps scores 1.
- Boundary Jaccard J_tau (tau = 1 s and 3 s): Jaccard index of the two sets of step
  boundaries, a boundary pair matching when it is at most tau apart.
- Step-count difference Delta = n - m, and its absolute value Delta_a.
- BLEU-4, ROUGE-L, BERTScore F1: caption similarity, averaged over the caption-matched pairs
  (and over the time-matched pairs, with a "_time_matched" suffix).
"""

from typing import Any, Dict, List, Tuple

import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer
from scipy.optimize import linear_sum_assignment

Segment = Dict[str, Any]

# BERTScore settings of the paper: RoBERTa-large, layer 17, no IDF weighting, no baseline
# rescaling (the bert-score default for English).
BERTSCORE_MODEL = "roberta-large"
BERTSCORE_LAYER = 17

# Caption metrics reported on the caption-matched pairs and on the time-matched pairs.
CAPTION_METRICS = ["bleu4", "rougeL", "bert_score"]

# Per-clip metrics, in the order of the summary.
METRICS = [
    "iou", "iou_time_matched", "merged_iou", "boundary_jaccard_1s", "boundary_jaccard_3s",
    "step_count_diff", "abs_step_count_diff",
    *CAPTION_METRICS, *[f"{m}_time_matched" for m in CAPTION_METRICS],
]


# ── Parsing ───────────────────────────────────────────────────────────────────

def ts_to_seconds(ts: str) -> float:
    """MM:SS → seconds."""
    parts = ts.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def steps_to_segments(steps: list) -> List[Segment]:
    """Steps → segments {caption, t_start, t_end}. Steps without valid MM:SS times are dropped."""
    segments = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        try:
            t_start = ts_to_seconds(step["step_caption_start"])
            t_end = ts_to_seconds(step["step_caption_end"])
        except (KeyError, ValueError, IndexError, AttributeError):
            continue
        segments.append({
            "caption": step.get("step_caption") or step.get("step", ""),
            "t_start": float(t_start),
            "t_end": float(t_end),
        })
    return segments


# ── Caption similarity (BERTScore) ────────────────────────────────────────────

# bert-score 0.3.x fails on empty strings and on captions longer than RoBERTa's 512 tokens
# with transformers >= 5. Empty captions get a placeholder; captions are cut to 100 words
# (such long captions are degenerate outputs). The paper's numbers use these rules.
_BERTSCORE_MAX_WORDS = 100


# RoBERTa tokenization of the captions. bert-score asks the tokenizer to add a leading space
# to each sentence ("standard"), but transformers >= 5 ignores that request, so the paper's
# numbers were computed without it ("paper": the first word is split, "W" + "ash" instead of
# "Wash"). The difference is about 0.01 in BERTScore, and up to 0.01 in IoU through the caption
# matching. Both variants are implemented here, so that the result does not depend on the
# installed transformers version.
TOKENIZATIONS = ("paper", "standard")


def use_tokenization(tokenization: str) -> None:
    """Make bert-score encode captions with the given tokenization (call before scoring)."""
    if tokenization not in TOKENIZATIONS:
        raise ValueError(f"tokenization must be one of {TOKENIZATIONS}")
    import bert_score.utils

    prefix = " " if tokenization == "standard" else ""

    def sent_encode(tokenizer, sent):
        sent = sent.strip()
        if sent == "":
            return tokenizer.build_inputs_with_special_tokens([])
        return tokenizer.encode(prefix + sent, add_special_tokens=True,
                                max_length=tokenizer.model_max_length, truncation=True)

    bert_score.utils.sent_encode = sent_encode


def _bertscore_caption(text: str) -> str:
    text = text.strip()
    if not text:
        return "(empty)"
    words = text.split()
    return text if len(words) <= _BERTSCORE_MAX_WORDS else " ".join(words[:_BERTSCORE_MAX_WORDS])


def similarity_matrix(gt: List[Segment], pred: List[Segment], scorer) -> np.ndarray:
    """BERTScore F1 of every (ground-truth step, predicted step) caption pair, shape (m, n)."""
    if not gt or not pred:
        return np.zeros((len(gt), len(pred)))
    refs = [_bertscore_caption(g["caption"]) for g in gt for _ in pred]
    cands = [_bertscore_caption(p["caption"]) for _ in gt for p in pred]
    _, _, f1 = scorer.score(cands=cands, refs=refs)
    return f1.numpy().reshape(len(gt), len(pred))


# ── Matching ──────────────────────────────────────────────────────────────────

def _interval_iou(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


def _seg_iou(a: Segment, b: Segment) -> float:
    return _interval_iou(a["t_start"], a["t_end"], b["t_start"], b["t_end"])


def match_by_caption(sim: np.ndarray) -> List[Tuple[int, int]]:
    """Hungarian assignment maximising BERTScore: min(m, n) pairs (gt index, pred index).
    Pairs with a negative score would be dropped (never observed without rescaling)."""
    if sim.size == 0:
        return []
    rows, cols = linear_sum_assignment(1.0 - sim)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if sim[i, j] >= 0.0]


def match_by_time(gt: List[Segment], pred: List[Segment]) -> List[Tuple[int, int]]:
    """Hungarian assignment maximising temporal IoU: min(m, n) pairs (gt index, pred index)."""
    if not gt or not pred:
        return []
    iou = np.array([[_seg_iou(g, p) for p in pred] for g in gt])
    rows, cols = linear_sum_assignment(1.0 - iou)
    return [(int(i), int(j)) for i, j in zip(rows, cols)]


# ── Temporal metrics ──────────────────────────────────────────────────────────

def _seg_iou_by_durations(gt: Segment, pred: Segment) -> float:
    """IoU with union = duration(gt) + duration(pred) - overlap. Equal to _seg_iou for
    well-formed steps (end >= start); used by the caption-matched IoU, as in the paper."""
    inter = max(0.0, min(gt["t_end"], pred["t_end"]) - max(gt["t_start"], pred["t_start"]))
    union = (gt["t_end"] - gt["t_start"]) + (pred["t_end"] - pred["t_start"]) - inter
    return inter / union if union > 0 else 0.0


def mean_pair_iou(gt: List[Segment], pred: List[Segment], pairs: List[Tuple[int, int]],
                  iou_fn=_seg_iou) -> float:
    """Mean temporal IoU over matched pairs (0 without pairs)."""
    return float(np.mean([iou_fn(gt[i], pred[j]) for i, j in pairs])) if pairs else 0.0


def _merged_iou_dp(reference: List[Segment], fine: List[Segment]) -> float:
    """Best order-preserving split of `fine` into len(reference) contiguous non-empty groups;
    mean IoU between each reference step and the span of its group (dynamic programming)."""
    n_ref, n_fine = len(reference), len(fine)
    neg_inf = float("-inf")
    dp = [[neg_inf] * (n_fine + 1) for _ in range(n_ref + 1)]
    dp[0][0] = 0.0
    for k in range(1, n_ref + 1):
        r_s, r_e = reference[k - 1]["t_start"], reference[k - 1]["t_end"]
        for j in range(k, n_fine - (n_ref - k) + 1):
            for j_prev in range(k - 1, j):
                if dp[k - 1][j_prev] == neg_inf:
                    continue
                val = dp[k - 1][j_prev] + _interval_iou(
                    r_s, r_e, fine[j_prev]["t_start"], fine[j - 1]["t_end"])
                if val > dp[k][j]:
                    dp[k][j] = val
    total = dp[n_ref][n_fine]
    return total / n_ref if total > neg_inf else 0.0


def merged_iou(gt: List[Segment], pred: List[Segment]) -> float:
    """Granularity-tolerant IoU; the partition with fewer steps is the reference. With equal
    step counts, this is the mean IoU of the i-th steps of both partitions."""
    if not gt or not pred:
        return 0.0
    gt_sorted = sorted(gt, key=lambda s: s["t_start"])
    pred_sorted = sorted(pred, key=lambda s: s["t_start"])
    reference, fine = ((gt_sorted, pred_sorted) if len(gt_sorted) <= len(pred_sorted)
                       else (pred_sorted, gt_sorted))
    return _merged_iou_dp(reference, fine)


def boundary_jaccard(gt: List[Segment], pred: List[Segment], tau: float) -> float:
    """Jaccard index of the boundary sets (first start, then every step end), matched one to
    one when at most `tau` seconds apart (greedy on sorted boundaries, optimal here)."""
    if not gt and not pred:
        return 1.0
    if not gt or not pred:
        return 0.0
    gt_sorted = sorted(gt, key=lambda s: s["t_start"])
    pred_sorted = sorted(pred, key=lambda s: s["t_start"])
    b_gt = [gt_sorted[0]["t_start"]] + [s["t_end"] for s in gt_sorted]
    b_pred = [pred_sorted[0]["t_start"]] + [s["t_end"] for s in pred_sorted]
    i = j = matched = 0
    while i < len(b_gt) and j < len(b_pred):
        if abs(b_gt[i] - b_pred[j]) <= tau:
            matched += 1
            i += 1
            j += 1
        elif b_gt[i] < b_pred[j]:
            i += 1
        else:
            j += 1
    total = len(b_gt) + len(b_pred) - matched
    return matched / total if total > 0 else 1.0


# ── Caption metrics ───────────────────────────────────────────────────────────

_smoothing = SmoothingFunction().method1
_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def caption_metrics(gt: List[Segment], pred: List[Segment], pairs: List[Tuple[int, int]],
                    sim: np.ndarray) -> Dict[str, float]:
    """BLEU-4 (whitespace tokens, lower case, smoothing method 1), ROUGE-L F and BERTScore F1,
    averaged over the matched pairs (0 without pairs)."""
    if not pairs:
        return {m: 0.0 for m in CAPTION_METRICS}
    bleu, rouge, bert = [], [], []
    for i, j in pairs:
        ref, hyp = gt[i]["caption"], pred[j]["caption"]
        bleu.append(sentence_bleu([ref.lower().split()], hyp.lower().split(),
                                  weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=_smoothing))
        rouge.append(_rouge.score(ref, hyp)["rougeL"].fmeasure)
        bert.append(float(sim[i, j]))
    return {"bleu4": float(np.mean(bleu)), "rougeL": float(np.mean(rouge)),
            "bert_score": float(np.mean(bert))}


# ── One clip ──────────────────────────────────────────────────────────────────

def score_clip(gt_steps: list, pred_steps, scorer, details: bool = False) -> Dict[str, Any]:
    """All metrics of one clip. `pred_steps` that is not a list (unparsed output) counts as an
    empty prediction, which scores 0 everywhere (Delta = -m)."""
    gt = steps_to_segments(gt_steps)
    pred = steps_to_segments(pred_steps if isinstance(pred_steps, list) else [])
    return score_segments(gt, pred, scorer, details=details)


def score_segments(gt: List[Segment], pred: List[Segment], scorer,
                   details: bool = False) -> Dict[str, Any]:
    """All metrics of one clip from segments {caption, t_start, t_end} (seconds, may be
    fractional), e.g. synthetic predictions that are not written as MM:SS steps."""
    m, n = len(gt), len(pred)
    out: Dict[str, Any] = {"n_gt": m, "n_pred": n}

    if n == 0:
        out.update({k: 0.0 for k in METRICS})
        out.update({"step_count_diff": float(-m), "abs_step_count_diff": float(m),
                    "caption_pairs": [], "time_pairs": []})
        return out

    sim = similarity_matrix(gt, pred, scorer)
    cap_pairs = match_by_caption(sim)
    time_pairs = match_by_time(gt, pred)
    out.update({
        "iou": mean_pair_iou(gt, pred, cap_pairs, iou_fn=_seg_iou_by_durations),
        "iou_time_matched": mean_pair_iou(gt, pred, time_pairs),
        "merged_iou": merged_iou(gt, pred),
        "boundary_jaccard_1s": boundary_jaccard(gt, pred, tau=1.0),
        "boundary_jaccard_3s": boundary_jaccard(gt, pred, tau=3.0),
        "step_count_diff": float(n - m),
        "abs_step_count_diff": float(abs(n - m)),
    })
    out.update(caption_metrics(gt, pred, cap_pairs, sim))
    out.update({f"{k}_time_matched": v
                for k, v in caption_metrics(gt, pred, time_pairs, sim).items()})
    out["caption_pairs"] = [list(p) for p in cap_pairs]
    out["time_pairs"] = [list(p) for p in time_pairs]
    if details:
        out["similarity_matrix"] = sim.round(4).tolist()
    return out
