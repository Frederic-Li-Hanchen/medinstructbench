"""
Reward functions for GRPO training on multi-step localisation and captioning.

Each function follows the Time-R1 convention:
    reward_fn(completions, solution, **kwargs) -> list[float]

  - completions       : model output strings, one per generation
  - solution          : ground-truth steps_list dicts, one per generation
                        (already tiled by num_generations by the trainer)
  - **kwargs          : extra metadata forwarded by the trainer

Configurable axes (all exposed as keyword arguments):

  iou_mode            : "plain"     – raw temporal IoU
                        "v2_linear" – IoU × linear boundary penalty (Time-R1 v2,
                                      normalised by segment duration D)
                        "v2_exp"    – IoU × exponential boundary penalty
                                      exp(−λ · |e_k − g_k| / D), default λ=2
                        Default: "v2_exp" (recommended for training).
                        "v2_linear" and "v2_exp" require segment_durations.

  iou_lambda          : decay rate λ for "v2_exp" (default: 2.0)

  matching            : "hungarian"      – optimal assignment, averaged over
                                           min(n_pred, n_gt) matched pairs;
                                           step-count mismatch not penalised
                        "hungarian_full" – optimal assignment, averaged over
                                           max(n_pred, n_gt); unmatched steps
                                           contribute 0, penalising both under-
                                           and oversegmentation
                        "sequential"     – positional match (step i → GT step i),
                                           averaged over min(n_pred, n_gt) pairs
                        Default: "hungarian"

  caption_metric      : "rouge_l"   – ROUGE-L F1 (fast, no extra model)
                        "embedding"  – cosine similarity via all-MiniLM-L6-v2
                                       (semantic, requires sentence-transformers)
                        Default: "rouge_l"

  segment_durations   : list[float] – one segment duration per generation,
                        required when iou_mode is "v2_linear" or "v2_exp"

  count_reward_mu     : float – decay rate μ for the step-count reward
                        exp(−μ · |n_pred − n_gt| / n_gt).  Default: 2.0.
                        Larger values penalise count mismatch more harshly.

  bj_taus             : tolerances τ (seconds) of the soft boundary Jaccard
                        reward (step_boundary_reward), averaged with equal
                        weights.  Default: (1, 2, 3, 4, 5).

Reward weights applied by the trainer (format: 0.0, step_iou: 1.0, step_caption: 0.0, step_count: 0.0).
"""

import json
import math
import re
from typing import Any

import numpy as np
from rouge_score import rouge_scorer as rouge_scorer_module
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> block produced by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_json_text(text: str) -> str:
    """Strip markdown code fences (```json ... ``` or ``` ... ```) if present."""
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_steps(completion: str) -> list[dict] | None:
    """
    Parse a model completion into a list of step dicts.

    Expected JSON schema::

        {
          "steps_list": [
            {
              "step_caption":       str,
              "step_caption_start": "MM:SS",
              "step_caption_end":   "MM:SS"
            },
            ...
          ]
        }

    Returns a list of step dicts on success, None on any parse/validation failure.
    """
    text = _strip_thinking(completion)
    text = _extract_json_text(text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    steps = data.get("steps_list")
    if not isinstance(steps, list) or len(steps) == 0:
        return None

    required = {"step_caption", "step_caption_start", "step_caption_end"}
    for step in steps:
        if not isinstance(step, dict) or not required.issubset(step.keys()):
            return None

    return steps


def _ts_to_sec(ts: str) -> float:
    """Convert 'MM:SS', 'M:SS', or a plain float-string to seconds."""
    ts = str(ts).strip()
    if ":" in ts:
        parts = ts.split(":", 1)
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


# ---------------------------------------------------------------------------
# GT offset correction (clip-relative training, option B)
# ---------------------------------------------------------------------------

def _offset_steps(steps: list[dict], offset_sec: float) -> list[dict]:
    """
    Return a copy of ``steps`` with all timestamps shifted down by ``offset_sec``.

    Used to convert ground-truth absolute timestamps to clip-relative ones so
    that they can be compared against model predictions that start at 00:00.
    Timestamps are stored as plain-float strings so that ``_ts_to_sec`` can
    handle them in the IoU helpers below.
    """
    out = []
    for step in steps:
        new = dict(step)
        try:
            new["step_caption_start"] = str(
                max(0.0, _ts_to_sec(step["step_caption_start"]) - offset_sec)
            )
            new["step_caption_end"] = str(
                max(0.0, _ts_to_sec(step["step_caption_end"]) - offset_sec)
            )
        except (KeyError, ValueError):
            pass
        out.append(new)
    return out


# ---------------------------------------------------------------------------
# Temporal IoU and boundary penalties
# ---------------------------------------------------------------------------

def _temporal_iou(ps: float, pe: float, gs: float, ge: float) -> float:
    """Temporal IoU between predicted interval [ps, pe] and GT interval [gs, ge]."""
    intersection = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return intersection / union if union > 0.0 else 0.0


def _boundary_penalty(e_val: float, g_val: float, D: float, mode: str, lam: float) -> float:
    """
    Scalar multiplier penalising the mismatch between a predicted boundary
    e_val and the ground-truth boundary g_val, normalised by segment duration D.

    Args:
        e_val: predicted boundary in seconds
        g_val: GT boundary in seconds
        D    : segment duration used for normalisation (seconds)
        mode : "plain" (no penalty), "v2_linear", or "v2_exp"
        lam  : exponential decay rate (only used when mode="v2_exp")

    Returns:
        1.0 for "plain" (no effect)
        max(0, 1 − |e−g|/D)                    for "v2_linear"  → in [0, 1]
        exp(−λ · |e−g|/D)                       for "v2_exp"    → in (0, 1]
    """
    if mode == "plain" or D <= 0.0:
        return 1.0
    err = abs(e_val - g_val)
    if mode == "v2_linear":
        return max(0.0, 1.0 - err / D)
    if mode == "v2_exp":
        return math.exp(-lam * err / D)
    raise ValueError(f"Unknown iou_mode: {mode!r}. Choose 'plain', 'v2_linear', or 'v2_exp'.")


def _build_iou_matrix(
    pred_steps: list[dict],
    gt_steps: list[dict],
    iou_mode: str = "v2_exp",
    segment_duration: float | None = None,
    iou_lambda: float = 2.0,
) -> np.ndarray:
    """
    Build an (n_pred × n_gt) matrix of per-step IoU values,
    optionally multiplied by boundary alignment penalties.

    Raises ValueError if a v2 mode is requested without segment_duration.
    """
    if iou_mode != "plain" and segment_duration is None:
        raise ValueError(
            f"iou_mode={iou_mode!r} requires segment_duration to be provided "
            "via the segment_durations kwarg."
        )
    D = segment_duration or 1.0  # only reaches this for "plain" mode

    n_pred, n_gt = len(pred_steps), len(gt_steps)
    mat = np.zeros((n_pred, n_gt), dtype=float)
    for i, ps in enumerate(pred_steps):
        try:
            ps_s = _ts_to_sec(ps["step_caption_start"])
            ps_e = _ts_to_sec(ps["step_caption_end"])
        except (KeyError, ValueError):
            continue
        for j, gs in enumerate(gt_steps):
            try:
                gs_s = _ts_to_sec(gs["step_caption_start"])
                gs_e = _ts_to_sec(gs["step_caption_end"])
            except (KeyError, ValueError):
                continue
            iou = _temporal_iou(ps_s, ps_e, gs_s, gs_e)
            if iou > 0.0:
                p_start = _boundary_penalty(ps_s, gs_s, D, iou_mode, iou_lambda)
                p_end = _boundary_penalty(ps_e, gs_e, D, iou_mode, iou_lambda)
                mat[i, j] = iou * p_start * p_end
    return mat


# ---------------------------------------------------------------------------
# Matching strategies
# ---------------------------------------------------------------------------

def _hungarian_mean(cost_matrix: np.ndarray) -> float:
    """
    Return the mean cost of the optimal Hungarian assignment (maximisation).

    Denominator = min(n_pred, n_gt) — only matched pairs count.
    Unmatched steps on either side are ignored, so step-count mismatch is
    not penalised.  Use _hungarian_mean_full to penalise undersegmentation.
    """
    if cost_matrix.size == 0:
        return 0.0
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    return float(cost_matrix[row_ind, col_ind].mean()) if len(row_ind) > 0 else 0.0


def _hungarian_mean_full(cost_matrix: np.ndarray) -> float:
    """
    Return the mean cost of the optimal Hungarian assignment normalised by
    max(n_pred, n_gt) instead of min(n_pred, n_gt).

    Unmatched steps contribute 0 to the numerator, so the reward is
    proportionally reduced whenever the predicted count differs from the GT
    count.  This creates a direct gradient signal for step-count accuracy
    and penalises both undersegmentation (too few steps predicted) and
    oversegmentation (too many steps predicted).

    Example: 2 predictions matched to 6 GT steps, mean matched score = 0.8
        hungarian      → 0.8   (denominator = 2, unmatched GT ignored)
        hungarian_full → 0.267 (denominator = 6, 4 unmatched GT contribute 0)
    """
    if cost_matrix.size == 0:
        return 0.0
    n_max = max(cost_matrix.shape)
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    matched_sum = float(cost_matrix[row_ind, col_ind].sum()) if len(row_ind) > 0 else 0.0
    return matched_sum / n_max


def _sequential_mean(cost_matrix: np.ndarray) -> float:
    """
    Positional matching: align predicted step i to GT step i.
    Averages over min(n_pred, n_gt) matched pairs, so extra steps on either
    side receive no credit but do not break the match for the others.
    """
    n = min(cost_matrix.shape[0], cost_matrix.shape[1])
    if n == 0:
        return 0.0
    return float(np.diag(cost_matrix[:n, :n]).mean())


def _apply_matching(cost_matrix: np.ndarray, matching: str) -> float:
    """Dispatch to the chosen matching strategy."""
    if matching == "hungarian":
        return _hungarian_mean(cost_matrix)
    if matching == "hungarian_full":
        return _hungarian_mean_full(cost_matrix)
    if matching == "sequential":
        return _sequential_mean(cost_matrix)
    raise ValueError(f"Unknown matching: {matching!r}. Choose 'hungarian', 'hungarian_full', or 'sequential'.")


# ---------------------------------------------------------------------------
# Caption similarity matrices
# ---------------------------------------------------------------------------

# Shared ROUGE-L scorer (initialised once at module load).
_rouge = rouge_scorer_module.RougeScorer(["rougeL"], use_stemmer=True)

# Lazy-loaded sentence embedding model.
_embedding_model = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "caption_metric='embedding' requires sentence-transformers. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _build_caption_matrix(
    pred_steps: list[dict],
    gt_steps: list[dict],
    caption_metric: str = "rouge_l",
) -> np.ndarray:
    """
    Build an (n_pred × n_gt) matrix of pairwise caption similarity scores.

    For "rouge_l": ROUGE-L F1 in [0, 1].
    For "embedding": cosine similarity via all-MiniLM-L6-v2, clipped to [0, 1].
    """
    n_pred, n_gt = len(pred_steps), len(gt_steps)
    mat = np.zeros((n_pred, n_gt), dtype=float)

    if caption_metric == "rouge_l":
        for i, ps in enumerate(pred_steps):
            pred_cap = ps.get("step_caption", "").strip()
            for j, gs in enumerate(gt_steps):
                gt_cap = gs.get("step_caption", "").strip()
                if pred_cap and gt_cap:
                    mat[i, j] = _rouge.score(gt_cap, pred_cap)["rougeL"].fmeasure

    elif caption_metric == "embedding":
        model = _get_embedding_model()
        pred_caps = [ps.get("step_caption", "") for ps in pred_steps]
        gt_caps = [gs.get("step_caption", "") for gs in gt_steps]
        # Replace empty captions with a placeholder so encode() doesn't fail.
        all_caps = [c if c.strip() else "[EMPTY]" for c in pred_caps + gt_caps]
        embs = model.encode(all_caps, convert_to_numpy=True, normalize_embeddings=True)
        pred_embs = embs[:n_pred]
        gt_embs = embs[n_pred:]
        # Cosine similarity = dot product of L2-normalised vectors; clip to [0, 1].
        mat = np.clip(pred_embs @ gt_embs.T, 0.0, 1.0)

    else:
        raise ValueError(
            f"Unknown caption_metric: {caption_metric!r}. Choose 'rouge_l' or 'embedding'."
        )

    return mat


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------

def format_reward(completions: list[str], solution: list[Any], **kwargs) -> list[float]:
    """
    Binary reward: 1.0 if the completion is valid JSON containing a non-empty
    ``steps_list`` where every step has the three required fields; 0.0 otherwise.
    """
    return [1.0 if _parse_steps(c) is not None else 0.0 for c in completions]


def step_iou_reward(
    completions: list[str],
    solution: list[Any],
    iou_mode: str = "v2_exp",
    matching: str = "hungarian",
    iou_lambda: float = 2.0,
    segment_durations: list[float] | None = None,
    segment_start_secs: list[float] | None = None,
    **kwargs,
) -> list[float]:
    """
    Matching-based temporal IoU reward.

    Args:
        completions        : model output strings
        solution           : ground-truth steps_list dicts (one per generation)
        iou_mode           : "plain" | "v2_linear" | "v2_exp"
        matching           : "hungarian" | "sequential"
        iou_lambda         : decay rate for "v2_exp" (default 2.0)
        segment_durations  : list of segment durations in seconds, required for
                             "v2_linear" and "v2_exp"
        segment_start_secs : list of clip start times in seconds.  When provided,
                             GT timestamps are shifted by -segment_start_sec before
                             IoU computation so they align with the model's
                             clip-relative (00:00-based) predictions (option B).
    """
    rewards = []
    for idx, (completion, gt_steps) in enumerate(zip(completions, solution)):
        pred_steps = _parse_steps(completion)
        if pred_steps is None or not gt_steps:
            rewards.append(0.0)
            continue
        seg_dur = segment_durations[idx] if segment_durations is not None else None
        # Offset GT timestamps to clip-relative coordinates when requested.
        if segment_start_secs is not None and segment_start_secs[idx] != 0.0:
            gt_steps = _offset_steps(gt_steps, segment_start_secs[idx])
        iou_mat = _build_iou_matrix(pred_steps, gt_steps, iou_mode, seg_dur, iou_lambda)
        rewards.append(_apply_matching(iou_mat, matching))
    return rewards


def _internal_boundaries(steps: list[dict]) -> list[float]:
    """
    Sorted internal step boundaries in seconds: the end of every step except the
    last one, after sorting by start time. The clip start and end are left out,
    since they are shared by every prediction and would reward any output.
    Steps with unparseable timestamps are skipped.
    """
    spans = []
    for step in steps:
        try:
            spans.append((_ts_to_sec(step["step_caption_start"]), _ts_to_sec(step["step_caption_end"])))
        except (KeyError, ValueError, TypeError):
            continue
    spans.sort()
    return [end for _, end in spans[:-1]]


def _boundary_credit(d: float, taus: tuple[float, ...]) -> float:
    """
    Partial credit for a boundary error of d seconds: mean over τ of
    max(0, 1 − d / (τ + 1)). The τ + 1 matches the evaluation's boundary
    Jaccard, which counts a boundary as matched when d ≤ τ: with whole-second
    timestamps, every τ still gives credit at d = τ and none beyond.
    """
    return float(np.mean([max(0.0, 1.0 - d / (tau + 1.0)) for tau in taus]))


def _soft_boundary_jaccard(pred_b: list[float], gt_b: list[float], taus: tuple[float, ...]) -> float:
    """
    Soft boundary Jaccard: S / (|B_gt| + |B_pred| − S), where S is the total
    credit of an order-preserving one-to-one pairing of predicted and GT
    boundaries that maximises S (dynamic programming, O(n·m)). Unpaired
    boundaries get 0. With full credit for every pair this is the hard
    boundary Jaccard; 1.0 when neither side has an internal boundary.
    """
    if not pred_b and not gt_b:
        return 1.0
    if not pred_b or not gt_b:
        return 0.0
    n, m = len(gt_b), len(pred_b)
    dp = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = max(
                dp[i - 1, j],
                dp[i, j - 1],
                dp[i - 1, j - 1] + _boundary_credit(abs(gt_b[i - 1] - pred_b[j - 1]), taus),
            )
    s = dp[n, m]
    return float(s / (n + m - s))


def step_boundary_reward(
    completions: list[str],
    solution: list[Any],
    bj_taus: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0),
    segment_start_secs: list[float] | None = None,
    **kwargs,
) -> list[float]:
    """
    Soft boundary Jaccard reward: compares step boundaries instead of matching
    steps, so differences in granularity are handled without an assignment
    (an extra or missing boundary is unpaired and lowers the score).

    Args:
        completions        : model output strings
        solution           : ground-truth steps_list dicts (one per generation)
        bj_taus            : tolerances τ (seconds) averaged with equal weights
        segment_start_secs : clip start times in seconds; GT timestamps are shifted
                             to clip-relative coordinates, as in step_iou_reward.

    A GT clip with a single step has no internal boundary: a single-step
    prediction scores 1.0 and any multi-step prediction 0.0.
    """
    rewards = []
    for idx, (completion, gt_steps) in enumerate(zip(completions, solution)):
        pred_steps = _parse_steps(completion)
        if pred_steps is None or not gt_steps:
            rewards.append(0.0)
            continue
        if segment_start_secs is not None and segment_start_secs[idx] != 0.0:
            gt_steps = _offset_steps(gt_steps, segment_start_secs[idx])
        rewards.append(_soft_boundary_jaccard(
            _internal_boundaries(pred_steps), _internal_boundaries(gt_steps), tuple(bj_taus),
        ))
    return rewards


def step_count_reward(
    completions: list[str],
    solution: list[Any],
    count_reward_mu: float = 2.0,
    **kwargs,
) -> list[float]:
    """
    Step-count accuracy reward: exp(−μ · |n_pred − n_gt| / n_gt).

    Returns 1.0 when predicted count equals GT count, decaying exponentially
    with the *relative* count error (normalised by n_gt so that a deficit of
    3 on a 9-step clip is penalised equally to a deficit of 1 on a 3-step clip).

    Completions that cannot be parsed receive 0.0.
    """
    rewards = []
    for completion, gt_steps in zip(completions, solution):
        pred_steps = _parse_steps(completion)
        if pred_steps is None or not gt_steps:
            rewards.append(0.0)
            continue
        n_pred = len(pred_steps)
        n_gt = len(gt_steps)
        relative_error = abs(n_pred - n_gt) / n_gt
        rewards.append(math.exp(-count_reward_mu * relative_error))
    return rewards


def step_caption_reward(
    completions: list[str],
    solution: list[Any],
    matching: str = "hungarian",
    caption_metric: str = "rouge_l",
    **kwargs,
) -> list[float]:
    """
    Matching-based caption similarity reward.

    Args:
        completions    : model output strings
        solution       : ground-truth steps_list dicts (one per generation)
        matching       : "hungarian" | "sequential"
        caption_metric : "rouge_l" | "embedding"
    """
    rewards = []
    for completion, gt_steps in zip(completions, solution):
        pred_steps = _parse_steps(completion)
        if pred_steps is None or not gt_steps:
            rewards.append(0.0)
            continue
        cap_mat = _build_caption_matrix(pred_steps, gt_steps, caption_metric)
        rewards.append(_apply_matching(cap_mat, matching))
    return rewards


# ---------------------------------------------------------------------------
# Combined reward (for evaluation / sanity checks outside the trainer)
# ---------------------------------------------------------------------------

REWARD_WEIGHTS: dict[str, float] = {
    "format": 0.0,
    "step_iou": 1.0,
    "step_caption": 0.0,
    "step_count": 0.0,
}

REWARD_FNS: list[tuple[str, callable]] = [
    ("format", format_reward),
    ("step_iou", step_iou_reward),
    ("step_caption", step_caption_reward),
    ("step_count", step_count_reward),
]


def combined_reward(
    completions: list[str],
    solution: list[Any],
    iou_mode: str = "v2_exp",
    matching: str = "hungarian",
    iou_lambda: float = 2.0,
    segment_durations: list[float] | None = None,
    segment_start_secs: list[float] | None = None,
    caption_metric: str = "rouge_l",
    count_reward_mu: float = 2.0,
    **kwargs,
) -> list[float]:
    """Weighted sum of all four rewards. Useful for off-line evaluation."""
    fmt = format_reward(completions, solution)
    iou = step_iou_reward(
        completions, solution,
        iou_mode=iou_mode, matching=matching,
        iou_lambda=iou_lambda, segment_durations=segment_durations,
        segment_start_secs=segment_start_secs,
    )
    cap = step_caption_reward(completions, solution, matching=matching, caption_metric=caption_metric)
    cnt = step_count_reward(completions, solution, count_reward_mu=count_reward_mu)
    w = REWARD_WEIGHTS
    return [
        w["format"] * f + w["step_iou"] * i + w["step_caption"] * c + w["step_count"] * n
        for f, i, c, n in zip(fmt, iou, cap, cnt)
    ]
