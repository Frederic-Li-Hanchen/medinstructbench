"""Unit tests of eval/metrics.py (no BERTScore model needed).

Run with:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from metrics import (  # noqa: E402
    boundary_jaccard, caption_metrics, match_by_caption, match_by_time, mean_pair_iou,
    merged_iou, score_clip, steps_to_segments, ts_to_seconds,
)


def steps(*spans, caption="step"):
    """[(start_s, end_s), ...] → steps in the MM:SS format."""
    fmt = lambda t: f"{t // 60:02d}:{t % 60:02d}"
    return [{"step_caption": caption, "step_caption_start": fmt(s), "step_caption_end": fmt(e)}
            for s, e in spans]


def segs(*spans):
    return steps_to_segments(steps(*spans))


class FakeScorer:
    """Stands in for BERTScorer: F1 = 1 for identical captions, 0.5 otherwise."""
    def score(self, cands, refs):
        import torch
        f1 = torch.tensor([1.0 if c == r else 0.5 for c, r in zip(cands, refs)])
        return f1, f1, f1


def test_timestamps():
    assert ts_to_seconds("01:05") == 65
    assert ts_to_seconds("75:00") == 4500
    bad = [{"step_caption": "x", "step_caption_start": "1:05.5", "step_caption_end": "01:10"},
           {"step_caption": "x"}, "not a step"]
    assert steps_to_segments(bad) == []


def test_merged_iou_is_one_for_pure_merges_and_splits():
    gt = segs((0, 10), (10, 20), (20, 30), (30, 40))
    assert merged_iou(gt, segs((0, 20), (20, 40))) == 1.0       # merger
    assert merged_iou(segs((0, 20), (20, 40)), gt) == 1.0       # split
    assert merged_iou(gt, gt) == 1.0


def test_merged_iou_equal_counts_is_sequential():
    gt = segs((0, 10), (10, 20))
    pred = segs((0, 5), (5, 20))
    assert merged_iou(gt, pred) == pytest.approx((0.5 + 10 / 15) / 2)


def test_boundary_jaccard():
    gt = segs((0, 10), (10, 20))                     # boundaries 0, 10, 20
    assert boundary_jaccard(gt, segs((0, 12), (12, 20)), tau=3.0) == 1.0
    assert boundary_jaccard(gt, segs((0, 12), (12, 20)), tau=1.0) == pytest.approx(2 / 4)
    assert boundary_jaccard(gt, segs((0, 20)), tau=1.0) == pytest.approx(2 / 3)
    assert boundary_jaccard(gt, [], tau=1.0) == 0.0


def test_matching():
    gt = segs((0, 10), (10, 20))
    pred = segs((10, 20), (0, 10))
    assert sorted(match_by_time(gt, pred)) == [(0, 1), (1, 0)]
    sim = np.array([[0.2, 0.9], [0.8, 0.1]])
    assert sorted(match_by_caption(sim)) == [(0, 1), (1, 0)]
    assert mean_pair_iou(gt, pred, [(0, 1), (1, 0)]) == 1.0
    assert mean_pair_iou(gt, pred, []) == 0.0


def test_caption_metrics_identical_captions():
    gt = steps_to_segments(steps((0, 10), caption="apply gentle pressure to the wound"))
    sim = np.ones((1, 1))
    out = caption_metrics(gt, gt, [(0, 0)], sim)
    assert out["bleu4"] == pytest.approx(1.0)
    assert out["rougeL"] == pytest.approx(1.0)
    assert out["bert_score"] == 1.0


def test_score_clip_empty_or_unparsed_prediction_scores_zero():
    gt = steps((0, 10), (10, 20), (20, 30))
    for pred in ([], "not parsed", None):
        out = score_clip(gt, pred, FakeScorer())
        assert out["n_pred"] == 0 and out["n_gt"] == 3
        assert out["iou"] == out["merged_iou"] == out["bert_score"] == 0.0
        assert out["step_count_diff"] == -3.0 and out["abs_step_count_diff"] == 3.0


def test_tokenizations():
    """'standard' adds the leading space; 'paper' does not (needs the RoBERTa tokenizer)."""
    utils = pytest.importorskip("bert_score.utils")
    from metrics import use_tokenization
    try:
        tok = utils.get_tokenizer("roberta-large")
    except Exception as exc:  # offline without a cached tokenizer
        pytest.skip(f"RoBERTa tokenizer unavailable: {exc}")
    use_tokenization("standard")
    assert tok.convert_ids_to_tokens(utils.sent_encode(tok, "Wash your hands"))[1] == "ĠWash"
    use_tokenization("paper")
    assert tok.convert_ids_to_tokens(utils.sent_encode(tok, "Wash your hands"))[1:3] == ["W", "ash"]
    with pytest.raises(ValueError):
        use_tokenization("other")


def test_score_clip_perfect_prediction():
    gt = steps((0, 10), (10, 20))
    out = score_clip(gt, gt, FakeScorer())
    for key in ("iou", "iou_time_matched", "merged_iou", "boundary_jaccard_1s",
                "boundary_jaccard_3s", "bert_score"):
        assert out[key] == 1.0, key
    assert out["step_count_diff"] == 0.0
