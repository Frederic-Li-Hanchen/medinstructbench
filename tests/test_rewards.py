"""
Unit tests of training/rewards.py

Run with:  python -m pytest tests/ -v
"""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from rewards import (
    REWARD_WEIGHTS,
    _apply_matching,
    _boundary_credit,
    _boundary_penalty,
    _build_caption_matrix,
    _build_iou_matrix,
    _hungarian_mean,
    _parse_steps,
    _sequential_mean,
    _temporal_iou,
    _ts_to_sec,
    combined_reward,
    format_reward,
    step_boundary_reward,
    step_caption_reward,
    step_count_reward,
    step_iou_reward,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_steps(*intervals: tuple[str, str, str]) -> list[dict]:
    """Build a steps_list from (caption, start, end) tuples (MM:SS strings)."""
    return [
        {
            "step_caption": caption,
            "step_caption_start": start,
            "step_caption_end": end,
        }
        for caption, start, end in intervals
    ]


def make_completion(steps: list[dict]) -> str:
    """Wrap a steps_list in the expected JSON envelope."""
    return json.dumps({"steps_list": steps})


GT_2 = make_steps(
    ("Turn the patient's head 45 degrees", "00:12", "00:43"),
    ("Bring the patient to supine position", "00:43", "01:13"),
)

GT_5 = make_steps(
    ("Understand the mechanism", "01:14", "01:32"),
    ("Sit up straight", "01:32", "01:38"),
    ("Squeeze shoulder blades together", "01:38", "01:42"),
    ("Keep shoulders down", "01:42", "02:05"),
    ("Hold for 5 seconds and repeat", "02:05", "02:12"),
)

# Segment duration for GT_2: 01:13 - 00:12 = 61 s
SEG_DUR_2 = 61.0
# Segment duration for GT_5: 02:12 - 01:14 = 58 s
SEG_DUR_5 = 58.0


# ---------------------------------------------------------------------------
# _ts_to_sec
# ---------------------------------------------------------------------------

class TestTsToSec(unittest.TestCase):
    def test_standard_mm_ss(self):
        self.assertAlmostEqual(_ts_to_sec("01:14"), 74.0)

    def test_single_digit_minute(self):
        self.assertAlmostEqual(_ts_to_sec("0:43"), 43.0)

    def test_zero(self):
        self.assertAlmostEqual(_ts_to_sec("00:00"), 0.0)

    def test_float_seconds(self):
        self.assertAlmostEqual(_ts_to_sec("01:14.5"), 74.5)

    def test_plain_float_string(self):
        self.assertAlmostEqual(_ts_to_sec("74.0"), 74.0)

    def test_large_minute(self):
        self.assertAlmostEqual(_ts_to_sec("10:00"), 600.0)

    def test_whitespace_stripped(self):
        self.assertAlmostEqual(_ts_to_sec(" 01:14 "), 74.0)


# ---------------------------------------------------------------------------
# _temporal_iou
# ---------------------------------------------------------------------------

class TestTemporalIoU(unittest.TestCase):
    def test_perfect_overlap(self):
        self.assertAlmostEqual(_temporal_iou(10, 20, 10, 20), 1.0)

    def test_no_overlap(self):
        self.assertAlmostEqual(_temporal_iou(0, 10, 20, 30), 0.0)

    def test_partial_overlap(self):
        # [0,20] ∩ [10,30] = 10; union = 30
        self.assertAlmostEqual(_temporal_iou(0, 20, 10, 30), 10 / 30)

    def test_containment(self):
        # [5,15] ⊂ [0,20]: intersection=10, union=20
        self.assertAlmostEqual(_temporal_iou(5, 15, 0, 20), 0.5)

    def test_zero_length_interval(self):
        self.assertAlmostEqual(_temporal_iou(5, 5, 5, 5), 0.0)

    def test_touching_no_overlap(self):
        self.assertAlmostEqual(_temporal_iou(0, 10, 10, 20), 0.0)


# ---------------------------------------------------------------------------
# _boundary_penalty
# ---------------------------------------------------------------------------

class TestBoundaryPenalty(unittest.TestCase):
    # --- plain (no penalty) ---
    def test_plain_perfect(self):
        self.assertAlmostEqual(_boundary_penalty(10, 10, 60, "plain", 2.0), 1.0)

    def test_plain_large_error(self):
        # mode=plain always returns 1.0 regardless of error
        self.assertAlmostEqual(_boundary_penalty(0, 60, 60, "plain", 2.0), 1.0)

    # --- v2_linear ---
    def test_v2_linear_perfect(self):
        self.assertAlmostEqual(_boundary_penalty(10, 10, 60, "v2_linear", 2.0), 1.0)

    def test_v2_linear_half_segment_error(self):
        # error = D/2 → 1 - 0.5 = 0.5
        self.assertAlmostEqual(_boundary_penalty(0, 30, 60, "v2_linear", 2.0), 0.5)

    def test_v2_linear_full_segment_error(self):
        # error = D → 0
        self.assertAlmostEqual(_boundary_penalty(0, 60, 60, "v2_linear", 2.0), 0.0)

    def test_v2_linear_beyond_segment_clips_to_zero(self):
        # error > D → clipped to 0
        self.assertAlmostEqual(_boundary_penalty(0, 90, 60, "v2_linear", 2.0), 0.0)

    def test_v2_linear_in_range(self):
        result = _boundary_penalty(5, 20, 60, "v2_linear", 2.0)
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    # --- v2_exp ---
    def test_v2_exp_perfect(self):
        # exp(0) = 1
        self.assertAlmostEqual(_boundary_penalty(10, 10, 60, "v2_exp", 2.0), 1.0)

    def test_v2_exp_never_zero(self):
        # Asymptotically approaches 0 but never reaches it
        result = _boundary_penalty(0, 60, 60, "v2_exp", 2.0)
        self.assertGreater(result, 0.0)
        self.assertAlmostEqual(result, math.exp(-2.0))

    def test_v2_exp_half_segment_error(self):
        # error = D/2 → exp(-λ/2) = exp(-1) ≈ 0.368 for λ=2
        self.assertAlmostEqual(
            _boundary_penalty(0, 30, 60, "v2_exp", 2.0),
            math.exp(-1.0),
        )

    def test_v2_exp_slower_than_linear_at_large_error(self):
        # At error=D, exp gives exp(-2) ≈ 0.135 vs linear giving 0.0
        linear = _boundary_penalty(0, 60, 60, "v2_linear", 2.0)
        exp_ = _boundary_penalty(0, 60, 60, "v2_exp", 2.0)
        self.assertGreater(exp_, linear)

    def test_v2_exp_lambda_controls_decay(self):
        # Higher λ → steeper decay
        slow = _boundary_penalty(0, 30, 60, "v2_exp", 1.0)
        fast = _boundary_penalty(0, 30, 60, "v2_exp", 3.0)
        self.assertGreater(slow, fast)

    def test_v2_exp_in_range(self):
        result = _boundary_penalty(5, 20, 60, "v2_exp", 2.0)
        self.assertGreater(result, 0.0)
        self.assertLessEqual(result, 1.0)

    # --- invalid mode ---
    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            _boundary_penalty(0, 10, 60, "unknown", 2.0)

    # --- zero or negative D ---
    def test_zero_D_returns_one(self):
        # D<=0 is degenerate: penalty is defined as 1.0
        self.assertAlmostEqual(_boundary_penalty(0, 10, 0, "v2_exp", 2.0), 1.0)


# ---------------------------------------------------------------------------
# _build_iou_matrix
# ---------------------------------------------------------------------------

class TestBuildIoUMatrix(unittest.TestCase):
    def test_plain_perfect_match(self):
        mat = _build_iou_matrix(GT_2, GT_2, iou_mode="plain")
        # Diagonal should be 1.0 (perfect IoU)
        np.testing.assert_allclose(np.diag(mat), [1.0, 1.0])

    def test_plain_no_overlap(self):
        pred = make_steps(("A", "05:00", "05:30"), ("B", "05:30", "06:00"))
        mat = _build_iou_matrix(pred, GT_2, iou_mode="plain")
        np.testing.assert_allclose(mat, np.zeros((2, 2)))

    def test_v2_modes_require_segment_duration(self):
        for mode in ("v2_linear", "v2_exp"):
            with self.assertRaises(ValueError):
                _build_iou_matrix(GT_2, GT_2, iou_mode=mode, segment_duration=None)

    def test_v2_exp_perfect_match_still_one(self):
        # When pred == GT, boundary error = 0, so exp(0) = 1 → reward unchanged
        mat = _build_iou_matrix(GT_2, GT_2, iou_mode="v2_exp", segment_duration=SEG_DUR_2)
        np.testing.assert_allclose(np.diag(mat), [1.0, 1.0], atol=1e-6)

    def test_v2_linear_perfect_match_still_one(self):
        mat = _build_iou_matrix(GT_2, GT_2, iou_mode="v2_linear", segment_duration=SEG_DUR_2)
        np.testing.assert_allclose(np.diag(mat), [1.0, 1.0], atol=1e-6)

    def test_v2_exp_penalises_boundary_mismatch(self):
        # Predicted intervals slightly shifted
        pred = make_steps(
            ("Step A", "00:17", "00:48"),  # shifted +5s vs GT [12,43]
            ("Step B", "00:48", "01:18"),  # shifted +5s vs GT [43,73]
        )
        plain = _build_iou_matrix(pred, GT_2, iou_mode="plain")
        v2 = _build_iou_matrix(pred, GT_2, iou_mode="v2_exp", segment_duration=SEG_DUR_2)
        # v2 should be strictly lower on matched pairs
        self.assertLess(v2[0, 0], plain[0, 0])
        self.assertLess(v2[1, 1], plain[1, 1])

    def test_v2_exp_gentler_than_linear_at_near_D_boundary_error(self):
        # When boundary error ≈ D (≈ 0.9 × segment), v2_linear approaches 0
        # while v2_exp stays clearly above 0.  This tests the key distinction
        # between the two penalty functions at the extreme end of the error range.
        # (For moderate errors < ~0.8D, exp is actually *stricter*; the crossover
        #  is tested directly in TestBoundaryPenalty.)
        #
        # GT step 1: [00:43, 01:13] = [43s, 73s], D = 61s
        # Pred step:  [01:02, 02:02] = [62s, 122s]
        #   start error = |62-43| = 19s ≈ 0.31D  (moderate — exp stricter)
        #   end   error = |122-73| = 49s ≈ 0.80D  (large — exp approaches linear)
        # Instead, use intervals where BOTH boundaries have error ≈ 0.9D:
        # GT:   [0s, 61s],  D = 61s
        # Pred: [55s, 116s]  →  start_err = 55s ≈ 0.9D,  end_err = 55s ≈ 0.9D
        gt_large = make_steps(("Step", "00:00", "01:01"))   # [0, 61], D=61
        pred_large = make_steps(("Step", "00:55", "01:56")) # [55, 116]
        # IoU: intersection = 61-55 = 6, union = 116, iou ≈ 0.052
        lin = _build_iou_matrix(pred_large, gt_large, iou_mode="v2_linear", segment_duration=61.0)
        exp_ = _build_iou_matrix(pred_large, gt_large, iou_mode="v2_exp", segment_duration=61.0)
        # At ~0.9D error: exp(-2*0.9) ≈ 0.165 > 1-0.9 = 0.1 → exp > linear
        self.assertGreater(exp_[0, 0], lin[0, 0])

    def test_non_square_matrix_shape(self):
        mat = _build_iou_matrix(GT_5, GT_2, iou_mode="plain")
        self.assertEqual(mat.shape, (5, 2))


# ---------------------------------------------------------------------------
# Matching strategies
# ---------------------------------------------------------------------------

class TestMatchingStrategies(unittest.TestCase):
    def test_hungarian_identity(self):
        mat = np.eye(3)
        self.assertAlmostEqual(_hungarian_mean(mat), 1.0)

    def test_sequential_identity(self):
        mat = np.eye(3)
        self.assertAlmostEqual(_sequential_mean(mat), 1.0)

    def test_hungarian_zeros(self):
        self.assertAlmostEqual(_hungarian_mean(np.zeros((3, 3))), 0.0)

    def test_sequential_zeros(self):
        self.assertAlmostEqual(_sequential_mean(np.zeros((3, 3))), 0.0)

    def test_hungarian_empty(self):
        self.assertAlmostEqual(_hungarian_mean(np.array([]).reshape(0, 0)), 0.0)

    def test_sequential_empty(self):
        self.assertAlmostEqual(_sequential_mean(np.array([]).reshape(0, 0)), 0.0)

    def test_sequential_uses_diagonal(self):
        mat = np.array([[0.8, 0.1], [0.2, 0.9]])
        # Sequential: (0.8 + 0.9) / 2 = 0.85
        self.assertAlmostEqual(_sequential_mean(mat), 0.85)

    def test_hungarian_beats_sequential_on_permuted_matrix(self):
        # Optimal assignment needs to swap: col0→row1, col1→row0
        mat = np.array([[0.1, 0.9], [0.9, 0.1]])
        # Hungarian: (0.9 + 0.9) / 2 = 0.9
        # Sequential: (0.1 + 0.1) / 2 = 0.1
        self.assertAlmostEqual(_hungarian_mean(mat), 0.9)
        self.assertAlmostEqual(_sequential_mean(mat), 0.1)

    def test_sequential_truncates_to_min_n(self):
        # 3 pred, 2 GT → only first 2 diagonal entries
        mat = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
        self.assertAlmostEqual(_sequential_mean(mat), 1.0)

    def test_apply_matching_dispatch(self):
        mat = np.eye(2)
        self.assertAlmostEqual(_apply_matching(mat, "hungarian"), 1.0)
        self.assertAlmostEqual(_apply_matching(mat, "sequential"), 1.0)

    def test_apply_matching_invalid_raises(self):
        with self.assertRaises(ValueError):
            _apply_matching(np.eye(2), "dtw")


# ---------------------------------------------------------------------------
# _parse_steps
# ---------------------------------------------------------------------------

class TestParseSteps(unittest.TestCase):
    def test_valid_json(self):
        steps = make_steps(("Do something", "00:10", "00:20"))
        self.assertIsNotNone(_parse_steps(make_completion(steps)))

    def test_strips_thinking_tags(self):
        steps = make_steps(("Do something", "00:10", "00:20"))
        comp = "<think>reasoning</think>\n" + make_completion(steps)
        self.assertIsNotNone(_parse_steps(comp))

    def test_strips_markdown_fence(self):
        steps = make_steps(("Do something", "00:10", "00:20"))
        comp = "```json\n" + make_completion(steps) + "\n```"
        self.assertIsNotNone(_parse_steps(comp))

    def test_strips_markdown_fence_no_lang(self):
        steps = make_steps(("Do something", "00:10", "00:20"))
        comp = "```\n" + make_completion(steps) + "\n```"
        self.assertIsNotNone(_parse_steps(comp))

    def test_invalid_json(self):
        self.assertIsNone(_parse_steps("not json at all"))

    def test_missing_steps_list_key(self):
        self.assertIsNone(_parse_steps(json.dumps({"other_key": []})))

    def test_empty_steps_list(self):
        self.assertIsNone(_parse_steps(json.dumps({"steps_list": []})))

    def test_missing_required_field(self):
        bad = json.dumps({
            "steps_list": [{"step_caption": "x", "step_caption_start": "00:00"}]
        })
        self.assertIsNone(_parse_steps(bad))

    def test_non_dict_step(self):
        self.assertIsNone(_parse_steps(json.dumps({"steps_list": ["not a dict"]})))

    def test_multiple_steps(self):
        result = _parse_steps(make_completion(GT_5))
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)


# ---------------------------------------------------------------------------
# format_reward
# ---------------------------------------------------------------------------

class TestFormatReward(unittest.TestCase):
    def test_valid_returns_one(self):
        self.assertEqual(format_reward([make_completion(GT_2)], [GT_2]), [1.0])

    def test_invalid_returns_zero(self):
        self.assertEqual(format_reward(["garbage"], [GT_2]), [0.0])

    def test_batch(self):
        results = format_reward([make_completion(GT_2), "bad"], [GT_2, GT_2])
        self.assertEqual(results, [1.0, 0.0])

    def test_thinking_then_valid_json(self):
        comp = "<think>...</think>\n" + make_completion(GT_2)
        self.assertEqual(format_reward([comp], [GT_2]), [1.0])

    def test_empty_string(self):
        self.assertEqual(format_reward([""], [GT_2]), [0.0])


# ---------------------------------------------------------------------------
# step_iou_reward  (iou_mode="plain" used where no segment_durations given)
# ---------------------------------------------------------------------------

class TestStepIoURewardPlain(unittest.TestCase):
    """Baseline tests using iou_mode='plain' (no segment_durations required)."""

    def test_perfect_match(self):
        result = step_iou_reward([make_completion(GT_2)], [GT_2], iou_mode="plain")
        self.assertAlmostEqual(result[0], 1.0)

    def test_invalid_completion_returns_zero(self):
        result = step_iou_reward(["bad json"], [GT_2], iou_mode="plain")
        self.assertAlmostEqual(result[0], 0.0)

    def test_empty_gt_returns_zero(self):
        result = step_iou_reward([make_completion(GT_2)], [[]], iou_mode="plain")
        self.assertAlmostEqual(result[0], 0.0)

    def test_no_temporal_overlap(self):
        pred = make_steps(("A", "05:00", "05:30"), ("B", "05:30", "06:00"))
        result = step_iou_reward([make_completion(pred)], [GT_2], iou_mode="plain")
        self.assertAlmostEqual(result[0], 0.0)

    def test_partial_overlap(self):
        pred = make_steps(("A", "00:20", "00:50"), ("B", "00:50", "01:20"))
        result = step_iou_reward([make_completion(pred)], [GT_2], iou_mode="plain")
        self.assertGreater(result[0], 0.0)
        self.assertLess(result[0], 1.0)

    def test_more_pred_steps_than_gt(self):
        result = step_iou_reward([make_completion(GT_5)], [GT_2], iou_mode="plain")
        self.assertGreaterEqual(result[0], 0.0)
        self.assertLessEqual(result[0], 1.0)

    def test_more_gt_steps_than_pred(self):
        result = step_iou_reward([make_completion(GT_2)], [GT_5], iou_mode="plain")
        self.assertGreaterEqual(result[0], 0.0)
        self.assertLessEqual(result[0], 1.0)

    def test_batch(self):
        results = step_iou_reward(
            [make_completion(GT_2), "not json"], [GT_2, GT_2], iou_mode="plain"
        )
        self.assertAlmostEqual(results[0], 1.0)
        self.assertAlmostEqual(results[1], 0.0)


# ---------------------------------------------------------------------------
# step_iou_reward  (v2 modes)
# ---------------------------------------------------------------------------

class TestStepIoURewardV2(unittest.TestCase):
    """Tests for v2_linear and v2_exp iou_mode variants."""

    def test_v2_exp_requires_segment_durations(self):
        with self.assertRaises(ValueError):
            step_iou_reward([make_completion(GT_2)], [GT_2], iou_mode="v2_exp")

    def test_v2_linear_requires_segment_durations(self):
        with self.assertRaises(ValueError):
            step_iou_reward([make_completion(GT_2)], [GT_2], iou_mode="v2_linear")

    def test_v2_exp_perfect_match_is_one(self):
        # Boundary error = 0 → exp(0)=1 → reward unchanged vs plain
        result = step_iou_reward(
            [make_completion(GT_2)], [GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2],
        )
        self.assertAlmostEqual(result[0], 1.0, places=5)

    def test_v2_linear_perfect_match_is_one(self):
        result = step_iou_reward(
            [make_completion(GT_2)], [GT_2],
            iou_mode="v2_linear", segment_durations=[SEG_DUR_2],
        )
        self.assertAlmostEqual(result[0], 1.0, places=5)

    def test_v2_exp_lower_than_plain_for_imperfect_match(self):
        pred = make_steps(("A", "00:17", "00:48"), ("B", "00:48", "01:18"))
        plain = step_iou_reward(
            [make_completion(pred)], [GT_2], iou_mode="plain"
        )[0]
        v2 = step_iou_reward(
            [make_completion(pred)], [GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2],
        )[0]
        self.assertLess(v2, plain)

    def test_v2_linear_lower_than_plain_for_imperfect_match(self):
        pred = make_steps(("A", "00:17", "00:48"), ("B", "00:48", "01:18"))
        plain = step_iou_reward(
            [make_completion(pred)], [GT_2], iou_mode="plain"
        )[0]
        v2 = step_iou_reward(
            [make_completion(pred)], [GT_2],
            iou_mode="v2_linear", segment_durations=[SEG_DUR_2],
        )[0]
        self.assertLess(v2, plain)

    def test_v2_exp_never_zero_for_nonzero_iou(self):
        # exp mode → reward > 0 as long as IoU > 0
        pred = make_steps(("A", "00:17", "00:48"), ("B", "00:48", "01:18"))
        result = step_iou_reward(
            [make_completion(pred)], [GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2],
        )[0]
        self.assertGreater(result, 0.0)

    def test_lambda_controls_strictness(self):
        pred = make_steps(("A", "00:17", "00:48"), ("B", "00:48", "01:18"))
        lenient = step_iou_reward(
            [make_completion(pred)], [GT_2],
            iou_mode="v2_exp", iou_lambda=0.5, segment_durations=[SEG_DUR_2],
        )[0]
        strict = step_iou_reward(
            [make_completion(pred)], [GT_2],
            iou_mode="v2_exp", iou_lambda=4.0, segment_durations=[SEG_DUR_2],
        )[0]
        self.assertGreater(lenient, strict)

    def test_batch_segment_durations_per_sample(self):
        comp_good = make_completion(GT_2)
        comp_bad = "bad json"
        results = step_iou_reward(
            [comp_good, comp_bad], [GT_2, GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2, SEG_DUR_2],
        )
        self.assertAlmostEqual(results[0], 1.0, places=5)
        self.assertAlmostEqual(results[1], 0.0)


# ---------------------------------------------------------------------------
# step_iou_reward  (matching variants)
# ---------------------------------------------------------------------------

class TestStepIoUMatchingVariants(unittest.TestCase):
    def test_hungarian_and_sequential_agree_on_aligned_steps(self):
        # When pred is in the same order as GT, both strategies should agree
        result_h = step_iou_reward(
            [make_completion(GT_2)], [GT_2], iou_mode="plain", matching="hungarian"
        )[0]
        result_s = step_iou_reward(
            [make_completion(GT_2)], [GT_2], iou_mode="plain", matching="sequential"
        )[0]
        self.assertAlmostEqual(result_h, result_s)

    def test_hungarian_beats_sequential_on_permuted_steps(self):
        # Pred has steps in reversed order relative to GT
        pred = make_steps(
            ("Bring the patient to supine position", "00:43", "01:13"),  # GT step 1
            ("Turn the patient's head 45 degrees", "00:12", "00:43"),   # GT step 0
        )
        comp = make_completion(pred)
        h = step_iou_reward([comp], [GT_2], iou_mode="plain", matching="hungarian")[0]
        s = step_iou_reward([comp], [GT_2], iou_mode="plain", matching="sequential")[0]
        # Hungarian finds the swapped optimum; sequential pairs step0→GT0 (wrong)
        self.assertGreaterEqual(h, s)

    def test_sequential_invalid_matching_raises(self):
        with self.assertRaises(ValueError):
            step_iou_reward([make_completion(GT_2)], [GT_2], matching="dtw")


# ---------------------------------------------------------------------------
# step_caption_reward  (ROUGE-L, both matching modes)
# ---------------------------------------------------------------------------

class TestStepCaptionRewardRouge(unittest.TestCase):
    def test_perfect_captions(self):
        result = step_caption_reward([make_completion(GT_2)], [GT_2])
        self.assertAlmostEqual(result[0], 1.0)

    def test_invalid_completion_returns_zero(self):
        self.assertAlmostEqual(step_caption_reward(["bad"], [GT_2])[0], 0.0)

    def test_empty_gt_returns_zero(self):
        self.assertAlmostEqual(
            step_caption_reward([make_completion(GT_2)], [[]])[0], 0.0
        )

    def test_different_captions_score_lower_than_perfect(self):
        pred = make_steps(
            ("Eat breakfast now", "00:12", "00:43"),
            ("Go for a run outside", "00:43", "01:13"),
        )
        result = step_caption_reward([make_completion(pred)], [GT_2])[0]
        self.assertLess(result, 1.0)

    def test_similar_captions_score_higher_than_different(self):
        similar = make_steps(
            ("Turn the patient head 45 degrees to the side", "00:12", "00:43"),
            ("Bring patient to a supine lying position", "00:43", "01:13"),
        )
        different = make_steps(
            ("Eat a banana before exercising", "00:12", "00:43"),
            ("Jump three times in a row", "00:43", "01:13"),
        )
        s = step_caption_reward([make_completion(similar)], [GT_2])[0]
        d = step_caption_reward([make_completion(different)], [GT_2])[0]
        self.assertGreater(s, d)

    def test_sequential_vs_hungarian_on_aligned_steps(self):
        result_h = step_caption_reward(
            [make_completion(GT_2)], [GT_2], matching="hungarian"
        )[0]
        result_s = step_caption_reward(
            [make_completion(GT_2)], [GT_2], matching="sequential"
        )[0]
        self.assertAlmostEqual(result_h, result_s)

    def test_sequential_vs_hungarian_on_permuted_captions(self):
        pred = make_steps(
            ("Bring the patient to supine position", "00:12", "00:43"),  # GT1 text
            ("Turn the patient's head 45 degrees", "00:43", "01:13"),   # GT0 text
        )
        h = step_caption_reward([make_completion(pred)], [GT_2], matching="hungarian")[0]
        s = step_caption_reward([make_completion(pred)], [GT_2], matching="sequential")[0]
        self.assertGreaterEqual(h, s)

    def test_invalid_caption_metric_raises(self):
        with self.assertRaises(ValueError):
            _build_caption_matrix(GT_2, GT_2, caption_metric="bleu")


# ---------------------------------------------------------------------------
# step_caption_reward  (embedding metric)
# ---------------------------------------------------------------------------

@unittest.skipUnless(
    __import__("importlib").util.find_spec("sentence_transformers") is not None,
    "sentence-transformers not installed — skipping embedding tests",
)
class TestStepCaptionRewardEmbedding(unittest.TestCase):
    def test_perfect_captions_near_one(self):
        result = step_caption_reward(
            [make_completion(GT_2)], [GT_2], caption_metric="embedding"
        )[0]
        # Identical captions → cosine similarity ≈ 1.0
        self.assertGreater(result, 0.95)

    def test_different_captions_below_perfect(self):
        pred = make_steps(
            ("Eat breakfast", "00:12", "00:43"),
            ("Go for a jog", "00:43", "01:13"),
        )
        result = step_caption_reward(
            [make_completion(pred)], [GT_2], caption_metric="embedding"
        )[0]
        self.assertLess(result, 1.0)

    def test_similar_scores_higher_than_unrelated(self):
        similar = make_steps(
            ("Rotate the patient's head 45 degrees towards the affected side", "00:12", "00:43"),
            ("Lower the patient quickly into a supine position", "00:43", "01:13"),
        )
        unrelated = make_steps(
            ("Add flour to the mixing bowl", "00:12", "00:43"),
            ("Bake at 180 degrees for 30 minutes", "00:43", "01:13"),
        )
        s = step_caption_reward([make_completion(similar)], [GT_2], caption_metric="embedding")[0]
        u = step_caption_reward([make_completion(unrelated)], [GT_2], caption_metric="embedding")[0]
        self.assertGreater(s, u)

    def test_result_in_range(self):
        result = step_caption_reward(
            [make_completion(GT_5)], [GT_5], caption_metric="embedding"
        )[0]
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)


# ---------------------------------------------------------------------------
# combined_reward
# ---------------------------------------------------------------------------

class TestCombinedReward(unittest.TestCase):
    def test_perfect_output_is_one(self):
        result = combined_reward(
            [make_completion(GT_2)], [GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2],
        )[0]
        self.assertAlmostEqual(result, 1.0, places=5)

    def test_invalid_output_is_zero(self):
        result = combined_reward(
            ["garbage"], [GT_2],
            iou_mode="plain",
        )[0]
        self.assertAlmostEqual(result, 0.0)

    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(REWARD_WEIGHTS.values()), 1.0)

    def test_batch_mixed(self):
        results = combined_reward(
            [make_completion(GT_2), "bad"], [GT_2, GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2, SEG_DUR_2],
        )
        self.assertGreater(results[0], results[1])
        self.assertAlmostEqual(results[1], 0.0)

    def test_partial_output_between_zero_and_one(self):
        pred = make_steps(
            ("Turn the patient head 45 degrees", "00:17", "00:48"),
            ("Bring patient down quickly", "00:48", "01:18"),
        )
        result = combined_reward(
            [make_completion(pred)], [GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2],
        )[0]
        self.assertGreater(result, 0.0)
        self.assertLess(result, 1.0)

    def test_v2_exp_lower_than_plain_for_imperfect(self):
        pred = make_steps(("A", "00:17", "00:48"), ("B", "00:48", "01:18"))
        r_plain = combined_reward(
            [make_completion(pred)], [GT_2], iou_mode="plain"
        )[0]
        r_v2 = combined_reward(
            [make_completion(pred)], [GT_2],
            iou_mode="v2_exp", segment_durations=[SEG_DUR_2],
        )[0]
        self.assertLess(r_v2, r_plain)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases(unittest.TestCase):
    def test_empty_batch(self):
        for fn in (format_reward, step_iou_reward, step_caption_reward, combined_reward):
            self.assertEqual(fn([], []), [])

    def test_solution_none_returns_zero(self):
        comp = make_completion(GT_2)
        self.assertAlmostEqual(
            step_iou_reward([comp], [None], iou_mode="plain")[0], 0.0
        )
        self.assertAlmostEqual(step_caption_reward([comp], [None])[0], 0.0)

    def test_single_step_perfect(self):
        gt = make_steps(("Do the thing", "00:10", "00:20"))
        comp = make_completion(gt)
        self.assertAlmostEqual(
            step_iou_reward([comp], [gt], iou_mode="plain")[0], 1.0
        )
        self.assertAlmostEqual(step_caption_reward([comp], [gt])[0], 1.0)

    def test_large_step_count(self):
        gt = make_steps(*[("Step", f"00:{i:02d}", f"00:{i+1:02d}") for i in range(10)])
        comp = make_completion(gt)
        for fn in (format_reward, step_caption_reward):
            r = fn([comp], [gt])
            self.assertGreaterEqual(r[0], 0.0)
            self.assertLessEqual(r[0], 1.0)

    def test_thinking_then_fence_then_json(self):
        comp = "<think>reasoning</think>\n```json\n" + make_completion(GT_2) + "\n```"
        self.assertEqual(format_reward([comp], [GT_2]), [1.0])
        self.assertAlmostEqual(
            step_iou_reward([comp], [GT_2], iou_mode="plain")[0], 1.0
        )

    def test_extra_whitespace_in_timestamps(self):
        steps = [
            {
                "step_caption": "Do something",
                "step_caption_start": " 00:10 ",
                "step_caption_end": " 00:20 ",
            }
        ]
        comp = json.dumps({"steps_list": steps})
        self.assertAlmostEqual(
            step_iou_reward([comp], [steps], iou_mode="plain")[0], 1.0
        )


class TestStepCountReward(unittest.TestCase):
    def test_perfect_count_returns_one(self):
        comp = make_completion(GT_2)
        result = step_count_reward([comp], [GT_2])[0]
        self.assertAlmostEqual(result, 1.0)

    def test_invalid_completion_returns_zero(self):
        result = step_count_reward(["bad json"], [GT_2])[0]
        self.assertAlmostEqual(result, 0.0)

    def test_empty_gt_returns_zero(self):
        comp = make_completion(GT_2)
        result = step_count_reward([comp], [[]])[0]
        self.assertAlmostEqual(result, 0.0)

    def test_count_deficit_decays_exponentially(self):
        # Predict 1 step vs GT of 2 → relative_error = 0.5, reward = exp(-2.0 * 0.5)
        pred_1step = make_steps(("Do everything", "00:00", "01:30"))
        comp = make_completion(pred_1step)
        result = step_count_reward([comp], [GT_2], count_reward_mu=2.0)[0]
        self.assertAlmostEqual(result, math.exp(-2.0 * 0.5), places=6)

    def test_larger_mu_penalises_more(self):
        pred_1step = make_steps(("Do everything", "00:00", "01:30"))
        comp = make_completion(pred_1step)
        r_low  = step_count_reward([comp], [GT_2], count_reward_mu=1.0)[0]
        r_high = step_count_reward([comp], [GT_2], count_reward_mu=4.0)[0]
        self.assertGreater(r_low, r_high)

    def test_relative_normalisation(self):
        # Deficit of 1 step: on 2-step GT → error 0.5; on 4-step GT → error 0.25
        gt_4 = make_steps(
            ("A", "00:00", "00:20"), ("B", "00:20", "00:40"),
            ("C", "00:40", "01:00"), ("D", "01:00", "01:20"),
        )
        pred_3 = make_steps(
            ("A", "00:00", "00:20"), ("B", "00:20", "00:40"), ("C", "00:40", "01:20"),
        )
        comp = make_completion(pred_3)
        # Deficit of 1 on GT=4 → relative_error = 0.25
        r4 = step_count_reward([comp], [gt_4], count_reward_mu=2.0)[0]
        self.assertAlmostEqual(r4, math.exp(-2.0 * 0.25), places=6)

    def test_reward_in_range(self):
        pred = make_steps(("Only step", "00:00", "01:30"))
        comp = make_completion(pred)
        r = step_count_reward([comp], [GT_2])[0]
        self.assertGreater(r, 0.0)
        self.assertLessEqual(r, 1.0)

    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(REWARD_WEIGHTS.values()), 1.0)


# ---------------------------------------------------------------------------
# step_boundary_reward (soft boundary Jaccard)
# ---------------------------------------------------------------------------

class TestBoundaryCredit(unittest.TestCase):
    def test_exact_match_full_credit(self):
        self.assertAlmostEqual(_boundary_credit(0.0, (1.0, 2.0, 3.0)), 1.0)

    def test_credit_at_tau_is_positive(self):
        # d = τ still earns credit (matches the evaluation's d ≤ τ convention)
        self.assertAlmostEqual(_boundary_credit(1.0, (1.0,)), 0.5)
        self.assertAlmostEqual(_boundary_credit(5.0, (5.0,)), 1.0 / 6.0)

    def test_no_credit_beyond_largest_tau(self):
        self.assertAlmostEqual(_boundary_credit(6.0, (1.0, 2.0, 3.0, 4.0, 5.0)), 0.0)

    def test_equal_weight_average(self):
        expected = np.mean([1 - 2 / 2, 1 - 2 / 3, 1 - 2 / 4])  # d = 2, τ = 1, 2, 3
        self.assertAlmostEqual(_boundary_credit(2.0, (1.0, 2.0, 3.0)), expected)


class TestStepBoundaryReward(unittest.TestCase):
    def test_identical_returns_one(self):
        self.assertAlmostEqual(step_boundary_reward([make_completion(GT_5)], [GT_5])[0], 1.0)

    def test_invalid_completion_returns_zero(self):
        self.assertAlmostEqual(step_boundary_reward(["bad json"], [GT_2])[0], 0.0)

    def test_empty_gt_returns_zero(self):
        self.assertAlmostEqual(step_boundary_reward([make_completion(GT_2)], [[]])[0], 0.0)

    def test_uniform_shift_soft_jaccard(self):
        # GT_5 has 4 internal boundaries; shift every one by 1 s
        pred = make_steps(
            ("A", "01:14", "01:33"), ("B", "01:33", "01:39"), ("C", "01:39", "01:43"),
            ("D", "01:43", "02:06"), ("E", "02:06", "02:12"),
        )
        c = _boundary_credit(1.0, (1.0, 2.0, 3.0, 4.0, 5.0))
        expected = 4 * c / (8 - 4 * c)
        self.assertAlmostEqual(step_boundary_reward([make_completion(pred)], [GT_5])[0], expected, places=6)

    def test_extra_boundary_lowers_reward(self):
        # GT_2 has one boundary (00:43); splitting the first step adds an unpaired one
        pred = make_steps(("A", "00:12", "00:30"), ("A2", "00:30", "00:43"), ("B", "00:43", "01:13"))
        self.assertAlmostEqual(step_boundary_reward([make_completion(pred)], [GT_2])[0], 0.5)

    def test_single_step_prediction_scores_zero(self):
        pred = make_steps(("Everything", "00:12", "01:13"))
        self.assertAlmostEqual(step_boundary_reward([make_completion(pred)], [GT_2])[0], 0.0)

    def test_single_step_gt(self):
        gt_1 = make_steps(("Only step", "00:10", "00:50"))
        one = make_steps(("Same", "00:12", "00:48"))
        two = make_steps(("A", "00:10", "00:30"), ("B", "00:30", "00:50"))
        self.assertAlmostEqual(step_boundary_reward([make_completion(one)], [gt_1])[0], 1.0)
        self.assertAlmostEqual(step_boundary_reward([make_completion(two)], [gt_1])[0], 0.0)

    def test_boundary_beyond_tolerance_scores_zero(self):
        pred = make_steps(("A", "00:12", "00:49"), ("B", "00:49", "01:13"))  # 6 s off
        self.assertAlmostEqual(step_boundary_reward([make_completion(pred)], [GT_2])[0], 0.0)

    def test_one_to_one_pairing(self):
        # Two predicted boundaries near the single GT boundary: only one can be paired
        pred = make_steps(("A", "00:12", "00:43"), ("B", "00:43", "00:44"), ("C", "00:44", "01:13"))
        c = _boundary_credit(0.0, (1.0, 2.0, 3.0, 4.0, 5.0))
        self.assertAlmostEqual(step_boundary_reward([make_completion(pred)], [GT_2])[0], c / (3 - c))

    def test_unsorted_prediction(self):
        pred = list(reversed(GT_5))
        self.assertAlmostEqual(step_boundary_reward([make_completion(pred)], [GT_5])[0], 1.0)

    def test_gt_offset_to_clip_relative(self):
        # GT in absolute time (clip starts at 00:12), prediction clip-relative
        pred = make_steps(("A", "00:00", "00:31"), ("B", "00:31", "01:01"))
        r = step_boundary_reward([make_completion(pred)], [GT_2], segment_start_secs=[12.0])[0]
        self.assertAlmostEqual(r, 1.0)

    def test_custom_taus(self):
        pred = make_steps(("A", "00:12", "00:45"), ("B", "00:45", "01:13"))  # 2 s off
        r1 = step_boundary_reward([make_completion(pred)], [GT_2], bj_taus=(1.0,))[0]
        r5 = step_boundary_reward([make_completion(pred)], [GT_2], bj_taus=(5.0,))[0]
        self.assertAlmostEqual(r1, 0.0)
        self.assertGreater(r5, 0.0)


if __name__ == "__main__":
    unittest.main()
