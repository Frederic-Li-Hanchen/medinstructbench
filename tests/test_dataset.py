"""
Unit tests of training/dataset.py: segment-end clamping, single-step filtering, frames lookup
and the conversations built for each modality.

Run with:  python -m pytest tests/ -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import dataset as D  # noqa: E402
from dataset import StepDataset, _clamp_segment_end, _find_frames_dir  # noqa: E402


def make_steps(*intervals: tuple[str, str]) -> list[dict]:
    return [{"step_caption": f"step {i}", "step_caption_start": s, "step_caption_end": e}
            for i, (s, e) in enumerate(intervals)]


class TestClampSegmentEnd(unittest.TestCase):
    def test_last_step_cut_at_track_end(self):
        steps = make_steps(("03:50", "04:00"), ("04:00", "04:09"))
        new_end, out = _clamp_segment_end(230.0, steps, track_dur=248.6)
        self.assertEqual(new_end, 248.0)  # rounded down to whole seconds
        self.assertEqual(out[-1]["step_caption_end"], "04:08")
        self.assertEqual(out[0]["step_caption_end"], "04:00")  # untouched

    def test_input_not_modified(self):
        steps = make_steps(("04:00", "04:09"))
        _clamp_segment_end(230.0, steps, track_dur=248.6)
        self.assertEqual(steps[0]["step_caption_end"], "04:09")

    def test_zero_length_step_dropped(self):
        steps = make_steps(("03:50", "04:08"), ("04:08", "04:10"))
        _, out = _clamp_segment_end(230.0, steps, track_dur=248.6)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["step_caption_end"], "04:08")

    def test_nothing_left_returns_none(self):
        steps = make_steps(("04:08", "04:10"))
        self.assertIsNone(_clamp_segment_end(230.0, steps, track_dur=248.6))

    def test_track_ends_before_segment_start_returns_none(self):
        steps = make_steps(("04:10", "04:20"))
        self.assertIsNone(_clamp_segment_end(250.0, steps, track_dur=248.6))


class TestFindFramesDir(unittest.TestCase):
    def test_exact_then_lookahead(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "vid" / "230_249").mkdir(parents=True)
            self.assertEqual(_find_frames_dir(base, "/x/vid.mp4", 230, 249).name, "230_249")
            # clamped end 248 (or down to 246) still finds the label's folder
            self.assertEqual(_find_frames_dir(base, "/x/vid.mp4", 230, 248).name, "230_249")
            self.assertEqual(_find_frames_dir(base, "/x/vid.mp4", 230, 246).name, "230_249")
            self.assertIsNone(_find_frames_dir(base, "/x/vid.mp4", 230, 245))

    def test_exact_match_preferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "vid" / "230_248").mkdir(parents=True)
            (base / "vid" / "230_249").mkdir(parents=True)
            self.assertEqual(_find_frames_dir(base, "/x/vid.mp4", 230, 248).name, "230_248")


class TestLoaderClamping(unittest.TestCase):
    """_load decisions with ffprobe mocked: track ends at 248.6 s."""

    def _load(self, segment_end: str, last_step_end: str, modal: str, max_overshoot: float):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        gt = {"sample_id": 1, "video_id": "vid", "question": "q", "segment_start": "03:50",
              "segment_end": segment_end, "video_length": 249,
              "steps_list": make_steps(("03:50", "04:00"), ("04:00", last_step_end))}
        Path(tmp.name, "sample_1.json").write_text(json.dumps(gt))
        with mock.patch.object(D, "_find_video", return_value="/x/vid.mp4"), \
             mock.patch.object(D, "_audio_track_duration", return_value=248.6), \
             mock.patch.object(D, "_has_audio_at_time", return_value=True):
            return StepDataset(gt_dir=tmp.name, modal_type=modal, max_end_overshoot=max_overshoot)._samples

    def test_small_overshoot_clamped(self):
        samples = self._load("04:10", "04:10", "a", 2.0)  # 1.4 s past the track end
        self.assertEqual(len(samples), 1)
        s = samples[0]
        self.assertEqual((s["segment_end"], s["segment_end_sec"]), ("04:08", 248.0))
        self.assertEqual(s["steps_list"][-1]["step_caption_end"], "04:08")
        self.assertEqual(s["segment_duration"], 248.0 - 230.0)

    def test_large_overshoot_skipped(self):
        self.assertEqual(self._load("04:15", "04:15", "a", 2.0), [])  # 6.4 s

    def test_clamping_disabled_skips(self):
        self.assertEqual(self._load("04:10", "04:10", "av", 0.0), [])

    def test_video_only_clamped_too(self):
        samples = self._load("04:10", "04:10", "v", 2.0)
        self.assertEqual(samples[0]["segment_end"], "04:08")

    def test_video_only_large_overshoot_kept_unchanged(self):
        samples = self._load("04:15", "04:15", "v", 2.0)  # no audio-based skipping in "v" mode
        self.assertEqual(samples[0]["segment_end"], "04:15")

    def test_within_tolerance_untouched(self):
        samples = self._load("04:08", "04:08", "a", 2.0)  # ends before the track
        self.assertEqual(samples[0]["segment_end"], "04:08")
        self.assertEqual(samples[0]["steps_list"][-1]["step_caption_end"], "04:08")


class TestMinGtSteps(unittest.TestCase):
    """min_gt_steps filter, ffprobe mocked: track ends at 248.6 s."""

    def _load(self, steps: list[dict], segment_end: str, min_gt_steps: int):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        gt = {"sample_id": 1, "video_id": "vid", "question": "q", "segment_start": "03:50",
              "segment_end": segment_end, "video_length": 249, "steps_list": steps}
        Path(tmp.name, "sample_1.json").write_text(json.dumps(gt))
        with mock.patch.object(D, "_find_video", return_value="/x/vid.mp4"), \
             mock.patch.object(D, "_audio_track_duration", return_value=248.6), \
             mock.patch.object(D, "_has_audio_at_time", return_value=True):
            return StepDataset(gt_dir=tmp.name, modal_type="a", min_gt_steps=min_gt_steps)._samples

    def test_single_step_dropped(self):
        self.assertEqual(self._load(make_steps(("03:50", "04:05")), "04:05", 2), [])

    def test_single_step_kept_by_default(self):
        self.assertEqual(len(self._load(make_steps(("03:50", "04:05")), "04:05", 1)), 1)

    def test_two_steps_kept(self):
        self.assertEqual(len(self._load(make_steps(("03:50", "04:00"), ("04:00", "04:05")), "04:05", 2)), 1)

    def test_single_step_after_clamping_dropped(self):
        # the last step (04:08–04:10) lies past the track end and is removed by clamping
        steps = make_steps(("03:50", "04:08"), ("04:08", "04:10"))
        self.assertEqual(self._load(steps, "04:10", 2), [])
        self.assertEqual(len(self._load(steps, "04:10", 1)), 1)


# Set QWEN25_OMNI_DIR to a Qwen2.5-Omni checkpoint folder to also test its chat template.
CHAT_TEMPLATE = Path(os.environ.get("QWEN25_OMNI_DIR", "/nonexistent")) / "chat_template.json"


class TestConversation(unittest.TestCase):
    """__getitem__ conversations: system message (the paper's prompt) then user message."""

    def _item(self, modal: str) -> dict:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        gt = {"sample_id": 1, "video_id": "vid", "question": "How to do it?", "segment_start": "01:00",
              "segment_end": "01:30", "video_length": 200,
              "steps_list": make_steps(("01:00", "01:10"), ("01:10", "01:30"))}
        Path(tmp.name, "sample_1.json").write_text(json.dumps(gt))
        with mock.patch.object(D, "_find_video", return_value="/x/vid.mp4"), \
             mock.patch.object(D, "_audio_track_duration", return_value=200.0), \
             mock.patch.object(D, "_has_audio_at_time", return_value=True):
            ds = StepDataset(gt_dir=tmp.name, modal_type=modal)
        return ds[0]

    def test_system_message_first(self):
        for modal in ("av", "a", "v"):
            with self.subTest(modal=modal):
                conv = self._item(modal)["conversation"]
                self.assertEqual([m["role"] for m in conv], ["system", "user"])
                self.assertEqual(conv[0]["content"],
                                 [{"type": "text", "text": D.system_prompt(modal)}])
                user_text = [c["text"] for c in conv[1]["content"] if c["type"] == "text"]
                self.assertEqual(len(user_text), 1)
                self.assertIn("runs from 00:00 to 00:30", user_text[0])  # clip-relative bounds

    @unittest.skipUnless(CHAT_TEMPLATE.exists(), "Qwen2.5-Omni chat template not available")
    def test_chat_template_replaces_default_system(self):
        import jinja2
        template = jinja2.Template(json.loads(CHAT_TEMPLATE.read_text())["chat_template"])
        text = template.render(messages=self._item("av")["conversation"], add_generation_prompt=True)
        self.assertTrue(text.startswith("<|im_start|>system\nYou are an expert Health & Medical Video Data Creator."))
        self.assertNotIn("You are a helpful assistant.", text)
        self.assertEqual(text.count("<|im_start|>system"), 1)


if __name__ == "__main__":
    unittest.main()
