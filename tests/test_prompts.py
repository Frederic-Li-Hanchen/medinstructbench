"""Unit tests of training/prompts.py.

Run with:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from prompts import MODALITIES, system_prompt, user_prompt  # noqa: E402

Q = "How to perform the Epley maneuver?"


@pytest.mark.parametrize("modality", ["av", "a", "v"])
def test_user_prompt_has_question_and_bounds(modality):
    text = user_prompt(Q, "00:00", "01:36", modality)
    assert text.count(f'"{Q}"') == 2
    assert "First step MUST start exactly at 00:00." in text
    assert "Last step MUST end exactly at 01:36." in text
    assert "{" not in text.split("**Definition")[0]  # every placeholder filled


def test_prompts_differ_by_modality():
    users = {m: user_prompt(Q, "00:00", "00:30", m) for m in ("av", "a", "v")}
    assert len(set(users.values())) == 3
    assert "BOTH visually AND acoustically" in users["av"]
    assert "Analyze the audio clip acoustically" in users["a"]
    assert "Analyze the video clip visually" in users["v"]
    assert len({system_prompt(m) for m in MODALITIES}) == 4


def test_system_prompt_asks_for_json_schema():
    for m in MODALITIES:
        s = system_prompt(m)
        assert '"steps_list"' in s and '"step_caption_start": "MM:SS"' in s


def test_transcript_variant():
    transcript = "[00:00 - 00:04] First, wash your hands."
    text = user_prompt(Q, "00:00", "00:30", "t", transcript=transcript)
    assert f"Transcript:\n{transcript}" in text
    assert text.index("Transcript:\n") < text.index("**Execution Workflow:**")
    assert "Read the entire transcript" in text and "audio clip" not in text
    with pytest.raises(ValueError):
        user_prompt(Q, "00:00", "00:30", "t")


def test_unknown_modality():
    with pytest.raises(ValueError):
        system_prompt("x")
    with pytest.raises(ValueError):
        user_prompt(Q, "00:00", "00:30", "x")
