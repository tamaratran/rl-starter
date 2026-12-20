"""Tests for Whim/KeysoundReal-v0 real MacBook Pro WAV recordings."""

from __future__ import annotations

import json

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.keysound.listener import Listener
from worlds.keysound.real import CLIPS_DIR, KeysoundReal, build_clip, load_clips


def test_bundled_clips_have_disjoint_real_audio_and_calibration():
    clips = load_clips(CLIPS_DIR)
    assert len(clips) == 6
    devices = {clip["device"] for clip in clips}
    assert devices == {"mbp_iphone", "mbp_zoom"}
    for clip in clips:
        assert clip["audio"].is_file()
        assert clip["calibration_wav"].is_file()
        assert len(clip["answer"]) == 16
        assert all(ch in clip["alphabet"] for ch in clip["answer"])
        assert len(clip["calibration_presses_parsed"]) == len(clip["alphabet"]) * 6


def test_env_hides_answer_key_and_grades_submissions():
    env = gym.make("Whim/KeysoundReal-v0")
    try:
        obs, info = env.reset(seed=0, options={"clip_index": 0})
        assert obs.shape == env.observation_space.shape
        assert "answer" not in info
        assert "test_presses" not in info
        assert info["keys"] == 16
        assert len(info["calibration"]["presses"]) > 0
        assert info["samples"] > 0

        frame = env.render()
        assert frame.ndim == 3 and frame.shape[2] == 3

        truth = env.unwrapped.answer
        _, reward, terminated, truncated, res = env.step(truth)
        assert terminated and not truncated
        assert reward == pytest.approx(1.0)
        assert res["success"] is True

        # Wrong submission fails
        env.reset(seed=0, options={"clip_index": 0})
        _, reward, terminated, truncated, res = env.step("a" * len(truth))
        assert terminated and not truncated
        assert reward < 0.9
        assert res["success"] is False
    finally:
        env.close()


def test_acoustic_listener_recovers_real_keystroke_signal():
    env = KeysoundReal()
    accs = []
    for idx in range(len(env.clips)):
        audio, info = env.reset(seed=idx, options={"clip_index": idx})
        cal = info["calibration"]
        listener = Listener().fit(cal["audio"], info["sample_rate"], cal["presses"])
        guess = listener.hear(audio[: info["samples"]], info["sample_rate"])
        _, acc, _, _, _ = env.step(guess)
        accs.append(acc)
    # Random chance on 10 letters is ~0.10; real keystroke clicks are clearly decodable
    assert min(accs) >= 0.45
    assert float(np.mean(accs)) >= 0.55


def test_build_clip_validates_inputs(tmp_path):
    with pytest.raises(ValueError, match="alphabet"):
        build_clip(tmp_path, tmp_path / "out", text="abc", alphabet="123", device="test")
    with pytest.raises(ValueError, match="text"):
        build_clip(tmp_path, tmp_path / "out", text="xyz", alphabet="abc", device="test")
    with pytest.raises(ValueError, match="calibration_presses"):
        build_clip(
            tmp_path,
            tmp_path / "out",
            text="abc",
            alphabet="abc",
            device="test",
            calibration_presses=20,
        )


def test_clip_json_never_exposes_answer_via_reset():
    env = KeysoundReal()
    for idx in range(len(env.clips)):
        _, info = env.reset(seed=idx, options={"clip_index": idx})
        serialized = json.dumps(
            {k: v for k, v in info.items() if k != "calibration"}
        )
        assert env.answer not in serialized
