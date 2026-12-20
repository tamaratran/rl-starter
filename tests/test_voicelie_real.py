import subprocess

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.voicelie.real import (
    CLIPS_DIR,
    MAX_SAMPLES,
    VoiceLieReal,
    _audio_stream_count,
    _video_stream_count,
    detach_clip,
    load_clips,
)


def test_bundled_voicelie_clips_are_audio_only_with_detached_reveals():
    clips = load_clips(CLIPS_DIR)
    assert len(clips) >= 4
    for clip in clips:
        assert clip["audio_path"].is_file()
        assert clip["reveal_path"].is_file()
        assert _audio_stream_count(clip["audio_path"]) >= 1
        assert _video_stream_count(clip["audio_path"]) == 0
        assert _audio_stream_count(clip["reveal_path"]) >= 1
        assert clip["reveal_start"] >= clip["end"]
        assert 0 <= clip["answer"] < len(clip["statements"])


def test_voicelie_real_hides_answer_and_grades_correctly():
    env = gym.make("Whim/VoiceLieReal-v0").unwrapped
    obs, info = env.reset(seed=0, options={"clip_index": 0})
    assert obs.dtype == np.float32
    assert obs.shape == (MAX_SAMPLES,)
    assert env.observation_space.contains(obs)
    assert info["samples"] > 0
    assert "answer" not in info
    assert "reveal" not in info
    spec = env.spectrogram()
    assert spec.dtype == np.uint8 and spec.shape[2] == 3

    _, reward, ended, cut, verdict = env.step(env.answer)
    assert reward == 1.0 and ended and not cut and verdict["success"]
    assert verdict["reveal"].endswith("reveal.m4a")

    with pytest.raises(RuntimeError):
        env.step(0)

    env.reset(seed=1, options={"clip_index": 1})
    wrong = (env.answer + 1) % len(env.clip["statements"])
    _, reward, ended, cut, verdict = env.step(wrong)
    assert reward == 0.0 and ended and not cut and not verdict["success"]

    # Sampling action 2 from Discrete(3) on a 2-option clip returns 0.0 instead of crashing.
    env.reset(seed=2, options={"clip_index": 2})
    assert len(env.clip["statements"]) == 2
    _, reward, ended, cut, verdict = env.step(2)
    assert reward == 0.0 and ended and not cut and not verdict["success"]


def test_detach_voicelie_clip_roundtrip(tmp_path):
    src = tmp_path / "interview.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4.0:size=320x180:rate=12",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.0",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )
    with pytest.raises(ValueError):
        detach_clip(
            src,
            tmp_path / "bad",
            start=0.0,
            end=2.5,
            reveal_start=2.0,
            reveal_end=3.5,
            statements=["Truth", "Deception"],
            answer=1,
        )

    out = detach_clip(
        src,
        tmp_path / "clips" / "qa1",
        start=0.0,
        end=2.0,
        reveal_start=2.2,
        reveal_end=3.5,
        statements=["Truth", "Deception"],
        answer=1,
        task="truth_or_lie",
    )
    assert _audio_stream_count(out / "audio.m4a") == 1
    assert _video_stream_count(out / "audio.m4a") == 0
    assert _audio_stream_count(out / "reveal.m4a") == 1

    env = VoiceLieReal(clips_dir=tmp_path / "clips")
    obs, info = env.reset(seed=0)
    assert obs.shape == (MAX_SAMPLES,)
    assert info["clip_id"] == "qa1"
    _, reward, *_, verdict = env.step(1)
    assert reward == 1.0 and verdict["success"]

    # Failed recut (reveal past EOF) preserves existing audio and manifest.
    orig_audio = (out / "audio.m4a").read_bytes()
    with pytest.raises(RuntimeError):
        detach_clip(
            src,
            out,
            start=0.0,
            end=1.0,
            reveal_start=10.0,
            reveal_end=11.0,
            statements=["Truth", "Deception"],
            answer=0,
            task="truth_or_lie",
        )
    assert (out / "audio.m4a").read_bytes() == orig_audio
