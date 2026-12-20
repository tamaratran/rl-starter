import subprocess

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.lipread.real import (
    CLIPS_DIR,
    HEIGHT,
    MAX_FRAMES,
    WIDTH,
    LipReadReal,
    _audio_stream_count,
    detach_clip,
    load_clips,
    word_accuracy,
)


def test_bundled_clips_have_detached_audio_and_muted_video():
    clips = load_clips(CLIPS_DIR)
    assert len(clips) >= 6
    for clip in clips:
        assert clip["video_path"].is_file()
        assert clip["audio_key_path"].is_file()
        assert _audio_stream_count(clip["video_path"]) == 0
        assert _audio_stream_count(clip["audio_key_path"]) >= 1
        assert clip["transcript"]
        assert len(clip["distractors"]) >= 7


def test_choice_mode_hides_answer_key_and_grades_correctly():
    env = gym.make("Whim/LipReadReal-v0", mode="choice").unwrapped
    obs, info = env.reset(seed=0, options={"clip_index": 0})
    assert obs.dtype == np.uint8
    assert obs.shape == (MAX_FRAMES, HEIGHT, WIDTH, 3)
    assert env.observation_space.contains(obs)
    assert info["frames"] > 0
    assert len(info["sentences"]) == 8
    assert "transcript" not in info
    assert "audio_key" not in info
    assert "said" not in info

    _, reward, ended, cut, verdict = env.step(env.said)
    assert reward == 1.0 and ended and not cut and verdict["success"]
    assert verdict["transcript"] == env.clip["transcript"]
    assert verdict["audio_key"].endswith("audio_key.m4a")

    with pytest.raises(RuntimeError):
        env.step(0)

    env.reset(seed=0, options={"clip_index": 0})
    wrong = (env.said + 1) % len(env.sentences)
    _, reward, ended, cut, verdict = env.step(wrong)
    assert reward == 0.0 and ended and not cut and not verdict["success"]


def test_transcribe_mode_and_word_accuracy():
    assert word_accuracy("I see some deception here.", "i see some deception here") == 1.0
    assert 0.5 < word_accuracy("I see deception here", "I see some deception here") < 1.0
    assert word_accuracy("completely different words", "I see some deception here") == 0.0

    env = LipReadReal(mode="transcribe")
    _, info = env.reset(seed=3, options={"clip_index": 3})
    assert "sentences" not in info
    assert "transcript" not in info
    _, reward, ended, cut, verdict = env.step(env.clip["transcript"])
    assert reward == 1.0 and ended and not cut and verdict["success"]


def test_detach_clip_roundtrip(tmp_path):
    src = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1.5:size=320x180:rate=12",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.5",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )
    assert _audio_stream_count(src) == 1

    out = detach_clip(
        src,
        tmp_path / "clips" / "demo",
        start=0.2,
        duration=1.0,
        transcript="hello world from real video",
        distractors=["hello world from fake video"],
    )
    assert _audio_stream_count(out / "video.mp4") == 0
    assert _audio_stream_count(out / "audio_key.m4a") == 1

    env = LipReadReal(clips_dir=tmp_path / "clips", choices=2, mode="choice")
    obs, info = env.reset(seed=0)
    assert obs.shape == (MAX_FRAMES, HEIGHT, WIDTH, 3)
    assert info["clip_id"] == "demo"
    assert len(info["sentences"]) == 2
