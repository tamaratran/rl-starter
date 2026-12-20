import subprocess

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.shuffle.real import (
    CLIPS_DIR,
    HEIGHT,
    MAX_FRAMES,
    WIDTH,
    ShuffleReal,
    _audio_stream_count,
    _video_stream_count,
    detach_clip,
    load_clips,
)


def test_bundled_shuffle_clips_are_muted_and_have_detached_reveals():
    clips = load_clips(CLIPS_DIR)
    assert len(clips) >= 6
    for clip in clips:
        assert clip["video_path"].is_file()
        assert clip["reveal_path"].is_file()
        assert _audio_stream_count(clip["video_path"]) == 0
        assert _video_stream_count(clip["video_path"]) >= 1
        assert _video_stream_count(clip["reveal_path"]) >= 1
        assert clip["reveal_start"] >= clip["end"]
        assert 0 <= clip["answer"] < clip["cards"]


def test_shuffle_real_hides_answer_and_grades_correctly():
    env = gym.make("Whim/ShuffleReal-v0").unwrapped
    obs, info = env.reset(seed=0, options={"clip_index": 0})
    assert obs.dtype == np.uint8
    assert obs.shape == (MAX_FRAMES, HEIGHT, WIDTH, 3)
    assert env.observation_space.contains(obs)
    assert info["frames"] > 0
    assert info["cards"] == 3
    assert "answer" not in info
    assert "reveal" not in info

    _, reward, ended, cut, verdict = env.step(env.answer)
    assert reward == 1.0 and ended and not cut and verdict["success"]
    assert verdict["reveal"].endswith("reveal.mp4")

    with pytest.raises(RuntimeError):
        env.step(0)

    env.reset(seed=1, options={"clip_index": 1})
    wrong = (env.answer + 1) % int(env.clip["cards"])
    _, reward, ended, cut, verdict = env.step(wrong)
    assert reward == 0.0 and ended and not cut and not verdict["success"]


def test_detach_shuffle_clip_roundtrip(tmp_path):
    src = tmp_path / "monte.mp4"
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
            answer=1,
        )

    out = detach_clip(
        src,
        tmp_path / "clips" / "round1",
        start=0.0,
        end=2.0,
        reveal_start=2.2,
        reveal_end=3.5,
        answer=2,
    )
    assert _audio_stream_count(out / "video.mp4") == 0
    assert _video_stream_count(out / "reveal.mp4") == 1

    env = ShuffleReal(clips_dir=tmp_path / "clips")
    obs, info = env.reset(seed=0)
    assert obs.shape == (MAX_FRAMES, HEIGHT, WIDTH, 3)
    assert info["clip_id"] == "round1"
    _, reward, *_, verdict = env.step(2)
    assert reward == 1.0 and verdict["success"]
