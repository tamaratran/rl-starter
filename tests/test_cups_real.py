import subprocess

import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.cups.real import (
    CLIPS_DIR,
    MAX_FRAMES,
    _audio_stream_count,
    _video_stream_count,
    detach_clip,
    load_clips,
)


def test_bundled_clips_have_muted_video_and_detached_reveal():
    clips = load_clips(CLIPS_DIR)
    assert len(clips) == 6
    for clip in clips:
        assert clip["video_path"].is_file()
        assert clip["reveal_path"].is_file()
        assert _audio_stream_count(clip["video_path"]) == 0
        assert _video_stream_count(clip["video_path"]) >= 1
        assert _video_stream_count(clip["reveal_path"]) >= 1
        assert clip["reveal_start"] >= clip["end"]
        assert 0 <= clip["answer"] < clip["cups"]


def test_env_grades_actions_without_leaking_reveal():
    env = gym.make("Whim/CupsReal-v0")
    assert env.action_space.n == 5
    for idx, clip in enumerate(load_clips(CLIPS_DIR)):
        obs, info = env.reset(seed=idx, options={"clip_index": idx})
        assert obs.shape == env.observation_space.shape
        assert info["clip_id"] == clip["clip_id"]
        assert info["cups"] == clip["cups"]
        assert 0 < info["frames"] <= MAX_FRAMES
        assert "answer" not in info
        assert "reveal" not in info

        _, reward, terminated, truncated, verdict = env.step(clip["answer"])
        assert reward == 1.0
        assert terminated and not truncated
        assert verdict["success"] is True

        env.reset(seed=idx, options={"clip_index": idx})
        wrong = (clip["answer"] + 1) % clip["cups"]
        _, reward, terminated, truncated, verdict = env.step(wrong)
        assert reward == 0.0
        assert terminated and not truncated
        assert verdict["success"] is False

        if clip["cups"] < env.action_space.n:
            env.reset(seed=idx, options={"clip_index": idx})
            out_of_clip = clip["cups"]
            _, reward, terminated, truncated, verdict = env.step(out_of_clip)
            assert reward == 0.0
            assert terminated and not truncated
            assert verdict["success"] is False

    env.close()


def test_detach_validation_and_atomic_preservation(tmp_path):
    sample = load_clips(CLIPS_DIR)[0]["video_path"]
    out = tmp_path / "recut"
    detach_clip(
        sample,
        out,
        start=0.0,
        end=2.0,
        reveal_start=2.0,
        reveal_end=3.0,
        answer=1,
        cups=3,
        crop="iw:ih*0.8:0:0",
    )
    original_video = (out / "video.mp4").read_bytes()
    original_manifest = (out / "clip.json").read_text()

    with pytest.raises(ValueError, match="reveal_start must be >= end"):
        detach_clip(
            sample,
            out,
            start=0.0,
            end=2.0,
            reveal_start=1.5,
            reveal_end=3.0,
            answer=0,
            cups=3,
        )

    with pytest.raises(ValueError, match="exceeds MAX_FRAMES"):
        detach_clip(
            sample,
            out,
            start=0.0,
            end=31.0,
            reveal_start=31.0,
            reveal_end=32.0,
            answer=0,
            cups=3,
        )

    with pytest.raises(subprocess.CalledProcessError):
        detach_clip(
            tmp_path / "nonexistent.mp4",
            out,
            start=0.0,
            end=2.0,
            reveal_start=2.0,
            reveal_end=3.0,
            answer=0,
            cups=3,
        )

    assert (out / "video.mp4").read_bytes() == original_video
    assert (out / "clip.json").read_text() == original_manifest
