import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.penread import CLIPS, FPS, HEIGHT, WIDTH, listed, replay


def test_every_clip_is_a_muted_film_of_one_word():
    clips = listed()
    assert len(clips) == 12
    assert len({each["word"] for each in clips}) == 12
    for each in clips:
        assert (CLIPS / f"{each['clip']}.mp4").exists()
        assert each["word"].isalpha() and each["word"].islower()
        assert each["word"] not in each["clip"]


def test_the_model_sees_frames_and_never_the_word():
    env = gym.make("Whim/PenRead-v0").unwrapped
    video, info = env.reset(seed=4)
    assert video.shape[1:] == (HEIGHT, WIDTH, 3)
    assert len(video) == info["frames"] > 2 * FPS
    assert listed()[4]["word"] not in str(info)


def test_only_the_exact_word_wins():
    assert replay(0, " Happy ")["success"]
    for other in ("hoppy", "happy2", "hap py", "happy."):
        assert not replay(0, other)["success"]
    env = gym.make("Whim/PenRead-v0").unwrapped
    env.reset(seed=0)
    env.step("happy")
    with pytest.raises(RuntimeError):
        env.step("happy")


def test_the_bench_plays_every_clip_once():
    jobs = [each for each in extra.jobs(None) if each[0] == "penread"]
    assert [each[2] for each in jobs] == list(range(12))
    assert {each[1] for each in jobs} == {"print", "cursive", "retrace"}
