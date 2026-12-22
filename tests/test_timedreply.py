import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.timedreply import TimedReply, grade


def test_the_clock_runs_from_reset_to_step():
    now = [100.0]
    env = TimedReply(clock=lambda: now[0])
    picture, info = env.reset(seed=0)
    assert env.observation_space.contains(picture)
    assert info["target"] == 25.0 and info["tolerance"] == 1.0 and not info["success"]
    now[0] += 25.4
    *_, reward, done, _, info = env.step("anything at all")
    assert reward == 1.0 and done and info["success"]
    assert info["reason"] == "on time: 25.40 s, 0.40 s off" and info["off"] == 0.4
    with pytest.raises(RuntimeError):
        env.step("again")
    env.reset(seed=0)  # a new episode starts a new clock
    now[0] += 3
    assert env.step("")[4]["reason"] == "too fast: 3.00 s, 22.00 s off"


def test_the_real_clock_times_a_reply_and_an_instant_one_loses():
    env = gym.make("Whim/TimedReply-v0").unwrapped
    env.reset(seed=0)
    *_, reward, _, _, info = env.step("hello")
    assert reward == 0.0 and info["seconds"] < 1 and "too fast" in info["reason"]


def test_only_a_time_within_the_tolerance_wins():
    wins = [grade(s)[0] for s in (23.99, 24.0, 25.0, 26.0, 26.01, 0.0, 600.0)]
    assert wins == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert grade(31.5)[1]["reason"] == "too slow: 31.50 s, 6.50 s off"
    assert grade(10.2, target=10, tolerance=0.25)[0] == 1.0
    with pytest.raises(ValueError, match="tolerance"):
        TimedReply(target=5, tolerance=5)


def test_a_model_is_graded_on_the_time_its_request_took(monkeypatch, tmp_path):
    replies = iter([("x" * 40, 25.31), ("", 24.0), ("long", 41.07), (None, 25.0)])
    seen = []

    def ask(model, prompt, image, schema, cache):
        seen.append((prompt, image.size, schema))
        said, seconds = next(replies)
        return {"proposal": {"reply": said}, "seconds": seconds}

    monkeypatch.setattr(extra, "ask", ask)
    results = [extra.timedreply("m", tmp_path, seed) for seed in range(4)]
    assert [(score, reason) for score, reason, *_ in results] == [
        (1.0, "on time: 25.31 s, 0.31 s off"),
        (1.0, "on time: 24.00 s, 1.00 s off"),
        (0.0, "too slow: 41.07 s, 16.07 s off"),
        (0.0, "sent no reply"),
    ]
    assert results[0][3] == {"seconds": 25.31, "off": 0.31, "letters": 40}
    prompt, size, schema = seen[0]
    assert size == (900, 420) and schema["required"] == ["reply"]
    assert "exactly 25 seconds" in prompt and "attempt 1 of 6" in prompt
    assert len({prompt for prompt, *_ in seen}) == 4  # each attempt is its own request
    kinds = [kind for name, kind, *_ in extra.jobs(None) if name == "timedreply"]
    assert kinds == ["25 seconds"] * 6
