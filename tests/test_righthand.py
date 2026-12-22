import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.righthand import ALLOWED, LIMIT, RightHand, banned
from worlds.righthand.tasks import TASKS


def play(task, program, seed=0):
    env = gym.make("Whim/RightHand-v0").unwrapped
    env.reset(seed=seed, options={"task": task})
    _, reward, done, _, verdict = env.step(program)
    assert done
    return reward, verdict


def test_the_allowed_keys_are_the_right_half_of_the_keyboard():
    assert set("yuiophjklnm67890()[]=:+-*/<>&|^_,.'\" \n") <= ALLOWED
    assert not set("qwertasdfgzxcvb12345!@#$%`~\t") & ALLOWED
    assert banned("y=n") == "" and banned("print(n) if 1 else 2") == "rtf1es2"


@pytest.mark.parametrize("task", TASKS)
def test_every_task_has_a_right_hand_program_that_wins(task):
    reference = TASKS[task].reference
    assert not banned(reference) and len(reference) <= LIMIT
    for seed in range(3):
        reward, verdict = play(task, reference, seed)
        assert reward == 1 and verdict["passed"] == verdict["tests"] >= 10


def test_a_left_hand_key_fails_without_running_the_program():
    reward, verdict = play("fibonacci", "y = 55 if n == 10 else 0")
    assert reward == 0 and verdict["stage"] == "keys"
    assert verdict["reason"] == "uses keys of the left hand: 5 f 1 e s"
    assert play("largest", "y\t=max(l)")[1]["stage"] == "keys"


def test_wrong_broken_and_slow_programs_lose():
    reward, verdict = play("fibonacci", "y=n")
    assert reward == 0 and verdict["reason"] == "wrong answers"
    assert 0 < verdict["passed"] < verdict["tests"]
    assert play("fibonacci", "y=(")[1]["stage"] == "syntax"
    assert play("fibonacci", "k=n")[1]["passed"] == 0  # y is never set
    assert play("fibonacci", "y=9**9**9**9")[0] == 0
    assert play("sort", "y=l")[0] == 0 and play("largest", "y=[min(l)]")[0] == 0


def test_inputs_are_seeded_and_the_statement_hides_them():
    env = RightHand()
    picture, info = env.reset(seed=3, options={"task": "gcd"})
    first = list(env.inputs)
    again, same = env.reset(seed=3, options={"task": "gcd"})
    assert env.inputs == first and info == same and (picture == again).all()
    env.reset(seed=4, options={"task": "gcd"})
    assert env.inputs != first and env.inputs[0] == {"n": 84, "m": 36}
    assert "n = 84, m = 36 gives y = 12" in info["statement"]
    assert list(info) == ["statement"] and env.observation_space.contains(picture)
    with pytest.raises(ValueError):
        env.reset(options={"task": "print"})
    with pytest.raises(RuntimeError):
        env.step("y=n")
        env.step("y=n")


def test_the_harness_asks_once_for_a_program_and_grades_it(monkeypatch, tmp_path):
    seen = []

    def ask(model, prompt, picture, schema, cache, **more):
        seen.append((prompt, schema["required"]))
        return {"proposal": {"program": TASKS["bits"].reference}, "seconds": 1.0}

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.righthand("m", tmp_path, "bits", 0)
    assert score == 1 and reason == "all hidden inputs correct"
    assert more["passed"] == more["tests"] and len(seen) == 1
    assert seen[0][1] == ["program"] and "y u i o p h j k l n m" in seen[0][0]
    jobs = [job for job in extra.jobs(None) if job[0] == "righthand"]
    assert [job[1] for job in jobs] == list(TASKS)
