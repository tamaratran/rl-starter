import subprocess
import sys

import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.onehand import ALLOWED, LIMIT, OneHand, banned
from worlds.onehand.tasks import LEFT_TASKS, TASKS, reference


def play(task, program, seed=0, hand="right"):
    env = gym.make("Whim/OneHand-v0").unwrapped
    env.reset(seed=seed, options={"task": task, "hand": hand})
    _, reward, done, _, verdict = env.step(program)
    assert done
    return reward, verdict


def test_the_allowed_keys_are_one_half_of_the_keyboard():
    right, left = ALLOWED["right"], ALLOWED["left"]
    assert set("yuiophjklnm67890()[]=:+-*/<>&|^_,.'\" \n") <= right
    assert not set("qwertasdfgzxcvb12345!@#$%`~\t") & right
    assert set("qwertasdfgzxcvbQB()[]=:+-*/%!\"' \n\t") <= left
    assert not set("yuiophjklnmYN67890") & left
    assert banned("y=n") == "" and banned("print(n) if 1 else 2") == "rtf1es2"
    assert banned("y=n", "left") == "yn" and banned("exec('')", "left") == ""


CASES = [(task, "right") for task in TASKS] + [(task, "left") for task in LEFT_TASKS]


@pytest.mark.parametrize(("task", "hand"), CASES)
def test_each_hand_has_a_program_it_can_type_that_wins(task, hand):
    program = reference(task, hand)
    assert not banned(program, hand) and len(program) <= LIMIT
    for seed in range(2):
        reward, verdict = play(task, program, seed, hand)
        assert reward == 1 and verdict["passed"] == verdict["tests"] >= 9


def test_the_left_hand_has_no_digits_and_cannot_run_code_from_a_string():
    from worlds.onehand import BUILTINS
    from worlds.onehand.judge import run

    assert banned("r=1", "left") == "1" and banned("r='5'", "left") == "5"
    assert play("sudoku", "r=1", hand="left")[1]["stage"] == "keys"
    names = BUILTINS["left"]
    for program in ("exec('r=1')", "r=eval('1')", "r=vars()", "r=getattr(x,'a')"):
        assert run(program, [{"x": 1}], "r", names)["answers"] == [
            {"error": "NameError"}
        ]
    assert run("r=x+x", [{"x": 1}, {"x": 2}], "r", names)["answers"] == [
        {"value": 2},
        {"value": 4},
    ]
    assert play("collatz", "exec('r=x')", hand="left")[0] == 0


def test_a_left_hand_key_fails_without_running_the_program():
    reward, verdict = play("fibonacci", "y = 55 if n == 10 else 0")
    assert reward == 0 and verdict["stage"] == "keys"
    assert verdict["reason"] == "uses keys it may not: 5 f 1 e s"
    assert play("largest", "y\t=max(l)")[1]["stage"] == "keys"
    assert play("sort", "y=max(l)", hand="left")[1]["reason"].endswith(": y m l")


def test_wrong_broken_and_slow_programs_lose():
    reward, verdict = play("fibonacci", "y=n")
    assert reward == 0 and verdict["reason"] == "wrong answers"
    assert 0 < verdict["passed"] < verdict["tests"]
    assert play("fibonacci", "y=(")[1]["stage"] == "syntax"
    assert play("fibonacci", "k=n")[1]["passed"] == 0  # y is never set
    assert play("fibonacci", "y=9**9**9**9")[0] == 0
    assert play("sort", "y=l")[0] == 0 and play("largest", "y=[min(l)]")[0] == 0


def test_inputs_are_seeded_and_the_statement_hides_them():
    env = OneHand()
    picture, info = env.reset(seed=3, options={"task": "gcd"})
    first = list(env.inputs)
    again, same = env.reset(seed=3, options={"task": "gcd"})
    assert env.inputs == first and info == same and (picture == again).all()
    env.reset(seed=4, options={"task": "gcd"})
    assert env.inputs != first and env.inputs[0] == {"n": 84, "m": 36}
    assert "n = 84, m = 36 gives y = 12" in info["statement"]
    assert list(info) == ["statement"] and env.observation_space.contains(picture)
    assert "q w e r t" in env.reset(options={"hand": "left"})[1]["statement"]
    with pytest.raises(ValueError):
        env.reset(options={"task": "print"})
    with pytest.raises(ValueError):
        env.reset(options={"hand": "both"})
    with pytest.raises(RuntimeError):
        env.step("y=n")
        env.step("y=n")


def test_the_harness_asks_once_for_a_program_and_grades_it(monkeypatch, tmp_path):
    seen = []

    def ask(model, prompt, picture, schema, cache, **more):
        seen.append((prompt, schema["required"]))
        return {"proposal": {"program": reference("sudoku", "left")}, "seconds": 1.0}

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.onehand("m", tmp_path, "left", "sudoku", 0)
    assert score == 1 and reason == "all hidden inputs correct"
    assert more["passed"] == more["tests"] and len(seen) == 1
    assert seen[0][1] == ["program"] and "q w e r t a s d f g" in seen[0][0]
    assert "attempt 1 of 6" in seen[0][0]
    jobs = [job[1:3] for job in extra.jobs(None) if job[0] == "onehand"]
    assert jobs == [
        (f"letters {task}", seed) for task in extra.ONEHAND_TASKS for seed in range(6)
    ]


def test_a_tuple_is_not_a_sorted_list():
    from worlds.onehand.judge import run

    assert run("y=tuple(sorted(l))", [{"l": [2, 1]}])["answers"] == [
        {"error": "TypeError"}
    ]
    assert run("y=sorted(l)", [{"l": [2, 1]}])["answers"] == [{"value": [1, 2]}]


def test_the_game_imports_without_the_unix_only_judge():
    code = "import sys; sys.modules['resource'] = None; import worlds.bench.extra"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
