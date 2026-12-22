from itertools import pairwise

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.cottagebowl3d import LIMIT, MOVES, CottageBowl3D, replay, solve
from worlds.cottagebowl3d.scene import (
    HEIGHT,
    SPOTS,
    THINGS,
    VIEWS,
    WALL_OF,
    WIDTH,
    area,
    thumb,
)


def use(env, name, side=0):
    """Face the right wall and click the middle of a thing."""
    env.view = VIEWS.index(WALL_OF.get(name, "shelves"))
    x0, y0, x1, y1 = area(name, env.slots)
    return env.step((2, int((x0 + x1) / 2 + side * 12), int((y0 + y1) / 2)))


def test_registered_with_the_documented_spaces():
    env = gym.make("Whim/CottageBowl3D-v0").unwrapped
    picture, info = env.reset(seed=0)
    assert picture.shape == (HEIGHT, WIDTH, 3) and picture.dtype == np.uint8
    assert env.action_space.nvec.tolist() == [len(MOVES), WIDTH, HEIGHT]
    assert info["moves_left"] == LIMIT and "Bowl 1:" in info["brief"]
    assert env.reset(seed=0)[1]["brief"] == info["brief"]


@pytest.mark.parametrize("seed", range(8))
def test_the_reference_cook_wins_and_replays(seed):
    env = CottageBowl3D()
    env.reset(seed=seed)
    actions = solve(env)
    assert len(actions) <= LIMIT
    _, info = replay(seed, actions)
    assert info["success"] and info["reason"] == "both bowls right"
    named = [(MOVES[move], x, y) for move, x, y in actions]
    assert replay(seed, named)[1]["success"]


def test_every_thing_can_be_clicked_and_nothing_overlaps():
    env = CottageBowl3D()
    env.reset(seed=3)
    for name in [*SPOTS, *THINGS]:
        env.view = VIEWS.index(WALL_OF.get(name, "shelves"))
        x0, y0, x1, y1 = area(name, env.slots)
        assert env.under((x0 + x1) / 2, (y0 + y1) / 2) == name
    assert env.under(5, 5) is None or env.view == VIEWS.index("shelves")
    env.view = VIEWS.index("stove")
    assert env.under(10, 480) == "pan"  # the handle
    assert env.under(583, 305) == "sink"  # the top of the tap


def test_a_held_bowl_shows_every_layer():
    layer = {"done": 0, "chopped": True, "temp": 22}
    kinds = ("creamy cottage cheese", "egg", "avocado", "chili crisp")
    layers = [layer | {"kind": kind} for kind in kinds]
    full = thumb({"whey": False, "layers": layers})
    assert full.tobytes() != thumb({"whey": False, "layers": layers[:2]}).tobytes()


def test_the_pan_cooks_while_the_cook_does_something_else():
    env = CottageBowl3D()
    env.reset(seed=0)
    use(env, "bacon")
    use(env, "pan")
    for _ in range(3):
        use(env, "knob", 1)
    seen = []
    for _ in range(8):
        env.step((0, 0, 0))  # only looking round
        seen.append(env.pan["done"])
    assert all(b > a for a, b in pairwise(seen)) and seen[-1] >= 9
    assert env.pan_temp == 140


def test_wrong_bowls_lose_with_the_reason():
    env = CottageBowl3D()
    env.reset(seed=0)
    *_, info = use(env, "bell")
    assert not info["success"] and "wrong things" in info["reason"]

    env.reset(seed=0)
    base, cooked, _look, fresh, finish = env.recipes[0]
    use(env, base)
    use(env, "mat 1")
    assert env.mats[0]["whey"] == env.watery[base]
    use(env, cooked)  # raw, straight into the bowl
    use(env, "mat 1")
    use(env, fresh)
    use(env, "mat 1")  # never chopped
    use(env, finish)
    use(env, "mat 1")
    env.mats[0]["whey"] = False
    assert "raw" in env.fault(0)


def test_draining_and_the_bin():
    env = CottageBowl3D()
    env.reset(seed=0)
    base = next(kind for kind, wet in env.watery.items() if wet)
    use(env, base)
    use(env, "mat 2")
    assert env.mats[1]["whey"]
    use(env, "mat 2")
    assert env.mats[1] is None and "layers" in env.hand
    use(env, "sink")
    use(env, "mat 2")
    assert env.mats[1] == {"layers": env.mats[1]["layers"], "whey": False}
    use(env, "egg")
    use(env, "bin")
    assert env.hand is None


def test_the_shift_ends_at_the_limit():
    env = CottageBowl3D()
    env.reset(seed=1)
    for _ in range(LIMIT):
        _, reward, done, _, info = env.step((3, 0, 0))
    assert done and reward == 0 and info["reason"] == "never rang the bell"
    with pytest.raises(RuntimeError):
        env.step((3, 0, 0))


def test_the_bench_plays_one_move_per_call(monkeypatch):
    env = CottageBowl3D()
    env.reset(seed=1)
    script = iter([(MOVES[move], x, y) for move, x, y in solve(env)])
    prompts = []

    def ask(model, prompt, image, schema, cache, **_):
        prompts.append(prompt)
        assert image.size == (WIDTH, HEIGHT)
        assert schema["properties"]["move"]["enum"] == list(MOVES)
        move, x, y = next(script)
        return {
            "proposal": {"move": move, "x": x, "y": y},
            "request_hash": "h",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.cottagebowl3d("m", None, 1)
    assert (score, reason) == (1.0, "both bowls right")
    assert more["actions"][-1][0] == "use" and env.brief() in prompts[0]
    assert not any(
        str(env.watery) in prompt or "watery" in prompt for prompt in prompts
    )

    script = iter([("use", 5000, -3), ("fly", 0, 0)])
    score, reason, _, more = extra.cottagebowl3d("m", None, 1)
    assert (score, reason) == (0.0, "sent no move")
    assert more["actions"] == [["use", WIDTH - 1, 0]]
    assert sum(job[0] == "cottagebowl3d" for job in extra.jobs(None)) == 6
