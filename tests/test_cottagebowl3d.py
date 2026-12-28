import textwrap
from itertools import pairwise

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.cottagebowl3d import (
    LARGE,
    LIMIT,
    MOVES,
    CottageBowl3D,
    replay,
    scene,
    solve,
)
from worlds.cottagebowl3d.scene import (
    HEIGHT,
    PACE,
    SPOTS,
    THINGS,
    VIEWS,
    WALL_OF,
    WIDTH,
    area,
    at,
    thumb,
    turned,
)


def stand(env, wall):
    """Put the cook within reach of the middle of a wall, facing it."""
    env.view = VIEWS.index(wall)
    env.place = list(turned(0, 1, env.view))


def use(env, name, side=0):
    """Stand at the right wall and click the middle of a thing."""
    stand(env, WALL_OF.get(name, "shelves"))
    x0, y0, x1, y1 = area(name, env.slots)
    return env.step(
        (MOVES.index("use"), int((x0 + x1) / 2 + side * 12), int((y0 + y1) / 2))
    )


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
        stand(env, WALL_OF.get(name, "shelves"))
        x0, y0, x1, y1 = area(name, env.slots)
        assert env.under((x0 + x1) / 2, (y0 + y1) / 2) == name
        stand(env, "stove")
    x, y, deep = SPOTS["pan"]
    assert (
        env.under(*at((x - 120, y - 30, deep - 110), [0, 0, 0])[:2]) == "pan"
    )  # the handle's end
    x, y, deep = SPOTS["sink"]
    assert (
        env.under(*at((x, y - 80, deep + 90), [0, 0, 0])[:2]) == "sink"
    )  # the top of the tap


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
        _, reward, done, _, info = env.step((MOVES.index("wait"), 0, 0))
    assert done and reward == 0 and info["reason"] == "never rang the bell"
    with pytest.raises(RuntimeError):
        env.step((MOVES.index("wait"), 0, 0))


def test_the_bench_plays_one_move_per_call(monkeypatch):
    from worlds.cottagebowl3d import walk

    # Exercise the full shift without requiring a browser for the unit tests.
    monkeypatch.setattr(walk, "draw", scene.draw)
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
    assert (
        more["walkthrough"]
        and "cupboards, fridge, window and door are scenery" in prompts[0]
    )
    assert not any(
        str(env.watery) in prompt or "watery" in prompt for prompt in prompts
    )

    script = iter([("use", 5000, -3), ("fly", 0, 0)])
    score, reason, _, more = extra.cottagebowl3d("m", None, 1)
    assert (score, reason) == (0.0, "sent no move")
    assert more["actions"] == [["use", WIDTH - 1, 0]]
    assert more["replies"] == [
        {"move": "use", "x": 5000, "y": -3},
        {"move": "fly", "x": 0, "y": 0},
    ]
    assert sum(job[0] == "cottagebowl3d" for job in extra.jobs(None)) == 12


def test_walkthrough_camera_tracks_clicks_and_keeps_cooking(monkeypatch):
    import json
    from io import BytesIO

    from PIL import Image

    from worlds import walkthrough
    from worlds.cottagebowl3d import some

    frames = []
    buffer = BytesIO()
    Image.new("RGB", (WIDTH, scene.ROOM)).save(buffer, "PNG")

    def picture(request):
        frames.append(json.loads(request))
        return buffer.getvalue()

    monkeypatch.setattr(walkthrough.renderer, "picture", picture)
    env = CottageBowl3D(walkthrough=True)
    env.reset(seed=5)
    for facing, wall in enumerate(VIEWS):
        stand(env, wall)
        env.render()
        frame = frames[-1]
        assert frame["turns"] == facing
        x, z = turned(0, PACE, facing)
        assert frame["position"] == [x, 0, PACE - z]
        assert frame["middle"] == list(scene.MIDDLE) and frame["focal"] == scene.FOCAL
        assert any(shape.get("added") for shape in frame["room"]["solids"])
    stand(env, "stove")
    env.pan = some("bacon") | {"done": 7}
    env.pan_temp = 90
    env.hand = some("cucumber")
    hot = env.render()
    assert any(shape.get("seared") for shape in frames[-1]["room"]["solids"])
    assert hot[: scene.ROOM].any()  # steam over the pan
    env.hand = None
    assert not np.array_equal(hot[scene.ROOM :], env.render()[scene.ROOM :])


def test_the_cook_walks_the_floor_and_reaches_only_the_wall_stood_at():
    env = CottageBowl3D()
    env.reset(seed=0)
    stand(env, "stove")
    x0, y0, x1, y1 = area("bin", env.slots)
    spot = (MOVES.index("use"), int((x0 + x1) / 2), int((y0 + y1) / 2))
    near = env.render()
    *_, info = env.step((MOVES.index("step back"), 0, 0))
    assert not info["within_reach"] and not np.array_equal(near, env.render())
    assert env.under(*spot[1:]) is None  # too far to touch
    for _ in range(3):  # the far wall stops the cook
        env.step((MOVES.index("step back"), 0, 0))
    assert env.stood() == (0, -1)
    env.step((MOVES.index("turn right"), 0, 0))
    assert env.stood() == (1, 0) and env.info()["wall"] == "counter"
    env.step((MOVES.index("turn left"), 0, 0))
    for _ in range(2):
        env.step((MOVES.index("step forward"), 0, 0))
    env.step((MOVES.index("step right"), 0, 0))
    assert env.stood() == (1, 1)
    x0, y0, x1, y1 = area("bin", env.slots, right=PACE)  # seen from one step along
    assert env.under((x0 + x1) / 2, (y0 + y1) / 2) == "bin"
    wide = env.render()
    assert not np.array_equal(near, wide)


def test_walls_to_either_side_are_drawn(monkeypatch):
    env = CottageBowl3D()
    env.reset(seed=0)
    env.view = VIEWS.index(
        "pass"
    )  # from the far left corner, the shelves run along the left
    env.place = list(turned(-1, -1, env.view))
    whole = env.render()
    monkeypatch.setattr(scene, "EMPTY", {})
    monkeypatch.setitem(scene.ROOMS, "shelves", lambda c, z: None)
    assert not np.array_equal(whole, env.render())


def test_the_larger_kitchen_has_two_pans_and_four_bowls():
    from worlds.cottagebowl3d import LARGE

    env = CottageBowl3D(**LARGE)
    frame, info = env.reset(seed=0)
    assert frame.shape == (HEIGHT, WIDTH, 3) and info["moves_left"] == 400
    assert len(env.recipes) == 4 == len(env.mats) and len(set(env.recipes)) == 4
    assert {"pan 2", "knob 2", "mat 3", "mat 4"} <= set(env.spots)
    # Twenty-five places: four steps cross the floor, and a fifth is stopped by the wall.
    env.view, env.place = 0, [-2, -2]
    for _ in range(5):
        _, _, _, _, info = env.step((MOVES.index("step forward"), 0, 0))
    assert env.place == [-2, 2] and info["within_reach"]
    for _ in range(5):
        env.step((MOVES.index("step right"), 0, 0))
    assert env.place == [2, 2]
    # The second pan and knob, in view from the far end of the stove wall, work on their own.
    x0, y0, x1, y1 = area("knob 2", right=2 * PACE)
    env.step((MOVES.index("use"), int(x1 - 4), int((y0 + y1) / 2)))
    assert env.heats == [0, 1]
    for _ in range(3):
        env.step((MOVES.index("wait"), 0, 0))
    assert env.temps == [22, 70] and env.pan_temp == 22
    x0, y0, x1, y1 = area("pan 2", right=2 * PACE)
    env.hand = {"kind": "egg", "done": 0, "chopped": False, "temp": 22}
    env.step((MOVES.index("use"), int((x0 + x1) / 2), int((y0 + y1) / 2)))
    assert env.hand is None and env.foods[0] is None and env.foods[1]["done"] == 1
    assert env.state()["floor"] == 5 and len(env.state()["pans"]) == 2
    small = CottageBowl3D()
    small.reset(seed=0)
    assert "floor" not in small.state()


def test_the_reference_cook_serves_four_bowls_in_the_larger_kitchen():
    from worlds.cottagebowl3d import LARGE

    env = CottageBowl3D(**LARGE)
    env.reset(seed=0)
    actions = solve(env)
    assert len(actions) <= 400
    env.render = lambda: None
    for action in actions:
        _, score, done, _, info = env.step(action)
    assert done and score == 1.0 and info["reason"] == "all bowls right"


def test_the_larger_bench_shift_saves_its_size(monkeypatch):
    from worlds.cottagebowl3d import LARGE

    def ask(model, prompt, image, schema, cache, **_):
        assert "ticket of four" in prompt and "two pans" in prompt
        assert "of at most 400" in prompt and "Bowl 4:" in prompt
        return {
            "proposal": {"move": "dance", "x": 0, "y": 0},
            "request_hash": "h",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, more = extra.cottagebowl3d("m", None, 0, large=True)
    assert (score, reason) == (0.0, "sent no move")
    assert more["actions"] == [] and more["size"] == LARGE


def test_kitchens_of_both_sizes_draw_the_same_side_by_side():
    from concurrent.futures import ThreadPoolExecutor

    def first(size):
        env = CottageBowl3D(**size)
        frame, _ = env.reset(seed=0)
        env.under(480, 300)
        return frame

    alone = [first({}), first(LARGE)]
    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(first, [{}, LARGE] * 6))
    for k, frame in enumerate(together):
        assert np.array_equal(frame, alone[k % 2])


def test_film_shows_the_whole_four_bowl_ticket():
    from worlds.cottagebowl3d.film import pictures

    for seed in range(6):
        env = CottageBowl3D(**LARGE)
        _, info = env.reset(seed=seed)
        assert len(textwrap.wrap(info["brief"], 135)) <= 4
    small = pictures({"seed": 0, "actions": []}, "Reference")[0]
    large = pictures({"seed": 0, "actions": [], "size": LARGE}, "Reference")[0]
    strip = lambda shot: np.asarray(shot)[scene.HEIGHT + 4 : scene.HEIGHT + 64]
    assert (strip(large) > 150).sum() > 1.5 * (strip(small) > 150).sum()
