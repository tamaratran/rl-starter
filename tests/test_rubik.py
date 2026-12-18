"""Rubik: full 3x3x3 and 4x4x4 cubes, graded by the simulator alone."""

import gymnasium as gym
import numpy as np
import pytest

from worlds.bench import extra
from worlds.rubik import LIMIT, Rubik, replay
from worlds.rubik.film import film
from worlds.rubik.geometry import FACES, home, moves, turns

FACE = {name: i for i, name in enumerate(FACES)}


def face(stickers, name, size=3):
    return stickers.reshape(6, size, size)[FACE[name]]


@pytest.mark.parametrize("size", [3, 4])
def test_every_turn_is_a_permutation_that_returns_after_four(size):
    for name, order in zip(moves(size), turns(size)):
        assert sorted(order) == list(range(6 * size * size))
        marks = np.arange(6 * size * size)
        for _ in range(4):
            marks = marks[order]
        assert np.array_equal(marks, np.arange(6 * size * size)), name


def test_turns_follow_standard_notation():
    names, table = moves(3), turns(3)
    after_u = home(3)[table[names.index("U")]]
    assert (
        face(after_u, "F")[0] == FACE["R"]
    ).all()  # the right face's top row comes to the front
    assert (face(after_u, "F")[1:] == FACE["F"]).all()
    after_r = home(3)[table[names.index("R")]]
    assert (
        face(after_r, "U")[:, 2] == FACE["F"]
    ).all()  # the front's right column goes up
    sexy = home(3)
    for _ in range(6):  # R U R' U' has order six
        for word in ("R", "U", "R'", "U'"):
            sexy = sexy[table[names.index(word)]]
    assert np.array_equal(sexy, home(3))
    half = home(3)[table[names.index("F")]][table[names.index("F")]]
    assert np.array_equal(half, home(3)[table[names.index("F2")]])


def test_wide_turn_moves_two_layers_and_the_plain_turn_one():
    names, table = moves(4), turns(4)
    assert len(names) == 36 and len(moves(3)) == 18
    plain = face(home(4)[table[names.index("U")]], "F", 4)
    wide = face(home(4)[table[names.index("Uw")]], "F", 4)
    assert (plain != FACE["F"]).any(axis=1).tolist() == [True, False, False, False]
    assert (wide != FACE["F"]).any(axis=1).tolist() == [True, True, False, False]


@pytest.mark.parametrize(("size", "depth"), [(3, 25), (4, 40)])
def test_scramble_is_deep_and_its_reverse_solves(size, depth):
    env = Rubik(size=size)
    first, info = env.reset(seed=5)
    assert len(env.scramble) == depth and not info["success"]
    wrong = sum((f != f[0, 0]).any() for f in env.stickers.reshape(6, size, size))
    assert wrong == 6  # no face is left whole
    for move in env.reference():
        frame, reward, done, late, info = env.step(move)
    assert (reward, done, late, info["reason"]) == (1.0, True, False, "solved")
    assert np.any(frame != first)
    assert replay(5, size, depth, env.reference())[1] == info


def test_both_pictures_change_and_together_show_all_six_faces():
    env = Rubik()
    env.reset(seed=1, options={"depth": 1})
    solved = np.asarray(
        Rubik().render.__func__(type("C", (), {"stickers": home(3), "size": 3}))
    )
    names = env.names
    for word, half in (("U", slice(0, 360)), ("D", slice(360, 720))):
        env.stickers = home(3)[env.table[names.index(word)]]
        assert np.any(env.render()[:, half] != solved[:, half]), word
    for word in ("L", "B"):  # only the turned-over picture shows these faces whole
        env.stickers = home(3)[env.table[names.index(word)]]
        assert np.any(env.render()[:, 360:] != solved[:, 360:]), word


def test_turn_limit_ends_an_unsolved_cube():
    env = Rubik()
    env.reset(seed=2)
    for count in range(LIMIT):
        *_, done, late, info = env.step(count % 2)  # U, U' forever
    assert late and not done and info["reason"] == "turn limit"
    with pytest.raises(RuntimeError):
        env.step(0)


def fake(replies):
    """Stand in for the model: hand back the listed plans in order and keep what was asked."""
    asked = []

    def ask(model, prompt, image, schema, cache, budget=16384):
        asked.append((prompt, image))
        plan = replies[min(len(asked), len(replies)) - 1]
        return {
            "request_hash": "h",
            "proposal": plan,
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    return ask, asked


def test_bench_sends_pictures_not_the_scramble_and_grades_by_the_cube(monkeypatch):
    env = Rubik()
    _, info = env.reset(seed=0, options={"depth": 8})
    answer = [info["moves"][m] for m in env.reference()]
    ask, asked = fake(
        [{"turns": " ".join(answer[:5])}, {"turns": " ".join(answer[5:] + ["U"])}]
    )
    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, row = extra.rubik("m", None, 3, 8, 0)
    assert (score, reason) == (1.0, "solved") and len(row["calls"]) == 2
    assert asked[0][1].size == (720, 400) and asked[0][1] != asked[1][1]
    scramble = " ".join(info["moves"][m] for m in env.scramble)
    assert scramble not in asked[0][0] and "stickers" not in asked[0][0]


@pytest.mark.parametrize(
    ("plan", "reason"),
    [
        ({"turns": "U X"}, "sent turns outside the rules"),
        ({}, "sent no turns"),
        ({"turns": "Uw"}, "sent turns outside the rules"),
    ],
)
def test_bench_refuses_turns_outside_the_rules(monkeypatch, plan, reason):
    monkeypatch.setattr(extra, "ask", fake([plan])[0])
    assert extra.rubik("m", None, 3, 8, 0)[:2] == (0.0, reason)


def test_bench_stops_at_the_call_limit(monkeypatch):
    ask, asked = fake([{"turns": "U U'"}])
    monkeypatch.setattr(extra, "ask", ask)
    score, reason, *_ = extra.rubik("m", None, 3, 25, 0)
    assert (score, reason, len(asked)) == (0.0, "call limit", extra.CUBE_CALLS)


def test_bench_stops_at_the_turn_limit(monkeypatch):
    ask, asked = fake([{"turns": " ".join(["U", "D"] * 30)}])
    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, row = extra.rubik("m", None, 3, 25, 0)
    assert (score, reason, len(asked)) == (0.0, "turn limit", 5)
    assert len(row["calls"]) == 5


def test_film_refuses_an_attempt_that_regrades_differently(tmp_path):
    row = {
        "seed": 0,
        "size": 3,
        "depth": 8,
        "calls": ["U R"],
        "score": 1.0,
        "reason": "solved",
    }
    with pytest.raises(ValueError, match="regraded"):
        film(row, "Test", tmp_path / "cube.mp4")
    assert not list(tmp_path.iterdir())
    assert (
        film(
            row | {"score": 0.0, "reason": "call limit"}, "Test", tmp_path / "cube.mp4"
        )
        .stat()
        .st_size
    )


def test_a_giant_cube_turns_one_numbered_layer_at_a_time():
    names, table = moves(21), turns(21)
    assert len(names) == 189 and "Rw" not in names and "11L" not in names
    for name in ("7R'", "11U", "10B2"):
        order = table[names.index(name)]
        assert sorted(order) == list(range(6 * 21 * 21))
        assert (order != np.arange(len(order))).sum() == 4 * 21, name  # one inner ring
    after = home(21)[table[names.index("3R")]]
    front = face(after, "F", 21)
    assert (
        front[:, 18] == FACE["D"]
    ).all()  # as R does: front takes the bottom's colour
    assert (np.delete(front, 18, axis=1) == FACE["F"]).all()
    assert (face(after, "R", 21) == FACE["R"]).all()


def test_a_giant_cube_is_seen_larger_and_its_scramble_reversed_solves():
    env = Rubik(size=21)
    frame, info = env.reset(seed=3, options={"depth": 6})
    assert frame.shape == (800, 1440, 3) == env.observation_space.shape
    assert not info["success"] and len(env.scramble) == 6
    assert replay(3, 21, 6, env.reference())[1]["success"]
    with pytest.raises(ValueError, match="3 to 33"):
        Rubik(size=34)


def test_bench_describes_giant_turns_instead_of_listing_them(monkeypatch):
    asked = []

    def ask(model, prompt, picture, schema, cache):
        asked.append(prompt)
        return {
            "proposal": {},
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    extra.rubik("m", None, 21, 2, 0)
    assert "3R' turns only the third layer" in asked[0] and "11U" in asked[0]
    assert "10B2" not in asked[0]


@pytest.mark.parametrize(
    ("play", "name"), [(extra.mirror, "Mirror cube"), (extra.megaminx, "Megaminx")]
)
def test_bench_plays_the_odd_puzzles_by_undoing_the_scramble(monkeypatch, play, name):
    env = gym.make(f"Whim/{name.split()[0]}-v0").unwrapped
    _, info = env.reset(seed=0, options={"depth": 2})
    answer = " ".join(info["moves"][m] for m in env.reference())
    asked = []

    def ask(model, prompt, picture, schema, cache):
        asked.append(prompt)
        return {
            "proposal": {"turns": answer},
            "input_tokens": 1,
            "output_tokens": 1,
            "cost": 0.0,
            "seconds": 0.0,
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, saved = play("m", None, 2, 0)
    assert (score, reason, saved) == (1.0, "solved", {"depth": 2, "calls": [answer]})
    assert name in asked[0] and answer not in asked[0]
