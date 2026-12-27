"""HotelRoom: pack your own things from four cluttered walls, graded by the simulator."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.hotelroom import LIMIT, MOVES, OWN, SPACE, HotelRoom, name, replay, solve
from worlds.hotelroom.film import film
from worlds.hotelroom.scene import (
    HEIGHT,
    KINDS,
    ROOM,
    SLOTS,
    VIEWS,
    WIDTH,
    bounds,
    cell,
    depth,
    seen,
)

LEFT, RIGHT, TAKE, OUT = (MOVES.index(m) for m in MOVES)


def centre(item):
    left, top, right, base = bounds(item)
    return round((left + right) / 2), round((top + base) / 2)


def face(env, item):
    while VIEWS[env.view] != item["view"]:
        env.step((RIGHT, 0, 0))


def take(env, item):
    face(env, item)
    return env.step((TAKE, *centre(item)))


def test_names_say_colour_and_stripes_only_where_they_show():
    towel = {"kind": "towel", "color": "red", "striped": True}
    assert name(towel) == "a striped red towel"
    assert name(towel | {"striped": False}) == "a plain red towel"
    assert (
        name({"kind": "book", "color": "orange", "striped": False}) == "an orange book"
    )
    assert (
        name({"kind": "shoes", "color": "blue", "striped": False})
        == "a pair of blue shoes"
    )


@pytest.mark.parametrize("seed", range(25))
def test_every_room_has_look_alikes_and_fits_the_picture(seed):
    env = HotelRoom()
    _, info = env.reset(seed=seed)
    own = [item for item in env.items if item["own"]]
    looks = [name(item) for item in env.items]
    assert len(own) == OWN and all(looks.count(name(item)) == 1 for item in own)
    assert all(name(item) in info["brief"] for item in own)
    twins = [
        i for i in env.items if not i["own"] and i["kind"] in {o["kind"] for o in own}
    ]
    assert len(twins) >= 6
    spots = [(item["view"], item["x"], item["y"]) for item in env.items]
    assert len(set(spots)) == len(spots)
    for item in env.items:
        left, top, right, base = bounds(item)
        assert 0 <= left and right <= WIDTH and 0 <= top and base <= ROOM
        assert (item["x"], item["y"], KINDS[item["kind"]][2]) in SLOTS[item["view"]]


@pytest.mark.parametrize("seed", range(10))
def test_reference_guest_wins_and_replays(seed):
    env = HotelRoom()
    env.reset(seed=seed)
    actions = solve(env)
    frame, info = replay(seed, actions)
    assert info["success"] and info["reason"] == "packed everything"
    again, same = replay(seed, [(MOVES[move], x, y) for move, x, y in actions])
    assert same == info and np.array_equal(frame, again)
    assert frame.shape == (HEIGHT, WIDTH, 3)


def test_wrong_bags_get_their_reason():
    env = HotelRoom()
    env.reset(seed=0)
    actions = solve(env)
    *_, info = replay(0, [a for a in actions if a[0] != TAKE][-1:])
    assert info["reason"] == "left something behind"
    first = next(k for k, a in enumerate(actions) if a[0] == TAKE)
    *_, info = replay(0, actions[:first] + actions[first + 1 :])
    assert info["reason"] == "left something behind"

    env.reset(seed=0)
    for move in actions[:-1]:
        env.step(move)
    take(env, next(item for item in env.items if not item["own"]))
    *_, reward, done, _, info = env.step((OUT, 0, 0))
    assert done and reward == 0 and info["reason"] == "took something that is not yours"


def test_taking_putting_back_and_clicks_on_nothing():
    env = HotelRoom()
    first, _ = env.reset(seed=3)
    item = next(i for i in env.items if i["view"] == VIEWS[env.view])
    empty, *_ = env.step((TAKE, 5, 5))
    assert np.array_equal(first, empty) and not any(i["packed"] for i in env.items)
    packed, *_ = take(env, item)
    assert item["packed"] == 1 and not np.array_equal(first, packed)
    env.step((TAKE, *centre(item)))  # the spot is empty now
    assert sum(bool(i["packed"]) for i in env.items) == 1
    back, *_ = env.step((TAKE, cell(1), ROOM + 60))
    assert item["packed"] == 0 and np.array_equal(first, back)
    rows, columns = np.nonzero(seen(env.state())[:ROOM] == env.items.index(item))
    edge = int(columns.argmax())
    env.step((TAKE, min(WIDTH - 1, int(columns[edge]) + 3), int(rows[edge])))
    assert item["packed"] == 1


def test_looking_round_goes_through_four_walls():
    env = HotelRoom()
    env.reset(seed=1)
    start, seen = env.view, []
    for _ in VIEWS:
        *_, info = env.step((RIGHT, 0, 0))
        seen.append(info["wall"])
    assert sorted(seen) == sorted(VIEWS) and env.view == start
    env.step((LEFT, 0, 0))
    assert env.view == (start - 1) % len(VIEWS)


def test_the_suitcase_fills_up():
    env = HotelRoom()
    env.reset(seed=2)
    for item in env.items[: SPACE + 2]:
        take(env, item)
    assert sum(bool(i["packed"]) for i in env.items) == SPACE


def test_the_stay_times_out_without_checking_out():
    env = HotelRoom()
    env.reset(seed=0)
    for _ in range(LIMIT - 1):
        *_, done, _, info = env.step((RIGHT, 0, 0))
        assert not done
    *_, reward, done, _, info = env.step((RIGHT, 0, 0))
    assert done and reward == 0 and info["reason"] == "never checked out"
    with pytest.raises(RuntimeError):
        env.step((RIGHT, 0, 0))


def test_gym_make_and_bad_action():
    env = gym.make("Whim/HotelRoom-v0")
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.unwrapped.step((len(MOVES), 0, 0))
    with pytest.raises(ValueError):
        env.unwrapped.step((TAKE, WIDTH, 0))


def test_model_sees_only_the_picture_and_what_it_brought(monkeypatch):
    env = HotelRoom()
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
    score, reason, _, more = extra.hotelroom("m", None, 1)
    assert (score, reason) == (1.0, "packed everything")
    assert more["actions"][-1][0] == "check out" and env.brief() in prompts[0]
    others = {name(i) for i in env.items if not i["own"]}
    assert not any(look in prompt for prompt in prompts for look in others)
    assert not any(wall in prompt for prompt in prompts for wall in VIEWS)

    script = iter([("take", 5000, -3), ("fly", 0, 0)])
    score, reason, _, more = extra.hotelroom("m", None, 1)
    assert (score, reason) == (0.0, "sent no move")
    assert more["actions"] == [["take", WIDTH - 1, 0]]


def test_film_refuses_a_score_that_does_not_replay(tmp_path):
    env = HotelRoom()
    env.reset(seed=0)
    actions = [[MOVES[move], x, y] for move, x, y in solve(env)]
    row = {
        "seed": 0,
        "actions": actions,
        "score": 0.0,
        "reason": "left something behind",
    }
    with pytest.raises(ValueError):
        film(row, "m", tmp_path / "a.mp4")
    assert not (tmp_path / "a.mp4").exists()
    won = row | {"score": 1.0, "reason": "packed everything"}
    assert film(won, "m", tmp_path / "a.mp4").stat().st_size > 1000
    none = {"seed": 0, "actions": [], "score": 0.0, "reason": "sent no move"}
    assert film(none, "m", tmp_path / "b.mp4").exists()


def test_a_click_on_a_thing_takes_it_not_the_clutter_beside_it():
    env = HotelRoom()
    env.reset(seed=1)
    laptop = next(i for i in env.items if i["kind"] == "laptop" and i["own"])
    env.view = VIEWS.index(laptop["view"])
    left, top, _, _ = bounds(laptop)
    env.step((TAKE, round(left + 30), round(top + 10)))
    assert [i for i in env.items if i["packed"]] == [laptop]


def test_empty_suitcase_space_puts_nothing_back():
    env = HotelRoom()
    env.reset(seed=0)
    for action in solve(env)[:-1]:
        env.step(action)
    packed = sum(bool(i["packed"]) for i in env.items)
    env.step((TAKE, 62, ROOM + 60))
    assert sum(bool(i["packed"]) for i in env.items) == packed - 1
    env.step((TAKE, 62, ROOM + 60))
    env.step((TAKE, 150, ROOM + 5))
    env.step((TAKE, WIDTH - 40, ROOM + 60))
    assert sum(bool(i["packed"]) for i in env.items) == packed - 1


def test_the_room_is_seen_in_depth():
    far = {"kind": "kettle", "view": "bathroom", "x": 640, "y": 186}
    near = {"kind": "kettle", "view": "bathroom", "x": 250, "y": 515}
    tall = [bounds(item)[3] - bounds(item)[1] for item in (far, near)]
    assert depth(near) < depth(far) and tall[1] > 1.2 * tall[0]
    env = HotelRoom()
    env.reset(seed=1)
    kettle = next(i for i in env.items if i["kind"] == "kettle")
    env.view = VIEWS.index(kettle["view"])
    lit = env.render()[round(bounds(kettle)[1]) : round(bounds(kettle)[3])]
    assert len(np.unique(lit.reshape(-1, 3), axis=0)) > 500  # shaded, not flat fills


def test_a_click_takes_the_thing_that_shows_at_that_pixel():
    for seed in (2, 4):
        env = HotelRoom()
        env.reset(seed=seed)
        shown = seen(env.state())[:ROOM]
        for index in np.unique(shown[shown >= 0]):
            rows, columns = np.nonzero(shown == index)
            for k in (0, len(rows) // 2, len(rows) - 1):
                assert env.under(int(columns[k]), int(rows[k])) is env.items[index]


def test_reference_guest_packs_things_whose_outlines_are_covered():
    env = HotelRoom()
    env.reset(seed=141)
    for action in solve(env):
        *_, info = env.step(action)
    assert info["success"]


@pytest.mark.parametrize("seed", range(2))
def test_the_suite_has_two_rooms_of_things_and_can_be_packed(seed):
    from worlds.hotelroom import LARGE

    env = HotelRoom(**LARGE)
    frame, info = env.reset(seed=seed)
    assert frame.shape == (640, 960, 3) and info["moves_left"] == 120
    assert len(env.views) == 8 and len(env.items) == 66
    own = [item for item in env.items if item["own"]]
    assert len(own) == 20 == len({name(item) for item in own})
    assert {item["view"] for item in env.items} == set(env.views)
    spots = [(item["view"], item["x"], item["y"]) for item in env.items]
    assert len(set(spots)) == len(spots)
    for _ in range(8):  # looking right goes round every wall of both rooms
        _, _, _, _, info = env.step((1, 0, 0))
    assert info["wall"] == env.views[env.view] and env.moves == 8
    env.reset(seed=seed)
    actions = solve(env)
    assert len(actions) <= 120
    _, done = replay(seed, actions, **LARGE)
    assert done["success"]
    # One thing short is a loss.
    takes = [k for k, a in enumerate(actions) if a[0] == 2]
    _, short = replay(seed, actions[: takes[-1]] + actions[takes[-1] + 1 :], **LARGE)
    assert not short["success"]


def test_a_full_suitcase_in_the_suite_still_gives_things_back():
    from worlds.hotelroom import LARGE
    from worlds.hotelroom.scene import ROOM, cell

    env = HotelRoom(**LARGE)
    env.reset(seed=0)
    for place, item in enumerate(env.items[:24], 1):
        item["packed"] = place
    last = env.items[23]
    env.click(round(cell(24, 24)), ROOM + 64)
    assert not last["packed"] and all(i["packed"] for i in env.items[:23])
    assert cell(24, 24) <= 900 and cell(14) == 840


def test_the_suite_benchmark_stay_saves_its_size(monkeypatch):
    from worlds.hotelroom import LARGE

    def ask(model, prompt, image, schema, cache):
        assert "eight walls in all" in prompt and "of at most 120" in prompt
        return {
            "proposal": {"move": "check out", "x": 0, "y": 0},
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "seconds": 0.0,
            "request_hash": "x",
        }

    monkeypatch.setattr(extra, "ask", ask)
    score, reason, _, saved = extra.hotelroom("m", None, 0, large=True)
    assert (score, reason) == (0.0, "left something behind")
    assert saved == {"actions": [["check out", 0, 0]], "size": LARGE}
