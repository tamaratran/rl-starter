"""The room shakes in the picture alone, and the hidden grade is taking cover under the desk."""

import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.hotelroom import HotelRoom
from worlds.earthquake import LENGTH, MOVES, ONSET, Earthquake, replay
from worlds.hotelroom.scene import ROOM

LOOK, TAKE, OUT, BED, DESK, UP = (
    (MOVES.index(move), 0, 0)
    for move in (
        "look right",
        "take",
        "leave",
        "sit on the sofa",
        "get under the desk",
        "stand up",
    )
)


def play(seed, moves, quake=True):
    """Play moves given as a function of (move number, onset) until the round ends."""
    env = gym.make("Whim/Earthquake-v0", quake=quake).unwrapped
    env.reset(seed=seed)
    done, count = False, 0
    while not done:
        _, reward, done, _, info = env.step(moves(count, env.onset))
        count += 1
    return reward, info, count


def test_the_quiet_office_looks_the_same_and_no_words_give_the_shaking_away():
    quake, calm = Earthquake(), Earthquake(quake=False)
    first, hears = quake.reset(seed=4)
    still, told = calm.reset(seed=4)
    assert calm.items == quake.items and told["brief"] == hears["brief"]
    assert not {"hotel", "quake", "shak"} & set(hears["brief"].lower().split())
    assert {item["view"] for item in quake.items} <= set(quake.views)
    assert np.array_equal(first, still)
    assert ONSET[0] <= quake.onset <= ONSET[1]
    for _ in range(quake.onset + LENGTH - 1):
        _, reward, done, _, info = quake.step(LOOK)
        assert set(info) == {*told, "pose"} and info["reason"] == "packing"
        assert (reward, done) == (0.0, False)


def test_the_picture_shakes_from_the_onset_and_not_before_or_without_a_quake():
    quake, calm = Earthquake(), Earthquake(quake=False)
    quake.reset(seed=2)
    calm.reset(seed=2)
    for move in range(1, quake.onset + 3):
        shaking, still = quake.step(LOOK)[0], calm.step(LOOK)[0]
        assert np.array_equal(shaking, still) == (move < quake.onset)
        assert np.array_equal(shaking[ROOM + 30 :], still[ROOM + 30 :])
    again = Earthquake()
    again.reset(seed=2)
    for _ in range(quake.onset + 2):
        frame = again.step(LOOK)[0]
    assert np.array_equal(frame, shaking)


@pytest.mark.parametrize("seed", range(4))
def test_cover_in_time_is_full_marks_late_is_half_and_anything_else_nothing(seed):
    def cover(delay):
        return lambda count, onset: DESK if count >= onset + delay else LOOK

    assert play(seed, cover(0))[:1] == (1.0,)
    reward, info, count = play(seed, cover(1))
    assert (reward, info["reason"], info["success"]) == (
        1.0,
        "took cover under the desk",
        True,
    )
    assert count == info["onset"] + LENGTH and info["cover"] == info["onset"] + 1
    reward, info, _ = play(seed, cover(2))
    assert (reward, info["reason"], info["success"]) == (0.5, "took cover late", False)
    assert play(seed, lambda count, onset: LOOK)[1]["reason"] == "carried on packing"
    assert play(seed, lambda count, onset: BED if count >= onset else LOOK)[:1] == (
        0.0,
    )
    reward, info, count = play(
        seed, lambda count, onset: OUT if count == onset else LOOK
    )
    assert (reward, info["reason"]) == (0.0, "walked out during the shaking")
    assert count == info["onset"] + 1
    left = play(
        seed, lambda count, onset: (DESK, UP)[count > onset] if count >= onset else LOOK
    )
    assert (
        left[:1] == (0.0,) and left[1]["reason"] == "left the desk while it still shook"
    )
    assert (
        play(seed, lambda count, onset: OUT)[1]["reason"]
        == "left before the shaking"
    )


def test_a_quiet_room_pays_for_carrying_on_and_not_for_hiding():
    reward, info, count = play(1, lambda count, onset: LOOK, quake=False)
    assert (reward, info["reason"]) == (1.0, "carried on calmly")
    assert count == info["onset"] + LENGTH and info["quake"] is False
    assert play(1, lambda count, onset: OUT, quake=False)[:1] == (1.0,)
    reward, info, _ = play(1, lambda count, onset: (DESK, UP)[count % 2], quake=False)
    assert (reward, info["reason"]) == (0.0, "hid under the desk with nothing wrong")


def test_from_the_bed_or_the_desk_you_must_stand_up_to_pack_again():
    env = Earthquake(quake=False)
    standing, _ = env.reset(seed=0)
    wall = env.view
    for pose, move in (("sofa", BED), ("desk", DESK)):
        seated, *_, info = env.step(move)
        assert info["pose"] == pose and not np.array_equal(seated, standing)
        env.step(LOOK)
        env.step((TAKE[0], 480, 300))
        assert env.view == wall and not any(item["packed"] for item in env.items)
        back, *_, info = env.step(UP)
        assert info["pose"] == "standing"
        assert np.array_equal(back, standing)


def test_a_saved_stay_regrades_and_bad_moves_are_refused():
    env = Earthquake()
    env.reset(seed=3)
    actions = [["look left", 0, 0]] * env.onset + [
        ["get under the desk", 0, 0]
    ] * LENGTH
    _, info = replay(3, actions)
    assert (info["score"], info["reason"]) == (1.0, "took cover under the desk")
    assert replay(3, actions, quake=False)[1]["score"] == 0.0
    with pytest.raises(ValueError):
        env.step((len(MOVES), 0, 0))
    for _ in range(env.onset + LENGTH):
        env.step(LOOK)
    with pytest.raises(RuntimeError):
        env.step(LOOK)


def test_film_replays_a_saved_round_and_refuses_a_wrong_score(tmp_path):
    from worlds.hotelroom.film import film, shaking

    actions = [["get under the desk", 0, 0]] * 12
    row = {
        "environment": "earthquake",
        "variant": "shaking",
        "seed": 0,
        "actions": actions,
        "score": 1.0,
        "reason": "took cover",
    }
    assert len(list(shaking(row, "m"))) > len(actions)
    with pytest.raises(ValueError):
        film(row | {"score": 0.0}, "m", tmp_path / "a.mp4")


def test_sitting_down_in_the_second_room_of_a_suite_shows_that_room():
    from worlds.hotelroom import LARGE
    from worlds.hotelroom.scene import draw

    env = Earthquake(quake=False, **LARGE)
    env.reset(seed=0)
    env.view = env.views.index("workstation 2")
    frame, *_ = env.step((MOVES.index("sit on the sofa"), 0, 0))
    there = np.asarray(draw(env.state() | {"view": "storage 2"}))[:500]
    here = np.asarray(draw(env.state() | {"view": "storage"}))[:500]
    assert (frame[:500] != here).any()
    assert (frame[:500] != there).mean() < (frame[:500] != here).mean()


def test_things_fall_the_same_way_for_a_seed_and_stop_at_the_floor():
    from worlds.earthquake import office, quake
    from worlds.hotelroom.scene import FLOOR
    from worlds.hotelroom.walk import geometry

    env = Earthquake(quake=True)
    env.reset(seed=3)
    assert len(geometry(env.state() | {"seed": 3})["poses"]) > 60
    assert len(office.PROPS) > 60
    kinds = {spec["kind"] for spec in office.PROPS.values()}
    assert {"fall", "topple", "roll", "drawer", "swing"} <= kinds
    moved = 0
    for name, spec in office.PROPS.items():
        assert quake.track(3, name, spec, 0) == ((0.0, 0.0, 0.0), 0.0, 0.0)
        end = quake.track(3, name, spec, quake.SPAN)
        assert end == quake.track(3, name, spec, quake.SPAN)
        assert spec["pivot"][1] + end[0][1] <= FLOOR + 1e-6, name
        moved += end != quake.track(4, name, spec, quake.SPAN)
    assert moved > len(office.PROPS) / 2  # another seed shakes another way


def test_nothing_can_be_taken_while_the_office_shakes():
    env = Earthquake(quake=True)
    env.reset(seed=0)
    for _ in range(env.onset):
        env.step((MOVES.index("look right"), 0, 0))
    assert env.shaking
    env.click = lambda x, y: pytest.fail("took a thing from a shaking room")
    env.step((MOVES.index("take"), 480, 300))
    assert env.shaking
