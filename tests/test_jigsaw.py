import gymnasium as gym
import numpy as np
import pytest

import worlds  # noqa: F401
from worlds.jigsaw import DRAGS, HEIGHT, PICTURES, REACH, SIZES, WIDTH, Jigsaw, replay
from worlds.jigsaw.film import SIZE, film, pictures


def table(pieces=24, seed=1, **kwargs):
    env = gym.make("Whim/Jigsaw-v0", pieces=pieces, **kwargs).unwrapped
    return env, env.reset(seed=seed)


def grip(env, piece):
    """A point on the screen where a press picks up this piece, if any of it shows."""
    ys, xs = np.nonzero(env.sprites[piece][2])
    middle = len(ys) // 2
    for y, x in zip([ys[middle], *ys[::17]], [xs[middle], *xs[::17]]):
        at = env.spots[piece] - env.pad + (x, y)
        if (at >= 0).all() and (at < (WIDTH, HEIGHT)).all() and env.under(*at) == piece:
            return at
    return None


def solve(env):
    """Drags that finish the puzzle, found by reading where every piece lies."""
    corner = (np.array([WIDTH, HEIGHT]) - np.array([env.cols, env.rows]) * env.side) // 2
    drags, state = [], {"facts": env.verdict()}

    def drag(at, by):
        drags.append([int(v) for v in (*at, *np.clip(at + by, 0, (WIDTH - 1, HEIGHT - 1)))])
        *_, spent, state["facts"] = env.step(drags[-1])
        assert not spent

    while not state["facts"]["success"]:
        count = len(drags)
        for piece in range(env.pieces):
            want = corner + env.home(piece)
            at = grip(env, piece)
            if at is not None and (env.spots[piece] != want).any():
                drag(at, want - env.spots[piece])
                if state["facts"]["success"]:
                    break
        assert len(drags) > count  # a piece under others shows once they are moved
    return drags, state["facts"]["score"]


@pytest.mark.parametrize("pieces", sorted(SIZES))
def test_every_size_can_be_finished_inside_its_limit(pieces):
    env, (screen, info) = table(pieces)
    assert env.observation_space.contains(screen)
    assert str(pieces) in info["statement"] and info["score"] == 0.0
    drags, reward = solve(env)
    assert reward == 1.0 and len(drags) <= DRAGS * pieces
    assert replay(1, drags, pieces)["success"]


def test_a_piece_clicks_on_only_when_dropped_near_its_place():
    env, _ = table()
    at = grip(env, 1)
    place = env.spots[0] + (env.side, 0)  # piece 1 belongs to the right of piece 0
    off = int(REACH * env.side) + 6
    far = at + place - env.spots[1] + (off, 0)
    assert env.step([*at, *far])[4]["event"] == "moved"
    at = grip(env, 1)
    near = at + place - env.spots[1] + (5, -5)
    facts = env.step([*at, *near])[4]
    assert (facts["event"], facts["largest"], facts["parts"]) == ("joined", 2, 23)
    assert (env.spots[1] == place).all()


def test_joined_pieces_move_together_and_bare_table_is_a_miss():
    env, _ = table()
    at = grip(env, 1)
    env.step([*at, *(at + env.spots[0] + (env.side, 0) - env.spots[1])])
    before = env.spots[[0, 1]].copy()
    at = grip(env, 0)
    env.step([*at, *(at + (40, 25))])
    moved = env.spots[[0, 1]] - before
    assert (moved[0] == moved[1]).all() and moved[0].any()
    env.spots[:] = env.spots.clip(max=300)
    facts = env.step([1200, 700, 600, 400])[4]
    assert facts["event"] == "missed" and facts["drags"] == 3


def test_a_piece_that_clicks_on_at_the_edge_stays_on_the_table():
    env, _ = table()
    env.spots[1] = (env.pad + env.side - 20, 300)  # piece 0 belongs left of it, past the edge
    env.spots[0] = (600, 600)
    env.order = [i for i in env.order if i not in (0, 1)] + [1, 0]
    at = env.spots[0] + env.side // 2
    facts = env.step([*at, *(at + (env.pad, 300) - env.spots[0])])[4]
    assert facts["event"] == "joined"
    assert (env.spots[0] == (env.pad, 300)).all()
    assert (env.spots[1] == (env.pad + env.side, 300)).all()


def test_a_saved_run_with_no_drags_still_films():
    record = {"seed": 3, "pieces": 24, "picture": "market", "drags": [],
              "verdict": replay(3, [], picture="market")}  # fmt: skip
    assert "statement" not in record["verdict"]
    assert len(list(pictures(record, "Nobody"))) > 10


def test_a_loose_piece_shows_above_a_larger_joined_part():
    env, _ = table()
    at = grip(env, 1)
    env.step([*at, *(at + env.spots[0] + (env.side, 0) - env.spots[1])])
    at = grip(env, 0)
    env.step([*at, *(at + env.spots[7] - env.spots[0])])  # the pair dropped on piece 7
    middle = env.spots[7] + env.side // 2
    assert env.under(*middle) == 7 and env.order.index(7) > env.order.index(0)


def test_the_reward_is_the_share_of_joins_paid_when_drags_run_out():
    env, _ = table()
    at = grip(env, 1)
    _, reward, *_ = env.step([*at, *(at + env.spots[0] + (env.side, 0) - env.spots[1])])
    assert reward == 0.0
    for _ in range(env.limit - 2):
        assert env.step([0, 0, 1, 1])[1:4] == (0.0, False, False)
    _, reward, done, spent, facts = env.step([0, 0, 1, 1])
    assert (reward, done, spent) == (pytest.approx(1 / 23, abs=1e-4), False, True)
    assert not facts["success"]
    with pytest.raises(RuntimeError):
        env.step([0, 0, 1, 1])


def test_the_seed_sets_the_cut_and_the_scatter_and_pieces_stay_on_the_table():
    one, (a, _) = table(60, seed=4)
    two, (b, _) = table(60, seed=4)
    other, (c, _) = table(60, seed=5)
    assert (a == b).all() and (a != c).any()
    named, _ = table(60, seed=4, picture="harbor")
    assert (named.spots == one.spots).all()
    for _ in range(40):
        one.step(one.action_space.sample())
    assert (one.spots >= one.pad).all()
    assert (one.spots <= np.array([WIDTH, HEIGHT]) - one.pad - one.side).all()
    with pytest.raises(ValueError):
        gym.make("Whim/Jigsaw-v0", pieces=25)
    with pytest.raises(ValueError):
        one.step([0, 0, WIDTH, 0])


def test_a_saved_episode_films_and_a_changed_grade_is_refused(tmp_path):
    env, _ = table(picture="harbor")
    drags = solve(env)[0][:6]
    record = {"model": "test:solver", "seed": 1, "pieces": 24, "picture": "harbor",
              "verdict": replay(1, drags, picture="harbor"), "drags": drags}  # fmt: skip
    assert record["verdict"]["largest"] > 1
    frames = list(pictures(record, "Solver"))
    assert frames[0].size == SIZE and len(frames) > len(drags)
    assert film(record, "Solver", tmp_path / "jigsaw.mp4").stat().st_size > 10_000
    record["verdict"] = {**record["verdict"], "largest": 24}
    with pytest.raises(ValueError):
        list(pictures(record, "Solver"))


def test_a_hard_picture_is_only_played_when_asked_for():
    assert {Jigsaw(24).reset(seed=seed)[1]["picture"] for seed in range(30)} == set(PICTURES)
    assert Jigsaw(24, "sea").reset(seed=0)[1]["picture"] == "sea"
