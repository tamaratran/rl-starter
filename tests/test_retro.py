import chess
import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.retro import VARIANTS, Retro, replay
from worlds.retro.film import pictures


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_game_it_was_made_from_wins_and_has_the_captures(variant):
    for seed in range(4):
        env = gym.make("Whim/Retro-v0", **VARIANTS[variant]).unwrapped
        _, info = env.reset(seed=seed)
        assert len(env.game) == info["plies"] == VARIANTS[variant]["plies"]
        pieces = sum(c.isalpha() for c in env.target)
        assert 32 - pieces >= VARIANTS[variant]["captures"]
        assert str(info["plies"] // 2) in info["statement"]
        assert env.target not in info["statement"]
        *_, verdict = env.step(" ".join(env.game))
        assert verdict["success"] and verdict["reason"] == "reached the position"


def test_any_other_legal_game_to_the_same_position_wins():
    env = Retro(plies=4, captures=0)
    env.reset(seed=0)
    board = chess.Board()
    for move in ("g1f3", "g8f6", "b1c3", "b8c6"):
        board.push_uci(move)
    env.target = board.board_fen()
    assert env.step("b1c3 b8c6 g1f3 g8f6")[4]["success"]


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda g: g[:-1], "sent 9 moves, not 10"),
        (lambda g: ["e2e5", *g[1:]], "move 1 is illegal"),
        (lambda g: ["zz", *g[1:]], "'zz' is not a move"),
        (
            lambda g: [
                "g1f3",
                "g8f6",
                "f3g1",
                "f6g8",
                "g1f3",
                "g8f6",
                "f3g1",
                "f6g8",
                "a2a3",
                "a7a6",
            ],
            "reached a different position",
        ),
    ],
)
def test_wrong_games_lose_for_the_stated_reason(change, reason):
    env = Retro(plies=10, captures=2)
    env.reset(seed=1)
    *_, verdict = env.step(" ".join(change(env.game)))
    assert not verdict["success"] and verdict["reason"] == reason


def test_one_submission_per_episode_and_replay_agrees():
    env = Retro()
    env.reset(seed=2)
    game = " ".join(env.game)
    env.step(game)
    with pytest.raises(RuntimeError):
        env.step(game)
    assert replay(2, game)["success"]
    with pytest.raises(ValueError):
        Retro(plies=7)
    with pytest.raises(ValueError):
        Retro(plies=2, captures=1)


def test_bench_grades_the_reply_and_the_film_regrades_it(monkeypatch):
    env = Retro(**VARIANTS["12moves"])
    env.reset(seed=0)
    said = {"proposal": {"moves": " ".join(env.game).upper()}}
    monkeypatch.setattr(extra, "ask", lambda *a, **k: said)
    score, reason, _, saved = extra.retro("x:y", None, "12moves", 0)
    assert (score, reason) == (1.0, "reached the position")
    row = {"variant": "12moves", "seed": 0, "score": 1.0} | saved
    assert len(list(pictures(row, "Test"))) > 6
    with pytest.raises(ValueError):
        list(pictures(row | {"score": 0.0}, "Test"))
    said["proposal"] = {"moves": "1. e4 e5"}
    assert extra.retro("x:y", None, "12moves", 0)[:2] == (0.0, "sent no game")
