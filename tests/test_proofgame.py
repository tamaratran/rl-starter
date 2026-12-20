import itertools

import chess
import gymnasium as gym
import pytest

import worlds  # noqa: F401
from worlds.bench import extra
from worlds.proofgame import VARIANTS, ProofGame, book, replay
from worlds.proofgame.film import pictures
from worlds.proofgame.games import count, lack, quicker, swaps


def brute(target, plies):
    """Every game of `plies` single moves to the target, with no pruning at all."""
    found = []

    def go(board):
        if len(board.move_stack) == plies:
            if board.board_fen() == target:
                found.append([move.uci() for move in board.move_stack])
            return
        for move in list(board.legal_moves):
            board.push(move)
            go(board)
            board.pop()

    go(chess.Board())
    return found


def reach(moves):
    board = chess.Board()
    for move in moves:
        board.push_uci(move)
    return board


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_composed_game_wins(variant):
    for seed in range(4):
        env = gym.make("Whim/ProofGame-v0", **VARIANTS[variant]).unwrapped
        _, info = env.reset(seed=seed)
        assert len(env.game) == info["plies"] == VARIANTS[variant]["plies"]
        assert f"exactly {info['plies']} single moves" in info["statement"]
        turn = "Black" if info["plies"] % 2 else "White"
        assert f"it is {turn}'s turn" in info["statement"]
        assert env.target not in info["statement"]
        *_, verdict = env.step(" ".join(env.game))
        assert verdict["success"] and verdict["reason"] == "reached the position"


def test_every_game_in_the_book_is_the_only_one_to_its_position():
    assert sorted(book()) == sorted(v["plies"] for v in VARIANTS.values())
    seen = set()
    for plies, games in book().items():
        assert len(games) >= 30
        for moves in games:
            board = reach(moves)  # raises on an illegal move
            assert board.board_fen() not in seen
            seen.add(board.board_fen())
        for moves in games[::12]:
            assert count(reach(moves), plies) == 1


def test_a_tempo_problem_has_one_game_though_a_quicker_one_gets_there():
    assert sorted(book(tempo=True)) == [8]
    games = book(tempo=True)[8]
    assert len(games) >= 12
    assert len({reach(moves).board_fen() for moves in games}) == len(games)
    for moves in games:
        assert quicker(reach(moves), 8) in (6, 7)  # the quickest game has time to spare
    for moves in games[::4]:
        assert count(reach(moves), 8) == 1
    for seed in range(6):  # the benchmark's six are six different problems
        env = ProofGame(**VARIANTS["4moves"])
        env.reset(seed=seed)
        assert env.game == games[seed]
    with pytest.raises(ValueError, match="single moves"):
        ProofGame(plies=9, tempo=True)


def test_the_counter_agrees_with_trying_every_game():
    # All 8,902 games of three single moves, sorted by where they end.
    ends = {}
    for game in brute_all(3):
        ends.setdefault(reach(game).board_fen(), []).append(game)
    for fen, games in itertools.islice(ends.items(), 0, None, 40):
        assert count(reach(games[0]), 3, limit=99) == len(games)
    # Four knight moves, against every one of the 197,281 games.
    four = "g1f3 g8f6 b1c3 b8c6"
    assert len(brute(reach(four.split()).board_fen(), 4)) == 4  # two orders each
    assert count(reach(four.split()), 4, limit=99) == 4
    assert count(reach(four.split()), 3) == 0
    assert count(chess.Board(), 4, limit=9) >= 9  # knights out and back
    assert count(reach(["e2e4"]), 1) == 1
    # Black's king and queen the other way round is a different position.
    swapped = ["e2e3", "e7e6", "f1b5", "f8b4", "b5d7", "d8d7", "b1c3", "e8d8"]
    assert count(reach(swapped), 8) == len(brute_to(swapped)) == 1


def brute_to(game):
    """Games as long as `game` to its position, trying everything after its first five."""
    target, found = reach(game).board_fen(), []
    for end in brute_all(len(game) - 5, game[:5]):
        found += [end] * (reach(end).board_fen() == target)
    return found


def brute_all(plies, start=()):
    games = [list(start)]
    for _ in range(plies):
        games = [
            [*game, move.uci()] for game in games for move in reach(game).legal_moves
        ]
    return games


def test_the_bounds_never_ask_for_more_moves_than_a_game_took():
    for moves in book()[10][:8]:
        target = reach(moves)
        for done in range(len(moves) + 1):
            board = reach(moves[:done])
            left = len(moves) - done
            white = (left + board.turn) // 2
            assert lack(board, target, True) <= white + 1
            assert lack(board, target, False) <= left - white + 1
    with pytest.raises(TimeoutError):
        count(reach(book()[10][0]), 10, budget=5)
    assert swaps([chess.Move.from_uci(m) for m in ["e2e4", "e7e5", "d2d4"]])
    assert not swaps([chess.Move.from_uci(m) for m in ["e2e4", "d7d5", "e4d5"]])


def test_another_order_of_the_same_moves_does_not_win():
    for seed in range(6):
        env = ProofGame(plies=8)
        env.reset(seed=seed)
        for a, b in itertools.combinations(range(8), 2):
            game = list(env.game)
            game[a], game[b] = game[b], game[a]
            assert not replay(seed, " ".join(game), plies=8)["success"]


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda g: g[:-1], "sent 7 moves, not 8"),
        (lambda g: ["e2e5", *g[1:]], "move 1 is illegal"),
        (lambda g: ["zz", *g[1:]], "'zz' is not a move"),
        (
            lambda g: ["g1f3", "g8f6", "f3g1", "f6g8"] * 2,
            "reached a different position",
        ),
    ],
)
def test_wrong_games_lose_for_the_stated_reason(change, reason):
    env = ProofGame()
    env.reset(seed=1)
    *_, verdict = env.step(" ".join(change(env.game)))
    assert not verdict["success"] and verdict["reason"] == reason


def test_one_submission_per_episode_and_replay_agrees():
    env = ProofGame()
    env.reset(seed=2)
    game = " ".join(env.game)
    env.step(game)
    with pytest.raises(RuntimeError):
        env.step(game)
    assert replay(2, game)["success"]
    with pytest.raises(ValueError):
        ProofGame(plies=7)


def test_bench_grades_the_reply_and_the_film_regrades_it(monkeypatch):
    env = ProofGame(**VARIANTS["5moves"])
    env.reset(seed=0)
    said = {"proposal": {"moves": " ".join(env.game).upper()}}
    monkeypatch.setattr(extra, "ask", lambda *a, **k: said)
    score, reason, _, saved = extra.proofgame("x:y", None, "5moves", 0)
    assert (score, reason) == (1.0, "reached the position")
    row = {"variant": "5moves", "seed": 0, "score": 1.0} | saved
    assert len(list(pictures(row, "Test"))) > 6
    with pytest.raises(ValueError):
        list(pictures(row | {"score": 0.0}, "Test"))
    said["proposal"] = {"moves": "1. e4 e5"}
    assert extra.proofgame("x:y", None, "5moves", 0)[:2] == (0.0, "sent no game")
