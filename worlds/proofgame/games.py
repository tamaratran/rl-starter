"""Compose proof games: positions that exactly one game of a given length reaches.

    uv run --frozen --all-extras python -m worlds.proofgame.games 10 600 1 >> worlds/proofgame/games.txt
    uv run --frozen --all-extras python -m worlds.proofgame.games 8 600 1 tempo >> worlds/proofgame/tempo.txt

The first plays random games of 10 single moves for 600 seconds (random seed 1) and
prints each one that `games` proves is the only game of its length ending on its
position. The second plays random games of 6 or 7 single moves and, for each position
one ends on, prints the game of 8 single moves that reaches it when there is exactly
one: the position can be reached sooner, so that game has to lose time on the way.
"""

import random
import sys
import time

import chess

BUDGET = 400_000  # positions searched before a candidate is given up on


def lack(board, target, color):
    """Fewest moves `color` still has to make: one for each target square not yet filled."""
    moves = 0
    for kind in chess.PIECE_TYPES:
        have = board.pieces_mask(kind, color)
        missing = target.pieces_mask(kind, color) & ~have
        if kind == chess.PAWN:
            for square in chess.scan_forward(missing):
                file, rank = chess.square_file(square), chess.square_rank(square)
                for pawn in chess.scan_forward(have):
                    ahead = rank - chess.square_rank(pawn)
                    ahead = ahead if color else -ahead
                    if ahead > 0 and abs(chess.square_file(pawn) - file) <= ahead:
                        break
                else:
                    return 99  # no pawn can still get there
        moves += chess.popcount(missing)
    return moves


def same(board, target):
    return all(
        board.pieces_mask(kind, color) == target.pieces_mask(kind, color)
        for kind in chess.PIECE_TYPES
        for color in chess.COLORS
    )


def games(target, plies, limit=2, budget=None):
    """The games of exactly `plies` single moves that end on `target`'s squares.

    Every legal game is tried, skipping only those that can no longer get there: too
    few moves left for the captures still owed, or for the squares still to fill
    (castling fills two at once). Stops at `limit` games; TimeoutError past `budget`.
    """
    whites = chess.popcount(target.occupied_co[True])
    blacks = chess.popcount(target.occupied_co[False])
    seen, searched = {}, 0

    def go(board, left):
        nonlocal searched
        searched += 1
        if budget and searched > budget:
            raise TimeoutError
        white_left = (left + board.turn) // 2
        black_left = left - white_left
        extra_white = chess.popcount(board.occupied_co[True]) - whites
        extra_black = chess.popcount(board.occupied_co[False]) - blacks
        if not 0 <= extra_white <= black_left or not 0 <= extra_black <= white_left:
            return []
        if left == 0:
            return [()] if same(board, target) else []
        for color, moves in ((True, white_left), (False, black_left)):
            owed = lack(board, target, color)
            if owed > moves + (owed >= 2 and board.has_castling_rights(color)):
                return []
        key = (board._transposition_key(), left)
        if key not in seen:
            found = []
            for move in list(board.legal_moves):
                board.push(move)
                found += [(move.uci(), *rest) for rest in go(board, left - 1)]
                board.pop()
                if len(found) >= limit:
                    break
            seen[key] = found[:limit]
        return seen[key]

    return [list(game) for game in go(chess.Board(), plies)]


def count(target, plies, limit=2, budget=None):
    return len(games(target, plies, limit, budget))


def quicker(target, plies, budget=None):
    """The length of the quickest game to the target, if it is under `plies`."""
    for shorter in range(1, plies):
        if games(target, shorter, 1, budget):
            return shorter
    return None


def swaps(moves):
    """Whether one side can play two of its moves in the other order (a cheap early no)."""
    for k in range(len(moves) - 2):
        other = moves[:k] + [moves[k + 2], moves[k + 1], moves[k]] + moves[k + 3 :]
        board = chess.Board()
        for move in other:
            if move not in board.legal_moves:
                break
            board.push(move)
        else:
            return True
    return False


def candidate(rng, plies):
    """A random game that leans towards captures, which pin a history down."""
    board = chess.Board()
    for _ in range(plies):
        moves = list(board.legal_moves)
        if not moves:
            return None
        weights = [5 if board.is_capture(move) else 1 for move in moves]
        board.push(rng.choices(moves, weights)[0])
    return board


def main(plies, seconds, seed, tempo=False):
    rng, start, seen = random.Random(seed), time.time(), set()
    while time.time() - start < seconds:
        board = candidate(rng, plies - rng.choice((1, 1, 2)) if tempo else plies)
        if board is None or board.board_fen() in seen:
            continue
        if not tempo and swaps(list(board.move_stack)):
            continue
        seen.add(board.board_fen())
        try:
            found = games(board, plies, budget=BUDGET)
        except TimeoutError:
            continue
        if len(found) == 1:
            print(" ".join(found[0]), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), "tempo" in sys.argv)
