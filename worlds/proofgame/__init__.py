"""Work out the game that led to a chess position, from a picture of the board."""

import functools
from pathlib import Path
from typing import ClassVar

import chess
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from ..fonts import sans, serif

SQUARE, EDGE, HEAD = 72, 34, 56
WIDTH, HEIGHT = 8 * SQUARE + 2 * EDGE, 8 * SQUARE + 2 * EDGE + HEAD + 56
PAPER, INK, HATCH = (247, 243, 232), (26, 24, 22), (96, 92, 86)
GLYPHS = dict(zip("kqrbnp", "♚♛♜♝♞♟"))
HOLLOW = dict(zip("kqrbnp", "♔♕♖♗♘♙"))
VARIANTS = {
    "4moves": {"plies": 8, "tempo": True},
    "4.5moves": {"plies": 9},
    "5moves": {"plies": 10},
}
LONGEST = 10
RULES = (
    "The picture is a diagram from a chess problem book, seen from White's side: files a "
    "to h run left to right and rank 1 is at the bottom. White's men are drawn in outline, "
    "Black's in solid ink, and the dark squares are hatched. It is a proof game problem. This position was reached "
    "from the normal starting position in exactly {plies} single moves, {white} by White "
    "and {black} by Black, so it is {turn}'s turn, and only one game does that: find it. "
    "Submit all {plies} moves in order, White's first, separated by spaces, each as the "
    "square it leaves and the square it reaches, like e2e4, with the new piece's letter "
    "after a promotion, like a7a8q; a castling move is the king's move, like e1g1. Every "
    "move must be legal, and after the last one every square must hold exactly what the "
    "picture shows."
)


@functools.cache
def book(tempo=False):
    """Composed games by length, each the only game of its length to its position.

    The tempo ones reach a position that a shorter game also reaches, so the one
    game of the stated length has to lose a move on the way.
    """
    games = {}
    name = "tempo.txt" if tempo else "games.txt"
    for line in Path(__file__).with_name(name).read_text().splitlines():
        games.setdefault(len(line.split()), []).append(line.split())
    return games


def draw(board, caption, title=None, moves=()):
    """A page of a chess problem book: a printed diagram, its stipulation above and the
    side to move and the count of White and Black men below. `moves` are written under it."""
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    d = ImageDraw.Draw(image)
    left, top = EDGE, HEAD + EDGE
    d.text((WIDTH // 2, 34), title or caption, font=serif(27), anchor="mm", fill=INK)
    d.line((left, 60, WIDTH - EDGE, 60), fill=INK, width=1)
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        x, y = left + file * SQUARE, top + (7 - rank) * SQUARE
        if (file + rank) % 2 == 0:  # dark squares are hatched, as in print
            for k in range(-SQUARE, SQUARE, 6):
                start, end = max(k, 0), min(k + SQUARE, SQUARE) - 1
                d.line((x + start, y + start - k, x + end, y + end - k), fill=HATCH)
        piece = board.piece_at(square)
        if piece:
            centre = (x + SQUARE // 2, y + SQUARE // 2)
            kind = piece.symbol().lower()
            d.ellipse(
                (centre[0] - 27, centre[1] - 27, centre[0] + 27, centre[1] + 27),
                fill=PAPER,
            )
            if piece.color == chess.WHITE:
                d.text(centre, GLYPHS[kind], font=sans(56), anchor="mm", fill=PAPER)
                d.text(centre, HOLLOW[kind], font=sans(56), anchor="mm", fill=INK)
                if kind == "n":  # the knight's outline is hairline thin in this face
                    d.text(
                        (centre[0] + 1, centre[1]),
                        HOLLOW[kind],
                        font=sans(56),
                        anchor="mm",
                        fill=INK,
                    )
            else:
                d.text(centre, GLYPHS[kind], font=sans(56), anchor="mm", fill=INK)
    d.rectangle(
        (left - 4, top - 4, left + 8 * SQUARE + 3, top + 8 * SQUARE + 3), outline=INK
    )
    d.rectangle(
        (left - 1, top - 1, left + 8 * SQUARE, top + 8 * SQUARE), outline=INK, width=2
    )
    for k in range(8):
        across = left + k * SQUARE + SQUARE // 2
        down = top + (7 - k) * SQUARE + SQUARE // 2
        d.text(
            (across, top - EDGE // 2 - 2),
            "abcdefgh"[k],
            font=serif(15),
            anchor="mm",
            fill=INK,
        )
        d.text((EDGE // 2 - 2, down), str(k + 1), font=serif(15), anchor="mm", fill=INK)
    white = chess.popcount(board.occupied_co[chess.WHITE])
    black = chess.popcount(board.occupied_co[chess.BLACK])
    foot = top + 8 * SQUARE + 24
    if title:
        d.text((left, foot), caption, font=serif(17), anchor="lm", fill=INK)
    else:
        turn = "White" if board.turn else "Black"
        d.text((left, foot), f"{turn} to move", font=serif(17), anchor="lm", fill=INK)
    d.text(
        (WIDTH - EDGE, foot),
        f"({white}+{black})",
        font=serif(17),
        anchor="rm",
        fill=INK,
    )
    for row in range(0, len(moves), 6):
        words = [
            (f"{k // 2 + 1}. " if k % 2 == 0 else "") + moves[k]
            for k in range(row, min(row + 6, len(moves)))
        ]
        d.text(
            (left, foot + 28 + 22 * (row // 6)),
            "  ".join(words),
            font=serif(16),
            anchor="lm",
            fill=INK,
        )
    return np.asarray(image)


def grade(target, plies, text):
    """Play the submitted game from the start; return (won, reason, moves that were legal)."""
    board, played = chess.Board(), []
    words = text.split()
    for word in words[:plies]:
        try:
            move = chess.Move.from_uci(word.lower())
        except ValueError:
            return False, f"{word[:8]!r} is not a move", played
        if move not in board.legal_moves:
            return False, f"move {len(played) + 1} is illegal", played
        board.push(move)
        played.append(move.uci())
    if len(words) != plies:
        return False, f"sent {len(words)} moves, not {plies}", played
    if board.board_fen() != target:
        return False, "reached a different position", played
    return True, "reached the position", played


class ProofGame(gym.Env):
    """One submitted game per episode, replayed move by move against the rules of chess."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, plies=8, tempo=False):
        if plies not in book(tempo):
            raise ValueError(
                f"The book has games of {sorted(book(tempo))} single moves"
            )
        self.render_mode = render_mode
        self.plies, self.tempo = plies, tempo
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.action_space = spaces.Text(
            min_length=0, max_length=6 * LONGEST, charset="abcdefgh12345678qrn "
        )
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        games = book(self.tempo)[self.plies]
        # A seed names its place in the book, so nearby seeds are different problems.
        place = int(self.np_random.integers(len(games))) if seed is None else seed
        self.game = games[place % len(games)]
        game = chess.Board()
        for move in self.game:
            game.push_uci(move)
        self.target, self.verdict = game.board_fen(), None
        white = (self.plies + 1) // 2
        turn = "White" if game.turn else "Black"
        full = f"{self.plies // 2}.5" if self.plies % 2 else f"{self.plies // 2}.0"
        self.caption = f"Proof game in {full} moves"
        self.frame = draw(game, self.caption)
        info = {
            "statement": RULES.format(
                plies=self.plies, white=white, black=self.plies - white, turn=turn
            ),
            "plies": self.plies,
        }
        return self.frame, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The game has already been submitted")
        if not isinstance(action, str) or len(action) > self.action_space.max_length:
            raise ValueError("Submit the moves as text")
        won, reason, played = grade(self.target, self.plies, action)
        self.verdict = {"success": won, "reason": reason, "played": played}
        return self.frame, float(won), True, False, dict(self.verdict)

    def render(self):
        return self.frame


def replay(seed, text, **variant):
    """Regrade a submitted game from its seed alone."""
    env = ProofGame(**variant)
    env.reset(seed=seed)
    return env.step(text)[4]
