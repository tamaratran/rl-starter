"""Work out the game that led to a chess position, from a picture of the board."""

import functools
from pathlib import Path
from typing import ClassVar

import chess
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from ..fonts import sans

SQUARE, EDGE, HEAD = 72, 34, 56
WIDTH, HEIGHT = 8 * SQUARE + 2 * EDGE, 8 * SQUARE + 2 * EDGE + HEAD
LIGHT, DARK, FRAME = (240, 217, 181), (181, 136, 99), (38, 36, 33)
GLYPHS = dict(zip("kqrbnp", "♚♛♜♝♞♟"))
VARIANTS = {
    "4moves": {"plies": 8, "tempo": True},
    "4.5moves": {"plies": 9},
    "5moves": {"plies": 10},
}
LONGEST = 10
RULES = (
    "The picture is a chess board seen from White's side: files a to h run left to right "
    "and rank 1 is at the bottom. It is a proof game problem. This position was reached "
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


def draw(board, caption):
    image = Image.new("RGB", (WIDTH, HEIGHT), FRAME)
    d = ImageDraw.Draw(image)
    d.text((EDGE, HEAD // 2 + 4), caption, font=sans(19, True), fill=(232, 230, 225))
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        x, y = EDGE + file * SQUARE, HEAD + EDGE + (7 - rank) * SQUARE
        d.rectangle(
            (x, y, x + SQUARE - 1, y + SQUARE - 1),
            fill=LIGHT if (file + rank) % 2 else DARK,
        )
        piece = board.piece_at(square)
        if piece:
            white = piece.color == chess.WHITE
            d.text(
                (x + SQUARE // 2, y + SQUARE // 2),
                GLYPHS[piece.symbol().lower()],
                font=sans(54),
                anchor="mm",
                fill=(250, 250, 246) if white else (28, 28, 30),
                stroke_width=2,
                stroke_fill=(28, 28, 30) if white else (236, 236, 230),
            )
    for k in range(8):
        across = EDGE + k * SQUARE + SQUARE // 2
        down = HEAD + EDGE + (7 - k) * SQUARE + SQUARE // 2
        for y in (HEAD + EDGE // 2, HEIGHT - EDGE // 2):
            d.text((across, y), "abcdefgh"[k], font=sans(16), anchor="mm", fill=LIGHT)
        for x in (EDGE // 2, WIDTH - EDGE // 2):
            d.text((x, down), str(k + 1), font=sans(16), anchor="mm", fill=LIGHT)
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
        self.caption = f"{turn} to move  ·  after {self.plies} single moves"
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
