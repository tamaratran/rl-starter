"""Work out the game that led to a chess position, from a picture of the board."""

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
    "12moves": {"plies": 24, "captures": 5},
    "20moves": {"plies": 40, "captures": 9},
    "30moves": {"plies": 60, "captures": 14},
}
LONGEST = 80
RULES = (
    "The picture is a chess board seen from White's side: files a to h run left to right "
    "and rank 1 is at the bottom. This position came up in a game that began from the "
    "normal starting position, after exactly {moves} moves by White and {moves} by Black, "
    "so it is White's turn. Find a game that reaches it. Submit all {plies} moves in order, "
    "White's first, separated by spaces, each as the square it leaves and the square it "
    "reaches, like e2e4, with the new piece's letter after a promotion, like a7a8q; a "
    "castling move is the king's move, like e1g1. Every move must be legal, and after the "
    "last one every square must hold exactly what the picture shows."
)


def compose(rng, plies, captures):
    """A random legal game with enough captures that the missing pieces must be explained."""
    while True:
        board = chess.Board()
        for _ in range(plies):
            moves = list(board.legal_moves)
            weight = np.array([4.0 if board.is_capture(m) else 1.0 for m in moves])
            board.push(moves[int(rng.choice(len(moves), p=weight / weight.sum()))])
            if board.is_game_over():
                break
        taken = 32 - len(board.piece_map())
        if len(board.move_stack) == plies and taken >= captures:
            return board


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


class Retro(gym.Env):
    """One submitted game per episode, replayed move by move against the rules of chess."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, plies=24, captures=5):
        if not (2 <= plies <= LONGEST and plies % 2 == 0):
            raise ValueError(f"A game has an even number of moves, 2 to {LONGEST}")
        if not 0 <= captures <= (plies - 2) // 2:  # nothing can be taken before move 2
            raise ValueError("Too many captures for a game this short")
        self.render_mode = render_mode
        self.plies, self.captures = plies, captures
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.action_space = spaces.Text(
            min_length=0, max_length=6 * LONGEST, charset="abcdefgh12345678qrn "
        )
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        game = compose(self.np_random, self.plies, self.captures)
        self.game = [move.uci() for move in game.move_stack]
        self.target, self.verdict = game.board_fen(), None
        self.caption = f"White to move  ·  after {self.plies // 2} moves each"
        self.frame = draw(game, self.caption)
        info = {
            "statement": RULES.format(moves=self.plies // 2, plies=self.plies),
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
    env = Retro(**variant)
    env.reset(seed=seed)
    return env.step(text)[4]
