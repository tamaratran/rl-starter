"""Frame the masked pre-showdown storyboard and the revealed showdown of a real broadcast hand."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from worlds.fonts import typeface

from .hands import Hand

WIDTH, HEIGHT = 1280, 1480

BG = (14, 18, 24)
INK = (242, 240, 234)
GOLD = (239, 188, 92)
RED = (218, 68, 68)
GREEN = (68, 194, 124)


def _font(size: int, *, bold: bool = False, mono: bool = False):
    name = (
        "DejaVuSansMono.ttf"
        if mono
        else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    )
    return typeface(name, size)


def _render_media_frame(
    hand: Hand,
    *,
    reveal: bool,
    predicted: int | None,
) -> np.ndarray:
    path: Path | None = hand.revealed_image if reveal else hand.masked_image
    if path is None or not path.exists():
        raise FileNotFoundError(f"Missing broadcast frame for hand {hand.id!r}: {path}")
    header_h = 40
    footer_h = 42 if (reveal and predicted is not None) else 0
    viewport_h = HEIGHT - header_h - footer_h

    raw = Image.open(path).convert("RGB")
    fitted = ImageOps.pad(raw, (WIDTH, viewport_h), color=BG)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    canvas.paste(fitted, (0, header_h))
    draw = ImageDraw.Draw(canvas)

    # Broadcast top bar
    draw.rectangle((0, 0, WIDTH, header_h), fill=(12, 16, 22))
    draw.ellipse((14, 14, 24, 24), fill=RED)
    draw.text(
        (32, 20),
        f"LIVE · {hand.event} · {hand.title}",
        font=_font(13, bold=True),
        fill=INK,
        anchor="lm",
    )
    badge = "SHOWDOWN REVEALED" if reveal else "SHOWDOWN · CARDS HIDDEN"
    badge_color = GREEN if reveal else GOLD
    draw.text(
        (WIDTH - 16, 20),
        badge,
        font=_font(12, bold=True),
        fill=badge_color,
        anchor="rm",
    )

    if footer_h and predicted is not None:
        correct = predicted == hand.winner
        banner_bg = (22, 68, 46) if correct else (78, 28, 32)
        banner_fg = GREEN if correct else RED
        draw.rectangle((0, HEIGHT - footer_h, WIDTH, HEIGHT), fill=banner_bg)
        verdict = "CORRECT (+1.0)" if correct else "WRONG (0.0)"
        text = (
            f"PREDICTED: {hand.players[predicted].name}   ·   "
            f"WINNER: {hand.players[hand.winner].name}   ·   {verdict}"
        )
        draw.text(
            (WIDTH // 2, HEIGHT - footer_h // 2),
            text,
            font=_font(14, bold=True),
            fill=banner_fg,
            anchor="mm",
        )
    return np.asarray(canvas, dtype=np.uint8)


def render_hand(
    hand: Hand,
    *,
    reveal: bool = False,
    predicted: int | None = None,
) -> np.ndarray:
    """A 1280x1480 RGB frame of real footage: the masked storyboard, or the showdown reveal."""
    return _render_media_frame(hand, reveal=reveal, predicted=predicted)
