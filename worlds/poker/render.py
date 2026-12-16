"""Broadcast-style poker table renderer for masked pre-showdown and revealed frames."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from worlds.fonts import typeface

from .hands import Hand, Player

WIDTH, HEIGHT = 960, 540

BG = (14, 18, 24)
RAIL_OUTER = (52, 36, 26)
RAIL_INNER = (86, 62, 42)
FELT_DARK = (16, 64, 48)
FELT_LIGHT = (24, 88, 64)
FELT_LINE = (44, 120, 88)
PANEL = (22, 27, 36)
PANEL_BORDER = (58, 68, 84)
INK = (242, 240, 234)
MUTED = (156, 164, 176)
GOLD = (239, 188, 92)
RED = (218, 68, 68)
GREEN = (68, 194, 124)
MASK_FILL = (28, 33, 44)
MASK_STRIPE = (42, 49, 64)

SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
SUIT_COLOR = {
    "s": (26, 30, 38),
    "c": (26, 30, 38),
    "h": (204, 42, 52),
    "d": (204, 42, 52),
}


def _font(size: int, *, bold: bool = False, mono: bool = False):
    name = (
        "DejaVuSansMono.ttf"
        if mono
        else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    )
    return typeface(name, size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _draw_card(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    card: str,
    *,
    highlight: bool = False,
) -> None:
    rank = "10" if card[0].upper() == "T" else card[0].upper()
    suit = card[1].lower()
    color = SUIT_COLOR[suit]
    sym = SUIT_SYMBOL[suit]
    outline = GOLD if highlight else (210, 214, 222)
    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=8, fill=(248, 248, 245), outline=outline, width=2
    )
    rfont = _font(max(14, int(h * 0.25)), bold=True)
    sfont_small = _font(max(12, int(h * 0.20)))
    sfont_big = _font(max(20, int(h * 0.38)))
    draw.text((x + 6, y + 4), rank, font=rfont, fill=color)
    draw.text((x + 7, y + 4 + int(h * 0.24)), sym, font=sfont_small, fill=color)
    draw.text(
        (x + w // 2, y + int(h * 0.63)), sym, font=sfont_big, fill=color, anchor="mm"
    )


def _draw_masked_card(
    draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int
) -> None:
    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=8, fill=MASK_FILL, outline=(96, 108, 128), width=2
    )
    for offset in range(-h, w + h, 10):
        x0 = max(x + 4, x + offset)
        y0 = y + 4 + max(0, -offset)
        x1 = min(x + w - 4, x + offset + h - 8)
        y1 = y + h - 4 - max(0, (x + offset + h - 8) - (x + w - 4))
        if x0 < x1 and y0 < y1:
            draw.line((x0, y0, x1, y1), fill=MASK_STRIPE, width=2)
    draw.rounded_rectangle(
        (x + 6, y + h // 2 - 14, x + w - 6, y + h // 2 + 14),
        radius=5,
        fill=(18, 22, 30),
        outline=GOLD,
        width=1,
    )
    draw.text(
        (x + w // 2, y + h // 2),
        "?",
        font=_font(max(16, int(h * 0.28)), bold=True),
        fill=GOLD,
        anchor="mm",
    )


def _draw_player_hud(
    draw: ImageDraw.ImageDraw,
    player: Player,
    seat_index: int,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    reveal: bool,
    is_winner: bool,
    is_predicted: bool,
    hand_rank: str,
) -> None:
    border = PANEL_BORDER
    width = 2
    if reveal and is_winner:
        border = GREEN
        width = 3
    elif reveal and is_predicted and not is_winner:
        border = RED
        width = 3

    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=10, fill=PANEL, outline=border, width=width
    )
    # Accent bar on top
    draw.rounded_rectangle(
        (x + 2, y + 2, x + w - 2, y + 8), radius=3, fill=player.color
    )

    # Seat & position badge
    badge_text = f"PLAYER {seat_index} · {player.position}"
    draw.text((x + 14, y + 16), badge_text, font=_font(12, bold=True), fill=GOLD)
    draw.text((x + 14, y + 34), player.name, font=_font(20, bold=True), fill=INK)

    # Stack & action status
    draw.text(
        (x + 14, y + 62),
        f"Stack: {player.stack}",
        font=_font(12, mono=True),
        fill=MUTED,
    )
    draw.rounded_rectangle(
        (x + 14, y + 84, x + 190, y + 108),
        radius=5,
        fill=(34, 42, 56),
        outline=(68, 80, 98),
        width=1,
    )
    draw.text(
        (x + 102, y + 96),
        player.status,
        font=_font(11, bold=True),
        fill=INK,
        anchor="mm",
    )

    # Hole cards on the right side of the player HUD
    cw, ch = 56, 80
    cx = x + w - 14 - (cw * 2 + 8)
    cy = y + 20
    if reveal:
        for i, card in enumerate(player.hole_cards):
            _draw_card(draw, cx + i * (cw + 8), cy, cw, ch, card, highlight=is_winner)
    else:
        for i in range(2):
            _draw_masked_card(draw, cx + i * (cw + 8), cy, cw, ch)

    # Bottom bar inside HUD: masked equity or revealed hand rank
    bar_y = y + h - 34
    if reveal:
        tag = "WINNER · " if is_winner else ""
        rank_text = (
            f"{tag}{hand_rank}" if hand_rank else ("WINNER" if is_winner else "LOST")
        )
        fill = (24, 62, 44) if is_winner else (32, 37, 48)
        text_color = GREEN if is_winner else MUTED
        draw.rounded_rectangle(
            (x + 12, bar_y, x + w - 12, bar_y + 24), radius=5, fill=fill
        )
        draw.text(
            (x + w // 2, bar_y + 12),
            rank_text,
            font=_font(12, bold=True),
            fill=text_color,
            anchor="mm",
        )
    else:
        draw.rounded_rectangle(
            (x + 12, bar_y, x + w - 12, bar_y + 24), radius=5, fill=(30, 35, 46)
        )
        draw.text(
            (x + w // 2, bar_y + 12),
            "CARDS HIDDEN · WIN % MASKED",
            font=_font(11, bold=True),
            fill=MUTED,
            anchor="mm",
        )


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
    """Render a 960x540 RGB broadcast frame for the given poker hand."""
    if (reveal and hand.revealed_image is not None) or (
        not reveal and hand.masked_image is not None
    ):
        return _render_media_frame(hand, reveal=reveal, predicted=predicted)

    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)

    # Top broadcast header
    draw.rectangle((0, 0, WIDTH, 46), fill=(18, 22, 30))
    draw.line((0, 46, WIDTH, 46), fill=PANEL_BORDER, width=1)
    draw.ellipse((18, 17, 29, 28), fill=RED)
    draw.text((38, 23), "LIVE", font=_font(12, bold=True), fill=RED, anchor="lm")
    draw.text(
        (80, 23),
        f"{hand.event}  ·  {hand.stakes}",
        font=_font(14, bold=True),
        fill=INK,
        anchor="lm",
    )

    pill_text = "SHOWDOWN REVEALED" if reveal else "SHOWDOWN · CARDS HIDDEN"
    pill_fill = (24, 62, 44) if reveal else (54, 42, 22)
    pill_color = GREEN if reveal else GOLD
    draw.rounded_rectangle(
        (WIDTH - 236, 10, WIDTH - 16, 36),
        radius=13,
        fill=pill_fill,
        outline=pill_color,
        width=1,
    )
    draw.text(
        (WIDTH - 126, 23),
        pill_text,
        font=_font(11, bold=True),
        fill=pill_color,
        anchor="mm",
    )

    # Poker table felt oval
    draw.rounded_rectangle(
        (70, 58, WIDTH - 70, 234),
        radius=88,
        fill=RAIL_OUTER,
        outline=RAIL_INNER,
        width=6,
    )
    draw.rounded_rectangle(
        (88, 70, WIDTH - 88, 222), radius=76, fill=FELT_DARK, outline=FELT_LINE, width=2
    )
    draw.rounded_rectangle((106, 82, WIDTH - 106, 210), radius=64, fill=FELT_LIGHT)

    # Pot display above board
    pot_label = f"POT  {hand.pot}"
    draw.rounded_rectangle(
        (WIDTH // 2 - 115, 76, WIDTH // 2 + 115, 104),
        radius=14,
        fill=(14, 22, 18),
        outline=GOLD,
        width=1,
    )
    draw.text(
        (WIDTH // 2, 90),
        pot_label,
        font=_font(14, bold=True),
        fill=GOLD,
        anchor="mm",
    )

    # Community board cards (Flop | Turn | River)
    cw, ch = 64, 92
    gap = 10
    extra_gap = 10
    total_w = 5 * cw + 4 * gap + 2 * extra_gap
    bx = (WIDTH - total_w) // 2
    by = 112
    for idx, card in enumerate(hand.board):
        x = bx + idx * (cw + gap)
        if idx >= 3:
            x += extra_gap
        if idx >= 4:
            x += extra_gap
        _draw_card(draw, x, by, cw, ch, card)

    # Street markers subtle under cards
    draw.text(
        (bx + (3 * cw + 2 * gap) // 2, by + ch + 11),
        "FLOP",
        font=_font(10, bold=True),
        fill=(160, 206, 184),
        anchor="mm",
    )
    draw.text(
        (bx + 3 * (cw + gap) + extra_gap + cw // 2, by + ch + 11),
        "TURN",
        font=_font(10, bold=True),
        fill=(160, 206, 184),
        anchor="mm",
    )
    draw.text(
        (bx + 4 * (cw + gap) + 2 * extra_gap + cw // 2, by + ch + 11),
        "RIVER",
        font=_font(10, bold=True),
        fill=(160, 206, 184),
        anchor="mm",
    )

    # Left & Right Player Broadcast HUDs
    hud_w, hud_h = 444, 152
    hud_y = 244
    for seat_idx, hud_x in enumerate((24, WIDTH - 24 - hud_w)):
        _draw_player_hud(
            draw,
            hand.players[seat_idx],
            seat_idx,
            hud_x,
            hud_y,
            hud_w,
            hud_h,
            reveal=reveal,
            is_winner=(seat_idx == hand.winner),
            is_predicted=(predicted == seat_idx),
            hand_rank=hand.hand_ranks[seat_idx],
        )

    # Street-by-street broadcast action ticker
    ticker_y = 406
    ticker_h = 84
    streets = ("Preflop", "Flop", "Turn", "River")
    col_w = (WIDTH - 48 - 3 * 10) // 4
    body_font = _font(11)
    for i, street in enumerate(streets):
        cx = 24 + i * (col_w + 10)
        draw.rounded_rectangle(
            (cx, ticker_y, cx + col_w, ticker_y + ticker_h),
            radius=7,
            fill=PANEL,
            outline=PANEL_BORDER,
            width=1,
        )
        draw.text(
            (cx + 10, ticker_y + 8),
            street.upper(),
            font=_font(10, bold=True),
            fill=GOLD,
        )
        lines = _wrap(draw, hand.actions.get(street, "—"), body_font, col_w - 20)
        for line_idx, line in enumerate(lines[:4]):
            draw.text(
                (cx + 10, ticker_y + 24 + line_idx * 14),
                line,
                font=body_font,
                fill=INK,
            )

    # Bottom bar: booth commentary before reveal, or verdict banner after reveal
    bar_y = 498
    if reveal and predicted is not None:
        correct = predicted == hand.winner
        bar_fill = (22, 62, 42) if correct else (72, 26, 30)
        bar_border = GREEN if correct else RED
        verdict = "CORRECT (+1.0)" if correct else "WRONG (0.0)"
        draw.rounded_rectangle(
            (24, bar_y, WIDTH - 24, HEIGHT - 10),
            radius=6,
            fill=bar_fill,
            outline=bar_border,
            width=1,
        )
        draw.text(
            (WIDTH // 2, (bar_y + HEIGHT - 10) // 2),
            f"PREDICTED: {hand.players[predicted].name}   ·   WINNER: {hand.players[hand.winner].name}   ·   {verdict}",
            font=_font(13, bold=True),
            fill=bar_border,
            anchor="mm",
        )
    else:
        draw.rounded_rectangle(
            (24, bar_y, WIDTH - 24, HEIGHT - 10),
            radius=6,
            fill=(18, 22, 30),
            outline=PANEL_BORDER,
            width=1,
        )
        draw.text(
            (36, (bar_y + HEIGHT - 10) // 2),
            hand.commentary,
            font=_font(11),
            fill=MUTED,
            anchor="lm",
        )

    return np.asarray(img, dtype=np.uint8)
