"""Publication-style renderer for Whim/Sudoku-v0 (Variant Sudoku)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface
from worlds.sudoku.solver import VariantPuzzle

WIDTH, HEIGHT = 1020, 760
CELL = 72
BOARD_X = 56
BOARD_Y = 66
BOARD_SIZE = CELL * 9  # 648


def _cell_center(idx: int) -> tuple[int, int]:
    r, c = divmod(idx, 9)
    return (
        BOARD_X + c * CELL + CELL // 2,
        BOARD_Y + r * CELL + CELL // 2,
    )


def _draw_dashed_segment(
    draw: ImageDraw.ImageDraw,
    p1: tuple[int, int],
    p2: tuple[int, int],
    fill: tuple[int, int, int],
    width: int = 2,
    dash: int = 6,
    gap: int = 5,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 1:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def render_sudoku(
    puzzle: VariantPuzzle,
    submitted: tuple[int, ...] | list[int] | None = None,
    status: str = "",
) -> np.ndarray:
    """Render the 9x9 Variant Sudoku board with cages, thermos, Kropki dots, and legend."""
    img = Image.new("RGB", (WIDTH, HEIGHT), (247, 248, 250))
    draw = ImageDraw.Draw(img)

    f_title = sans(20, bold=True)
    f_head = sans(14, bold=True)
    f_body = sans(12)
    f_coord = sans(13, bold=True)
    f_digit = sans(34, bold=True)
    f_sum = typeface("DejaVuSansMono.ttf", 12)

    # Board background
    draw.rectangle(
        [BOARD_X, BOARD_Y, BOARD_X + BOARD_SIZE, BOARD_Y + BOARD_SIZE],
        fill=(255, 255, 255),
    )

    # Coordinate labels (R1..R9 on left, C1..C9 on top)
    for i in range(9):
        cx = BOARD_X + i * CELL + CELL // 2
        cy = BOARD_Y + i * CELL + CELL // 2
        draw.text((cx - 9, BOARD_Y - 26), f"C{i + 1}", fill=(64, 78, 98), font=f_coord)
        draw.text((BOARD_X - 30, cy - 8), f"R{i + 1}", fill=(64, 78, 98), font=f_coord)

    # --- 1. Subtle Killer cage tints (so adjacent cages are unmistakably distinct) ---
    cage_tints = (
        (240, 247, 255),
        (255, 248, 238),
        (242, 252, 244),
        (250, 243, 255),
    )
    for ci, cage in enumerate(puzzle.cages):
        tint = cage_tints[ci % len(cage_tints)]
        for idx in cage.cells:
            r, c = divmod(idx, 9)
            x0 = BOARD_X + c * CELL
            y0 = BOARD_Y + r * CELL
            draw.rectangle([x0 + 1, y0 + 1, x0 + CELL - 1, y0 + CELL - 1], fill=tint)

    # --- 2. Thermometers (underneath digits & grid lines) ---
    thermo_col = (196, 206, 218)
    thermo_bulb = (164, 178, 196)
    for thermo in puzzle.thermos:
        pts = [_cell_center(idx) for idx in thermo]
        # Bulb at start
        bx, by = pts[0]
        draw.ellipse(
            [bx - 24, by - 24, bx + 24, by + 24],
            fill=thermo_bulb,
            outline=(132, 148, 168),
            width=2,
        )
        # Stem segments + rounded joints
        for a, b in pairwise(pts):
            draw.line([a, b], fill=thermo_col, width=16)
        for px, py in pts[1:]:
            draw.ellipse([px - 8, py - 8, px + 8, py + 8], fill=thermo_col)
        # Subtle directional dot at tip so bulb->tip is unmistakable
        tx, ty = pts[-1]
        draw.ellipse([tx - 4, ty - 4, tx + 4, ty + 4], fill=(138, 152, 170))

    # --- 2b. German Whispers (emerald green lines, |a - b| >= 5) ---
    whisper_col = (52, 176, 108)
    for line in puzzle.whispers:
        pts = [_cell_center(idx) for idx in line]
        for a, b in pairwise(pts):
            draw.line([a, b], fill=whisper_col, width=8)
        for px, py in pts:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=whisper_col)

    # --- 2c. Arrows (purple circle + thin shaft + arrowhead, sum(shaft) == circle) ---
    arrow_col = (146, 94, 184)
    for arrow in puzzle.arrows:
        cx, cy = _cell_center(arrow.circle)
        pts = [(cx, cy)] + [_cell_center(s) for s in arrow.shaft]
        # Draw hollow circle in the sum cell
        r_circ = 23
        draw.ellipse(
            [cx - r_circ, cy - r_circ, cx + r_circ, cy + r_circ],
            fill=(255, 255, 255),
            outline=arrow_col,
            width=3,
        )
        # Start shaft from the edge of the circle toward pts[1]
        dx0 = pts[1][0] - cx
        dy0 = pts[1][1] - cy
        d0 = max(1.0, (dx0 * dx0 + dy0 * dy0) ** 0.5)
        start_pt = (cx + dx0 / d0 * r_circ, cy + dy0 / d0 * r_circ)
        shaft_pts = [start_pt] + pts[1:]
        for a, b in pairwise(shaft_pts):
            draw.line([a, b], fill=arrow_col, width=3)
        # Arrowhead at tip
        p_prev, p_tip = shaft_pts[-2], shaft_pts[-1]
        adx, ady = p_tip[0] - p_prev[0], p_tip[1] - p_prev[1]
        ad = max(1.0, (adx * adx + ady * ady) ** 0.5)
        ux, uy = adx / ad, ady / ad
        vx, vy = -uy, ux
        head = [
            (p_tip[0] + ux * 4, p_tip[1] + uy * 4),
            (p_tip[0] - ux * 10 + vx * 7, p_tip[1] - uy * 10 + vy * 7),
            (p_tip[0] - ux * 10 - vx * 7, p_tip[1] - uy * 10 - vy * 7),
        ]
        draw.polygon(head, fill=arrow_col)

    # --- 2. Killer cages (inset dashed perimeter + top-left target sum) ---
    cage_col = (56, 108, 172)
    inset = 6
    for cage in puzzle.cages:
        cset = set(cage.cells)
        for idx in cage.cells:
            r, c = divmod(idx, 9)
            x0 = BOARD_X + c * CELL
            y0 = BOARD_Y + r * CELL
            x1 = x0 + CELL
            y1 = y0 + CELL

            top_in = r > 0 and ((r - 1) * 9 + c) in cset
            bot_in = r < 8 and ((r + 1) * 9 + c) in cset
            lft_in = c > 0 and (r * 9 + (c - 1)) in cset
            rgt_in = c < 8 and (r * 9 + (c + 1)) in cset

            ix0 = x0 if lft_in else x0 + inset
            ix1 = x1 if rgt_in else x1 - inset
            iy0 = y0 if top_in else y0 + inset
            iy1 = y1 if bot_in else y1 - inset

            if not top_in:
                _draw_dashed_segment(draw, (ix0, y0 + inset), (ix1, y0 + inset), cage_col)
            if not bot_in:
                _draw_dashed_segment(draw, (ix0, y1 - inset), (ix1, y1 - inset), cage_col)
            if not lft_in:
                _draw_dashed_segment(draw, (x0 + inset, iy0), (x0 + inset, iy1), cage_col)
            if not rgt_in:
                _draw_dashed_segment(draw, (x1 - inset, iy0), (x1 - inset, iy1), cage_col)

        # Target sum in top-left corner of first (top-leftmost) cell in cage
        anchor = min(cage.cells)
        ar, ac = divmod(anchor, 9)
        ax = BOARD_X + ac * CELL + 4
        ay = BOARD_Y + ar * CELL + 3
        label = str(cage.total)
        bw = 18 if len(label) == 2 else 12
        draw.rectangle([ax, ay, ax + bw, ay + 14], fill=(255, 255, 255))
        draw.text((ax + 2, ay), label, fill=(32, 74, 132), font=f_sum)

    # --- 3. 9x9 Grid lines ---
    for i in range(10):
        thick = 3 if i % 3 == 0 else 1
        col = (24, 32, 46) if i % 3 == 0 else (168, 178, 192)
        x = BOARD_X + i * CELL
        y = BOARD_Y + i * CELL
        draw.line([(x, BOARD_Y), (x, BOARD_Y + BOARD_SIZE)], fill=col, width=thick)
        draw.line([(BOARD_X, y), (BOARD_X + BOARD_SIZE, y)], fill=col, width=thick)

    # --- 4. Kropki dots (right on the shared border between adjacent cells) ---
    for dot in puzzle.kropki:
        ax, ay = _cell_center(dot.a)
        bx, by = _cell_center(dot.b)
        mx, my = (ax + bx) // 2, (ay + by) // 2
        r_dot = 7
        if dot.kind == "white":
            draw.ellipse(
                [mx - r_dot, my - r_dot, mx + r_dot, my + r_dot],
                fill=(255, 255, 255),
                outline=(24, 32, 46),
                width=2,
            )
        else:
            draw.ellipse(
                [mx - r_dot, my - r_dot, mx + r_dot, my + r_dot],
                fill=(22, 28, 38),
                outline=(22, 28, 38),
                width=2,
            )

    # --- 5. Digits (givens in dark charcoal; submitted fills in blue/red) ---
    for idx in range(81):
        cx, cy = _cell_center(idx)
        g = puzzle.givens[idx]
        if g != 0:
            draw.text((cx - 10, cy - 19), str(g), fill=(18, 26, 38), font=f_digit)
        elif submitted is not None and 1 <= submitted[idx] <= 9:
            col = (
                (30, 110, 210)
                if submitted[idx] == puzzle.solution[idx]
                else (214, 54, 54)
            )
            draw.text(
                (cx - 10, cy - 19), str(submitted[idx]), fill=col, font=f_digit
            )

    # --- 6. Right-hand rules & stats panel ---
    px = BOARD_X + BOARD_SIZE + 26
    pw = WIDTH - px - 18
    draw.rounded_rectangle(
        [px, BOARD_Y, px + pw, BOARD_Y + BOARD_SIZE],
        radius=12,
        fill=(255, 255, 255),
        outline=(206, 214, 224),
        width=2,
    )

    y = BOARD_Y + 14
    draw.text((px + 16, y), "VARIANT SUDOKU", fill=(20, 30, 46), font=f_title)
    y += 26
    draw.text(
        (px + 16, y),
        "9x9 + 6 Layered Constraints",
        fill=(84, 98, 118),
        font=f_body,
    )
    y += 22
    draw.line([(px + 14, y), (px + pw - 14, y)], fill=(224, 230, 238), width=1)
    y += 12

    rules = [
        ("1. Classic 9x9 + Anti-Knight", "1-9 per row/col/box; equal digits cannot be a knight's move apart."),
        ("2. Killer Cages", "Dashed tinted cages: distinct digits summing to corner total."),
        ("3. Thermometers", "Gray bulb to tip: digits strictly increase."),
        ("4. Kropki Dots", "White = consecutive (|a-b|=1); Black = 2:1 ratio."),
        ("5. German Whispers", "Green lines: adjacent digits differ by >= 5 (no 5)."),
        ("6. Arrow Sums", "Purple circle = sum of digits along its arrow shaft."),
    ]
    for title, desc in rules:
        draw.text((px + 16, y), title, fill=(28, 52, 88), font=f_head)
        y += 18
        words = desc.split()
        line = ""
        for w in words:
            test = f"{line} {w}".strip()
            if len(test) > 36:
                draw.text((px + 16, y), line, fill=(68, 78, 92), font=f_body)
                y += 15
                line = w
            else:
                line = test
        if line:
            draw.text((px + 16, y), line, fill=(68, 78, 92), font=f_body)
            y += 20

    y += 4
    draw.line([(px + 14, y), (px + pw - 14, y)], fill=(224, 230, 238), width=1)
    y += 12

    # Visual mini-legend icons
    draw.ellipse([px + 18, y, px + 34, y + 16], fill=(164, 178, 196), outline=(132, 148, 168), width=2)
    draw.line([(px + 34, y + 8), (px + 54, y + 8)], fill=(196, 206, 218), width=7)
    draw.text((px + 62, y + 1), "Thermo", fill=(58, 68, 82), font=f_body)

    draw.line([(px + 130, y + 8), (px + 162, y + 8)], fill=(52, 176, 108), width=6)
    draw.text((px + 170, y + 1), "Whisper (>=5)", fill=(58, 68, 82), font=f_body)
    y += 24

    draw.ellipse([px + 18, y, px + 32, y + 14], fill=(255, 255, 255), outline=(146, 94, 184), width=2)
    draw.line([(px + 32, y + 7), (px + 54, y + 7)], fill=(146, 94, 184), width=3)
    draw.polygon([(px + 56, y + 7), (px + 48, y + 3), (px + 48, y + 11)], fill=(146, 94, 184))
    draw.text((px + 62, y), "Arrow sum", fill=(58, 68, 82), font=f_body)

    draw.ellipse([px + 136, y + 1, px + 148, y + 13], fill=(255, 255, 255), outline=(24, 32, 46), width=2)
    draw.ellipse([px + 154, y + 1, px + 166, y + 13], fill=(22, 28, 38))
    draw.text((px + 172, y), "Kropki", fill=(58, 68, 82), font=f_body)
    y += 24

    draw.line([(px + 14, y), (px + pw - 14, y)], fill=(224, 230, 238), width=1)
    y += 12

    n_givens = sum(1 for v in puzzle.givens if v != 0)
    stats = (
        f"Givens: {n_givens}/81  |  Cages: {len(puzzle.cages)}\n"
        f"Thermos: {len(puzzle.thermos)}  |  Whispers: {len(puzzle.whispers)}\n"
        f"Arrows: {len(puzzle.arrows)}  |  Kropki: {len(puzzle.kropki)}"
    )
    for ln in stats.splitlines():
        draw.text((px + 16, y), ln, fill=(44, 62, 86), font=f_sum)
        y += 18

    if status:
        y += 8
        col = (26, 134, 72) if "solved" in status.lower() else (196, 48, 48)
        draw.text((px + 16, y), status[:34], fill=col, font=f_head)

    return np.asarray(img, dtype=np.uint8)
