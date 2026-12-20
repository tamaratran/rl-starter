"""Strategic world-map renderer for Whim/Pandemic-v0."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface

WIDTH, HEIGHT = 960, 640

COLOR_RGB = {
    "blue": (66, 153, 245),
    "yellow": (240, 198, 56),
    "black": (152, 162, 180),
    "red": (236, 82, 75),
}

COLOR_DARK = {
    "blue": (26, 62, 114),
    "yellow": (110, 86, 18),
    "black": (54, 60, 72),
    "red": (114, 34, 34),
}

# Screen coordinates (x, y) inside the map area (y: 78..485, x: 24..936)
CITY_POS = {
    # Blue (North America & Europe)
    "atl": (175, 225),
    "nyc": (285, 175),
    "lon": (435, 145),
    "mad": (420, 225),
    "par": (505, 182),
    # Yellow (Latin America & Sub-Saharan Africa)
    "mia": (225, 305),
    "bog": (260, 385),
    "lim": (185, 445),
    "lag": (465, 345),
    "kin": (515, 425),
    # Black (Middle East & South Asia)
    "ist": (585, 198),
    "cai": (575, 285),
    "riy": (645, 315),
    "mum": (700, 330),
    "del": (705, 235),
    # Red (East Asia & Pacific)
    "bkk": (768, 308),
    "seo": (818, 192),
    "tok": (890, 218),
    "man": (842, 355),
    "syd": (880, 445),
}


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[int, int],
    p2: tuple[int, int],
    fill: tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
    steps = int(dist / (dash * 1.8))
    for i in range(max(1, steps)):
        t0 = i / max(1, steps)
        t1 = min(1.0, (i + 0.55) / max(1, steps))
        draw.line(
            [
                (x1 + dx * t0, y1 + dy * t0),
                (x1 + dx * t1, y1 + dy * t1),
            ],
            fill=fill,
            width=width,
        )


def render_board(state: dict) -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), (13, 21, 34))
    draw = ImageDraw.Draw(img)

    f_title = sans(15, bold=True)
    f_med = sans(13, bold=True)
    f_sm = sans(11)
    f_xs = sans(10, bold=True)
    f_mono = typeface("DejaVuSansMono.ttf", 11)

    # --- Top HUD bar ---
    draw.rectangle([0, 0, WIDTH, 68], fill=(19, 30, 48))
    draw.line([(0, 68), (WIDTH, 68)], fill=(45, 66, 96), width=2)

    active = state["active_role"]
    act_col = (56, 214, 188) if active == "medic" else (246, 198, 72)
    draw.rounded_rectangle(
        [12, 10, 224, 58], radius=8, fill=(28, 44, 68), outline=act_col, width=2
    )
    draw.text(
        (22, 15),
        f"{active.upper()} TURN",
        fill=act_col,
        font=f_title,
    )
    draw.text(
        (22, 36),
        f"Actions left: {state['actions_left']}/4  |  Step {state['steps']}/{state['limit']}",
        fill=(218, 228, 240),
        font=f_sm,
    )

    # Outbreaks & Deck status
    draw.rounded_rectangle(
        [236, 10, 466, 58], radius=8, fill=(25, 38, 58), outline=(56, 78, 110)
    )
    ob = state["outbreaks"]
    ob_max = state["max_outbreaks"]
    draw.text(
        (246, 14),
        f"OUTBREAKS {ob}/{ob_max}",
        fill=(248, 118, 108) if ob >= ob_max - 2 else (225, 232, 240),
        font=f_xs,
    )
    for i in range(ob_max):
        cx = 250 + i * 20
        filled = i < ob
        draw.ellipse(
            [cx, 33, cx + 14, 47],
            fill=(232, 68, 62) if filled else (36, 50, 72),
            outline=(245, 130, 120) if filled else (74, 96, 128),
        )
    draw.text(
        (356, 15),
        f"RATE: {state['infection_rate']}/turn",
        fill=(238, 192, 92),
        font=f_xs,
    )
    draw.text(
        (356, 35),
        f"DECK: {state['player_deck_left']} cards",
        fill=(176, 206, 236),
        font=f_sm,
    )

    # 4 Disease cure & cube supply badges
    bx = 478
    for color in ("blue", "yellow", "black", "red"):
        cured = state["cured"][color]
        supply = state["supply"][color]
        rgb = COLOR_RGB[color]
        bg = COLOR_DARK[color] if cured else (24, 36, 54)
        outline = (92, 236, 148) if cured else rgb
        draw.rounded_rectangle(
            [bx, 10, bx + 112, 58], radius=8, fill=bg, outline=outline, width=2
        )
        draw.ellipse([bx + 8, 16, bx + 20, 28], fill=rgb)
        draw.text((bx + 25, 14), color.upper(), fill=(240, 244, 248), font=f_xs)
        status_txt = "CURED" if cured else f"cubes:{supply}"
        status_col = (
            (118, 248, 168)
            if cured
            else ((248, 108, 98) if supply <= 4 else (200, 214, 228))
        )
        draw.text((bx + 10, 34), status_txt, fill=status_col, font=f_sm)
        bx += 118

    # --- Map background & subtle ocean grid ---
    map_top, map_bot = 74, 488
    draw.rectangle(
        [12, map_top, WIDTH - 12, map_bot], fill=(15, 25, 42), outline=(38, 56, 84)
    )
    for gx in range(80, WIDTH - 20, 80):
        draw.line([(gx, map_top + 1), (gx, map_bot - 1)], fill=(21, 34, 54), width=1)
    for gy in range(map_top + 60, map_bot, 60):
        draw.line([(13, gy), (WIDTH - 13, gy)], fill=(21, 34, 54), width=1)

    # Subtle continent blobs so geography reads immediately
    continents = [
        [(110, 145), (320, 130), (310, 275), (210, 330), (125, 260)],  # North America
        [(170, 340), (305, 345), (290, 470), (160, 470)],  # South America
        [(390, 115), (560, 115), (555, 245), (395, 245)],  # Europe
        [(430, 265), (610, 265), (585, 465), (445, 455)],  # Africa
        [(575, 160), (915, 155), (905, 375), (615, 365)],  # Asia
        [(820, 405), (925, 405), (925, 475), (820, 475)],  # Australia
    ]
    for poly in continents:
        draw.polygon(poly, fill=(21, 35, 56))

    # --- Flight / road edges ---
    trans_pacific = {("tok", "nyc"), ("nyc", "tok"), ("lim", "syd"), ("syd", "lim")}
    drawn_edges = set()
    for a, nbrs in state["adj"].items():
        for b in nbrs:
            key = tuple(sorted((a, b)))
            if key in drawn_edges:
                continue
            drawn_edges.add(key)
            p1, p2 = CITY_POS[a], CITY_POS[b]
            if key in trans_pacific:
                # Draw short dashed edge to left/right borders to show wrap-around flight
                left_pt, right_pt = (p1, p2) if p1[0] < p2[0] else (p2, p1)
                _draw_dashed_line(
                    draw, left_pt, (18, left_pt[1]), (92, 138, 192), width=2
                )
                _draw_dashed_line(
                    draw, right_pt, (WIDTH - 18, right_pt[1]), (92, 138, 192), width=2
                )
                draw.text(
                    (22, left_pt[1] - 14),
                    f"->{b.upper() if p1 == left_pt else a.upper()}",
                    fill=(120, 168, 218),
                    font=f_xs,
                )
                draw.text(
                    (WIDTH - 66, right_pt[1] - 14),
                    f"->{a.upper() if p1 == left_pt else b.upper()}",
                    fill=(120, 168, 218),
                    font=f_xs,
                )
            else:
                draw.line([p1, p2], fill=(56, 84, 122), width=2)

    # --- City nodes ---
    stations = set(state["stations"])
    for code, meta in state["cities"].items():
        cx, cy = CITY_POS[code]
        rgb = COLOR_RGB[meta["color"]]
        cubes = state["cubes"][code]
        max_c = max(cubes.values()) if cubes else 0

        # Outbreak danger halo when any color has 3 cubes
        if max_c >= 3:
            draw.ellipse(
                [cx - 23, cy - 23, cx + 23, cy + 23], outline=(248, 72, 64), width=3
            )

        # Node circle
        draw.ellipse(
            [cx - 15, cy - 15, cx + 15, cy + 15],
            fill=(22, 34, 52),
            outline=rgb,
            width=3,
        )
        draw.text((cx - 11, cy - 6), code.upper(), fill=(242, 246, 252), font=f_xs)

        # Research Station badge (white lab square bottom-right, clear of M/S pawns)
        if code in stations:
            draw.rectangle(
                [cx + 10, cy + 2, cx + 22, cy + 14],
                fill=(244, 248, 252),
                outline=(40, 180, 130),
                width=2,
            )
            draw.text((cx + 13, cy + 2), "R", fill=(20, 40, 60), font=f_xs)

        # Disease cubes drawn as colored squares just below the city node
        cube_list = []
        for col in ("blue", "yellow", "black", "red"):
            for _ in range(cubes.get(col, 0)):
                cube_list.append(col)
        if cube_list:
            total_w = len(cube_list) * 11 - 2
            sx = cx - total_w // 2
            sy = cy + 18
            for col in cube_list:
                draw.rectangle(
                    [sx, sy, sx + 9, sy + 9],
                    fill=COLOR_RGB[col],
                    outline=(250, 250, 250) if max_c >= 3 else (15, 22, 34),
                    width=1,
                )
                sx += 11

    # --- Specialist pawns (Medic = M, Scientist = S) ---
    m_city = state["pos"]["medic"]
    s_city = state["pos"]["scientist"]
    for role, city, label, col, offset in (
        ("medic", m_city, "M", (56, 214, 188), (-20, -24)),
        ("scientist", s_city, "S", (246, 198, 72), (8, -24)),
    ):
        cx, cy = CITY_POS[city]
        px, py = cx + offset[0], cy + offset[1]
        is_active = role == active
        draw.ellipse(
            [px, py, px + 18, py + 18],
            fill=col,
            outline=(255, 255, 255) if is_active else (18, 28, 44),
            width=3 if is_active else 1,
        )
        draw.text((px + 5, py + 3), label, fill=(14, 22, 34), font=f_xs)

    # --- Bottom panel: Hands & Event / Discard ---
    panel_y = 496
    draw.rectangle(
        [12, panel_y, WIDTH - 12, HEIGHT - 10], fill=(19, 30, 48), outline=(45, 66, 96)
    )

    def draw_hand(x0: int, role: str, title: str, accent: tuple[int, int, int]) -> None:
        is_act = role == active
        draw.rounded_rectangle(
            [x0, panel_y + 8, x0 + 300, HEIGHT - 18],
            radius=8,
            fill=(24, 38, 58),
            outline=accent if is_act else (48, 68, 96),
            width=2 if is_act else 1,
        )
        city_code = state["pos"][role].upper()
        cure_need = 3 if role == "medic" else 2
        draw.text(
            (x0 + 10, panel_y + 14),
            f"{title} @ {city_code} (cure={cure_need})",
            fill=accent,
            font=f_med,
        )
        hand = state["hands"][role]
        if not hand:
            draw.text(
                (x0 + 10, panel_y + 42),
                "(no city cards)",
                fill=(138, 154, 174),
                font=f_sm,
            )
            return
        cx, cy = x0 + 10, panel_y + 38
        for card in hand:
            col = state["cities"][card]["color"]
            rgb = COLOR_RGB[col]
            draw.rounded_rectangle(
                [cx, cy, cx + 44, cy + 24],
                radius=5,
                fill=COLOR_DARK[col],
                outline=rgb,
                width=2,
            )
            draw.text((cx + 8, cy + 5), card.upper(), fill=(246, 248, 252), font=f_xs)
            cx += 49
            if cx + 44 > x0 + 294:
                cx = x0 + 10
                cy += 30

    draw_hand(20, "medic", "MEDIC [M]", (56, 214, 188))
    draw_hand(330, "scientist", "SCIENTIST [S]", (246, 198, 72))

    # Right info box: Infection discard pile + Last note
    ix = 640
    draw.rounded_rectangle(
        [ix, panel_y + 8, WIDTH - 20, HEIGHT - 18],
        radius=8,
        fill=(24, 38, 58),
        outline=(56, 78, 110),
    )
    draw.text(
        (ix + 10, panel_y + 14),
        "INFECTION DISCARD (HOT)",
        fill=(244, 142, 116),
        font=f_xs,
    )
    disc = [c.upper() for c in state["infection_discard"][-8:]]
    disc_txt = ", ".join(disc) if disc else "(none)"
    draw.text((ix + 10, panel_y + 32), disc_txt[:42], fill=(216, 226, 238), font=f_mono)

    draw.text((ix + 10, panel_y + 58), "LAST EVENT:", fill=(148, 182, 216), font=f_xs)
    note = state["last_note"]
    line1 = note[:42]
    line2 = note[42:84]
    draw.text((ix + 10, panel_y + 74), line1, fill=(232, 238, 246), font=f_sm)
    if line2:
        draw.text((ix + 10, panel_y + 92), line2, fill=(200, 212, 228), font=f_sm)

    return np.asarray(img, dtype=np.uint8)
