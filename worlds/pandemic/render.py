"""Strategic 48-city world-map renderer for Whim/Pandemic-v0."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface

WIDTH, HEIGHT = 1120, 740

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

ROLE_STYLE = {
    "medic": ("M", (56, 214, 188), (-20, -22)),
    "scientist": ("S", (246, 198, 72), (0, -26)),
    "researcher": ("R", (196, 134, 248), (10, -22)),
}

# Screen coordinates (x, y) inside the map area (y: 78..552, x: 24..1096)
CITY_POS = {
    # Blue (12) - North America & Europe
    "sfo": (88, 222),
    "chi": (162, 190),
    "atl": (196, 246),
    "mtl": (244, 174),
    "nyc": (298, 196),
    "was": (270, 248),
    "lon": (440, 158),
    "mad": (428, 232),
    "par": (494, 194),
    "ess": (526, 144),
    "mil": (558, 198),
    "led": (614, 128),
    # Yellow (12) - Latin America & Sub-Saharan Africa
    "lax": (108, 288),
    "mex": (176, 314),
    "mia": (254, 304),
    "bog": (248, 376),
    "lim": (214, 444),
    "scl": (236, 514),
    "bue": (326, 502),
    "sao": (360, 438),
    "lag": (492, 368),
    "kin": (542, 424),
    "jnb": (584, 496),
    "krt": (608, 356),
    # Black (12) - Middle East & South Asia
    "alg": (506, 274),
    "ist": (588, 234),
    "mow": (668, 170),
    "cai": (586, 296),
    "bgd": (654, 266),
    "thr": (718, 218),
    "riy": (668, 336),
    "khi": (740, 296),
    "del": (792, 248),
    "mum": (758, 358),
    "maa": (814, 384),
    "ccu": (856, 282),
    # Red (12) - East Asia & Pacific
    "pek": (894, 174),
    "seo": (962, 168),
    "sha": (918, 234),
    "tok": (1036, 198),
    "osa": (1026, 256),
    "tpe": (972, 292),
    "hkg": (922, 308),
    "bkk": (868, 344),
    "sgn": (916, 388),
    "jkt": (864, 448),
    "man": (994, 376),
    "syd": (1034, 498),
}

TRANS_PACIFIC = {
    ("sfo", "tok"),
    ("tok", "sfo"),
    ("sfo", "man"),
    ("man", "sfo"),
    ("lax", "syd"),
    ("syd", "lax"),
}


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[int, int],
    p2: tuple[int, int],
    fill: tuple[int, int, int],
    width: int = 2,
    dash: int = 7,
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
    f_med = sans(12, bold=True)
    f_sm = sans(11)
    f_xs = sans(9, bold=True)
    f_mono = typeface("DejaVuSansMono.ttf", 10)

    # --- Top HUD bar ---
    draw.rectangle([0, 0, WIDTH, 68], fill=(19, 30, 48))
    draw.line([(0, 68), (WIDTH, 68)], fill=(45, 66, 96), width=2)

    active = state["active_role"]
    _, act_col, _ = ROLE_STYLE[active]
    draw.rounded_rectangle(
        [12, 10, 246, 58], radius=8, fill=(28, 44, 68), outline=act_col, width=2
    )
    draw.text((22, 14), f"{active.upper()} TURN", fill=act_col, font=f_title)
    draw.text(
        (22, 36),
        f"Actions: {state['actions_left']}/4  |  Step {state['steps']}/{state['limit']}",
        fill=(218, 228, 240),
        font=f_sm,
    )

    # Outbreaks (0..8), Infection Rate, Player Deck
    draw.rounded_rectangle(
        [256, 10, 584, 58], radius=8, fill=(25, 38, 58), outline=(56, 78, 110)
    )
    ob = state["outbreaks"]
    ob_max = state["max_outbreaks"]
    draw.text(
        (266, 14),
        f"OUTBREAKS {ob}/{ob_max}",
        fill=(248, 118, 108) if ob >= ob_max - 2 else (225, 232, 240),
        font=f_xs,
    )
    for i in range(ob_max):
        cx = 266 + i * 17
        filled = i < ob
        draw.ellipse(
            [cx, 33, cx + 12, 45],
            fill=(232, 68, 62) if filled else (36, 50, 72),
            outline=(245, 130, 120) if filled else (74, 96, 128),
        )
    draw.text(
        (414, 14),
        f"INFECT RATE: {state['infection_rate']}/turn",
        fill=(238, 192, 92),
        font=f_xs,
    )
    draw.text(
        (414, 34),
        f"PLAYER DECK: {state['player_deck_left']} cards",
        fill=(176, 206, 236),
        font=f_sm,
    )

    # 4 Disease cure & cube supply badges
    bx = 596
    for color in ("blue", "yellow", "black", "red"):
        cured = state["cured"][color]
        supply = state["supply"][color]
        rgb = COLOR_RGB[color]
        bg = COLOR_DARK[color] if cured else (24, 36, 54)
        outline = (92, 236, 148) if cured else rgb
        draw.rounded_rectangle(
            [bx, 10, bx + 122, 58], radius=8, fill=bg, outline=outline, width=2
        )
        draw.ellipse([bx + 8, 16, bx + 20, 28], fill=rgb)
        draw.text((bx + 25, 14), color.upper(), fill=(240, 244, 248), font=f_xs)
        status_txt = "CURED" if cured else f"cubes: {supply}"
        status_col = (
            (118, 248, 168)
            if cured
            else ((248, 108, 98) if supply <= 6 else (200, 214, 228))
        )
        draw.text((bx + 10, 34), status_txt, fill=status_col, font=f_sm)
        bx += 129

    # --- Map background & subtle ocean grid ---
    map_top, map_bot = 74, 554
    draw.rectangle(
        [12, map_top, WIDTH - 12, map_bot], fill=(15, 25, 42), outline=(38, 56, 84)
    )
    for gx in range(90, WIDTH - 20, 90):
        draw.line([(gx, map_top + 1), (gx, map_bot - 1)], fill=(21, 34, 54), width=1)
    for gy in range(map_top + 65, map_bot, 65):
        draw.line([(13, gy), (WIDTH - 13, gy)], fill=(21, 34, 54), width=1)

    # Subtle continent polygons
    continents = [
        [(62, 165), (326, 148), (305, 326), (170, 340), (76, 285)],  # North America
        [(196, 354), (382, 396), (344, 535), (210, 535)],  # South America
        [(406, 110), (636, 110), (620, 252), (408, 252)],  # Europe
        [(465, 265), (636, 275), (618, 520), (476, 460)],  # Africa
        [(626, 146), (1055, 148), (1035, 420), (638, 395)],  # Asia
        [(975, 456), (1085, 456), (1085, 535), (975, 535)],  # Australia
    ]
    for poly in continents:
        draw.polygon(poly, fill=(21, 35, 56))

    # --- Flight / road edges ---
    drawn_edges = set()
    for a, nbrs in state["adj"].items():
        for b in nbrs:
            key = tuple(sorted((a, b)))
            if key in drawn_edges:
                continue
            drawn_edges.add(key)
            p1, p2 = CITY_POS[a], CITY_POS[b]
            if key in TRANS_PACIFIC:
                left_pt, right_pt = (p1, p2) if p1[0] < p2[0] else (p2, p1)
                left_dy = -16 if key == ("sfo", "tok") else (4 if key == ("man", "sfo") else -13)
                _draw_dashed_line(
                    draw, left_pt, (18, left_pt[1] + (left_dy if key in {("sfo", "tok"), ("man", "sfo")} else 0)), (92, 138, 192), width=2
                )
                _draw_dashed_line(
                    draw, right_pt, (WIDTH - 18, right_pt[1]), (92, 138, 192), width=2
                )
                draw.text(
                    (20, left_pt[1] + left_dy),
                    f"->{b.upper() if p1 == left_pt else a.upper()}",
                    fill=(120, 168, 218),
                    font=f_xs,
                )
                draw.text(
                    (WIDTH - 58, right_pt[1] - 13),
                    f"->{a.upper() if p1 == left_pt else b.upper()}",
                    fill=(120, 168, 218),
                    font=f_xs,
                )
            else:
                draw.line([p1, p2], fill=(50, 76, 112), width=2)

    # --- City nodes (48) ---
    stations = set(state["stations"])
    for code, meta in state["cities"].items():
        cx, cy = CITY_POS[code]
        rgb = COLOR_RGB[meta["color"]]
        cubes = state["cubes"][code]
        max_c = max(cubes.values()) if cubes else 0

        if max_c >= 3:
            draw.ellipse(
                [cx - 20, cy - 20, cx + 20, cy + 20], outline=(248, 72, 64), width=3
            )

        draw.ellipse(
            [cx - 13, cy - 13, cx + 13, cy + 13],
            fill=(22, 34, 52),
            outline=rgb,
            width=3,
        )
        draw.text((cx - 10, cy - 5), code.upper(), fill=(242, 246, 252), font=f_xs)

        if code in stations:
            draw.rectangle(
                [cx + 8, cy + 2, cx + 19, cy + 13],
                fill=(244, 248, 252),
                outline=(40, 180, 130),
                width=2,
            )
            draw.text((cx + 11, cy + 2), "R", fill=(20, 40, 60), font=f_xs)

        cube_list = []
        for col in ("blue", "yellow", "black", "red"):
            for _ in range(cubes.get(col, 0)):
                cube_list.append(col)
        if cube_list:
            total_w = len(cube_list) * 9 - 2
            sx = cx - total_w // 2
            sy = cy + 15
            for col in cube_list:
                draw.rectangle(
                    [sx, sy, sx + 7, sy + 7],
                    fill=COLOR_RGB[col],
                    outline=(250, 250, 250) if max_c >= 3 else (15, 22, 34),
                    width=1,
                )
                sx += 9

    # --- Specialist pawns (Medic=M, Scientist=S, Researcher=R) ---
    for role, (label, col, offset) in ROLE_STYLE.items():
        city = state["pos"][role]
        cx, cy = CITY_POS[city]
        px, py = cx + offset[0], cy + offset[1]
        is_active = role == active
        draw.ellipse(
            [px, py, px + 16, py + 16],
            fill=col,
            outline=(255, 255, 255) if is_active else (18, 28, 44),
            width=3 if is_active else 1,
        )
        draw.text((px + 4, py + 2), label, fill=(14, 22, 34), font=f_xs)

    # --- Bottom panel: 3 Specialist Hands + Discard/Event ---
    panel_y = 562
    draw.rectangle(
        [12, panel_y, WIDTH - 12, HEIGHT - 10], fill=(19, 30, 48), outline=(45, 66, 96)
    )

    def draw_hand(x0: int, w: int, role: str, title: str, cure_need: int) -> None:
        _, accent, _ = ROLE_STYLE[role]
        is_act = role == active
        draw.rounded_rectangle(
            [x0, panel_y + 8, x0 + w, HEIGHT - 18],
            radius=8,
            fill=(24, 38, 58),
            outline=accent if is_act else (48, 68, 96),
            width=2 if is_act else 1,
        )
        city_code = state["pos"][role].upper()
        draw.text(
            (x0 + 8, panel_y + 13),
            f"{title} @ {city_code} (cure={cure_need})",
            fill=accent,
            font=f_med,
        )
        hand = state["hands"][role]
        if not hand:
            draw.text(
                (x0 + 8, panel_y + 38),
                "(no cards)",
                fill=(138, 154, 174),
                font=f_sm,
            )
            return
        cx, cy = x0 + 8, panel_y + 36
        for card in hand:
            col = state["cities"][card]["color"]
            rgb = COLOR_RGB[col]
            draw.rounded_rectangle(
                [cx, cy, cx + 40, cy + 22],
                radius=4,
                fill=COLOR_DARK[col],
                outline=rgb,
                width=2,
            )
            draw.text((cx + 7, cy + 5), card.upper(), fill=(246, 248, 252), font=f_xs)
            cx += 44
            if cx + 40 > x0 + w - 4:
                cx = x0 + 8
                cy += 27

    draw_hand(20, 260, "medic", "MEDIC [M]", 4)
    draw_hand(288, 260, "scientist", "SCIENTIST [S]", 3)
    draw_hand(556, 260, "researcher", "RESEARCHER [R]", 4)

    # Right info box: Infection discard + Last note
    ix = 824
    draw.rounded_rectangle(
        [ix, panel_y + 8, WIDTH - 20, HEIGHT - 18],
        radius=8,
        fill=(24, 38, 58),
        outline=(56, 78, 110),
    )
    draw.text(
        (ix + 10, panel_y + 13),
        "INFECTION DISCARD (HOT)",
        fill=(244, 142, 116),
        font=f_xs,
    )
    disc = [c.upper() for c in state["infection_discard"][-12:]]
    disc_txt = ", ".join(disc) if disc else "(none)"
    draw.text((ix + 10, panel_y + 30), disc_txt[:36], fill=(216, 226, 238), font=f_mono)
    if len(disc_txt) > 36:
        draw.text(
            (ix + 10, panel_y + 44), disc_txt[36:72], fill=(196, 210, 226), font=f_mono
        )

    draw.text((ix + 10, panel_y + 66), "LAST EVENT:", fill=(148, 182, 216), font=f_xs)
    note = state["last_note"]
    for idx, start in enumerate((0, 38, 76, 114)):
        chunk = note[start : start + 38]
        if chunk:
            draw.text(
                (ix + 10, panel_y + 82 + idx * 16),
                chunk,
                fill=(232, 238, 246) if idx == 0 else (196, 210, 226),
                font=f_sm,
            )

    return np.asarray(img, dtype=np.uint8)
