"""Visual-only kitchen renderer for Whim/CottageBowl-v0 (no numeric temp/doneness gauges)."""

from __future__ import annotations

from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface

WIDTH, HEIGHT = 860, 560

BG = (247, 244, 238)
PANEL = (255, 253, 249)
BORDER = (205, 198, 186)
ACTIVE_BORDER = (212, 122, 34)
INK = (34, 31, 28)
MUTED = (112, 106, 98)

FLAME_COLORS = {
    "off": (182, 178, 172),
    "low": (244, 182, 72),
    "med": (236, 118, 36),
    "high": (215, 52, 36),
}

ITEM_COLORS_RAW = {
    "jammy egg": (248, 236, 176),
    "spiced peaches": (248, 196, 148),
    "cherry tomatoes": (238, 118, 104),
    "smoky bacon": (222, 144, 134),
    "garlic mushrooms": (208, 192, 174),
    "avocado": (118, 174, 72),
    "blueberries": (66, 86, 158),
    "chives": (68, 148, 62),
    "cucumber": (122, 192, 102),
    "chili crisp": (188, 42, 26),
    "hot honey": (228, 152, 26),
    "everything seasoning": (78, 70, 62),
    "toasted walnuts": (136, 94, 54),
}

ITEM_COLORS_SEARED = {
    "jammy egg": (244, 194, 72),
    "spiced peaches": (224, 132, 46),
    "cherry tomatoes": (196, 54, 38),
    "smoky bacon": (158, 64, 42),
    "garlic mushrooms": (136, 96, 62),
}


def _draw_wave(
    draw: ImageDraw.ImageDraw,
    x: int,
    y0: int,
    height: int,
    amp: int,
    color: tuple[int, int, int],
    width: int,
) -> None:
    pts = []
    steps = 8
    for i in range(steps + 1):
        t = i / steps
        yy = int(y0 - t * height)
        xx = x + (amp if i % 2 == 0 else -amp)
        pts.append((xx, yy))
    draw.line(pts, fill=color, width=width)


def _draw_bowl(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    idx: int,
    recipe: dict,
    bowl: dict,
    is_active: bool,
    f_head,
    f_small,
) -> None:
    x0, y0, x1, _ = box
    outline = ACTIVE_BORDER if is_active else BORDER
    width = 3 if is_active else 1
    draw.rounded_rectangle(box, radius=10, fill=PANEL, outline=outline, width=width)

    badge = f"BOWL #{idx + 1}" + ("  [ACTIVE]" if is_active else "")
    draw.text(
        (x0 + 14, y0 + 10),
        badge,
        fill=ACTIVE_BORDER if is_active else INK,
        font=f_head,
    )
    draw.text((x0 + 14, y0 + 28), recipe["name"], fill=MUTED, font=f_small)

    cx, cy = (x0 + x1) // 2, y0 + 150
    # Outer ceramic rim
    draw.ellipse(
        (cx - 92, cy - 92, cx + 92, cy + 92),
        fill=(230, 224, 214),
        outline=(168, 158, 144),
        width=4,
    )
    draw.ellipse(
        (cx - 78, cy - 78, cx + 78, cy + 78),
        fill=(248, 245, 240),
        outline=(210, 202, 190),
        width=2,
    )

    if bowl["base"]:
        if bowl["curdled"]:
            curd_col = (204, 200, 176)
        elif bowl["base"] == "creamy":
            curd_col = (255, 250, 234)
        else:
            curd_col = (246, 248, 250)
        draw.ellipse(
            (cx - 72, cy - 72, cx + 72, cy + 72),
            fill=curd_col,
            outline=(226, 220, 206),
            width=2,
        )
        # Curd texture dots (split grainy clumps if curdled)
        dot_col = (176, 170, 144) if bowl["curdled"] else (242, 238, 224)
        for dx, dy in [
            (-36, -22),
            (-12, -38),
            (20, -32),
            (38, -6),
            (-30, 16),
            (0, 26),
            (28, 30),
            (-12, -4),
            (12, 8),
        ]:
            r = 6 if bowl["curdled"] else 8
            draw.ellipse(
                (cx + dx - r, cy + dy - r + 1, cx + dx + r, cy + dy + r - 1),
                fill=dot_col,
            )

        if bowl["base_watery"]:
            # Visual-only shimmering pale-yellow whey puddle (no text spoiler!)
            draw.arc(
                (cx - 69, cy - 69, cx + 69, cy + 69),
                12,
                168,
                fill=(226, 218, 134),
                width=11,
            )
            draw.arc(
                (cx - 61, cy - 61, cx + 61, cy + 61),
                24,
                156,
                fill=(244, 240, 186),
                width=4,
            )

    if bowl["plated_pan"]:
        pcol = ITEM_COLORS_SEARED.get(bowl["plated_pan"], (190, 118, 60))
        if bowl["plated_pan_burnt"]:
            pcol = (38, 30, 26)
        draw.ellipse(
            (cx - 48, cy - 32, cx + 10, cy + 24),
            fill=pcol,
            outline=(252, 244, 228),
            width=2,
        )
        # Sear stripes if nicely seared
        if not bowl["plated_pan_burnt"]:
            for sy in (-16, -4, 8):
                draw.line(
                    (cx - 36, cy + sy, cx - 2, cy + sy - 4), fill=(92, 54, 28), width=2
                )

    if bowl["plated_fresh"]:
        fcol = ITEM_COLORS_RAW.get(recipe["fresh"], (104, 164, 72))
        for dx, dy in [(12, -38), (32, -14), (20, 14)]:
            draw.ellipse(
                (cx + dx - 14, cy + dy - 10, cx + dx + 14, cy + dy + 10),
                fill=fcol,
                outline=(255, 255, 255),
                width=1,
            )

    if bowl["plated_finish"]:
        dcol = ITEM_COLORS_RAW.get(recipe["finish"], (188, 52, 34))
        for dx, dy in [(-20, -14), (0, -2), (20, 10), (-8, 18), (14, -20)]:
            draw.ellipse(
                (cx + dx - 5, cy + dy - 5, cx + dx + 5, cy + dy + 5), fill=dcol
            )

    # Compact status footer under bowl
    prep_txt = "prepped" if bowl["fresh_prepped"] else "whole"
    draw.text(
        (x0 + 14, y0 + 256),
        f"Fresh ({recipe['fresh']}): {prep_txt}",
        fill=MUTED,
        font=f_small,
    )
    layers = bowl["layers"]
    layer_str = " -> ".join(layers) if layers else "(empty)"
    if len(layer_str) > 38:
        layer_str = layer_str[:35] + "..."
    draw.text((x0 + 14, y0 + 274), f"Layers: {layer_str}", fill=MUTED, font=f_small)


def render_kitchen(state: dict) -> Image.Image:
    """Draw the 2-bowl ticket, visual-only skillet (steam/browning cues), and both bowls."""
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)

    f_title = sans(15, bold=True)
    f_head = sans(13, bold=True)
    f_body = sans(12)
    f_small = sans(11)
    f_mono = typeface("DejaVuSansMono.ttf", 12)

    recipes = state["recipes"]
    bowls = state["bowls"]

    # Top 2-bowl order ticket (no numeric temp/doneness or whey hints!)
    draw.rounded_rectangle(
        (16, 12, WIDTH - 16, 118),
        radius=10,
        fill=(255, 250, 232),
        outline=(214, 194, 134),
        width=2,
    )
    draw.text((28, 20), "KITCHEN TICKET (2 BOWLS)", fill=INK, font=f_title)
    draw.text(
        (WIDTH - 122, 20),
        f"Step {state['steps']}/{state['limit']}",
        fill=INK,
        font=f_mono,
    )

    for idx in (0, 1):
        r = recipes[idx]
        ox = 28 if idx == 0 else 442
        base_label = "Creamy" if r["base"] == "creamy" else "Lean"
        draw.text((ox, 44), f"#{idx + 1}: {r['name']}", fill=INK, font=f_head)
        draw.text(
            (ox, 63),
            f"Base: {base_label} | Skillet: {r['skillet_target']} ({r['sear_style']})",
            fill=INK,
            font=f_body,
        )
        draw.text(
            (ox, 82),
            f"Fresh: {r['fresh']} | Finish LAST: {r['finish']}",
            fill=MUTED,
            font=f_small,
        )
    draw.line((428, 44, 428, 108), fill=(218, 202, 152), width=1)

    # Left panel: Visual-only Stovetop Skillet
    px0, py0, px1, py1 = 16, 130, 286, 488
    draw.rounded_rectangle((px0, py0, px1, py1), radius=10, fill=PANEL, outline=BORDER)
    draw.text((px0 + 14, py0 + 10), "STOVETOP SKILLET", fill=INK, font=f_head)

    burner = state["burner"]
    flame_col = FLAME_COLORS[burner]
    pan_item = state["pan_item"]
    pan_for = state["pan_for_bowl"]
    doneness = state["pan_doneness"]
    temp = state["pan_temp"]
    pan_recipe = recipes[pan_for] if pan_for is not None else recipes[0]

    cx, cy = (px0 + px1) // 2, py0 + 168

    # Visual steam / heat waves above the pan (ONLY cue for pan temperature!)
    if temp > pan_recipe["curdle_temp"]:
        # Scalding: 4 jagged red-orange heat waves + sizzle sparks
        for dx in (-42, -14, 14, 42):
            _draw_wave(draw, cx + dx, cy - 68, 56, 7, (224, 62, 34), width=3)
        for sx, sy in [(-56, -78), (58, -72), (0, -104), (-28, -96), (32, -92)]:
            draw.ellipse(
                (cx + sx - 3, cy + sy - 3, cx + sx + 3, cy + sy + 3),
                fill=(244, 148, 32),
            )
    elif temp > pan_recipe["temp_max"]:
        # Borderline hot: 3 brisk pale-amber waves
        for dx in (-30, 0, 30):
            _draw_wave(draw, cx + dx, cy - 68, 46, 6, (224, 152, 54), width=3)
    elif temp >= pan_recipe["temp_min"]:
        # Warm & safe to plate: 2 gentle soft white-gray steam wisps
        for dx in (-20, 20):
            _draw_wave(draw, cx + dx, cy - 68, 38, 4, (176, 186, 198), width=2)

    # Burner ring (glows hot red-orange if scalding even after burner turns off)
    ring_col = (232, 76, 42) if temp > pan_recipe["curdle_temp"] else flame_col
    draw.ellipse((cx - 80, cy - 80, cx + 80, cy + 80), outline=ring_col, width=6)
    # Skillet handle & body
    draw.rectangle((cx + 64, cy - 9, cx + 112, cy + 9), fill=(58, 56, 54))
    draw.ellipse(
        (cx - 70, cy - 70, cx + 70, cy + 70),
        fill=(48, 48, 52),
        outline=(212, 96, 58) if temp > pan_recipe["curdle_temp"] else (88, 86, 84),
        width=3,
    )

    if pan_item:
        if doneness >= pan_recipe["burn_at"]:
            # Burnt: charred black + gray smoke puffs
            fill_col = (34, 28, 24)
            draw.ellipse(
                (cx - 42, cy - 34, cx + 42, cy + 34),
                fill=fill_col,
                outline=(88, 76, 70),
                width=2,
            )
            for sx, sy in [(-24, -46), (0, -56), (22, -44)]:
                draw.ellipse(
                    (cx + sx - 12, cy + sy - 10, cx + sx + 12, cy + sy + 10),
                    fill=(120, 116, 114),
                )
        elif doneness >= pan_recipe["doneness_min"]:
            # Nicely seared: rich golden-brown crust + crisp sear stripes
            fill_col = ITEM_COLORS_SEARED.get(pan_item, (196, 124, 54))
            draw.ellipse(
                (cx - 42, cy - 34, cx + 42, cy + 34),
                fill=fill_col,
                outline=(255, 236, 194),
                width=2,
            )
            for sy in (-16, -2, 12):
                draw.line(
                    (cx - 28, cy + sy, cx + 26, cy + sy - 6), fill=(92, 52, 24), width=3
                )
        else:
            # Raw / underdone: pale tint (slightly deeper as it approaches sear)
            raw_col = ITEM_COLORS_RAW.get(pan_item, (226, 206, 174))
            if doneness >= 2:
                raw_col = tuple(max(0, c - 18) for c in raw_col)
            draw.ellipse(
                (cx - 42, cy - 34, cx + 42, cy + 34),
                fill=raw_col,
                outline=(245, 242, 234),
                width=2,
            )
        draw.text((cx - 48, cy + 44), pan_item[:16], fill=(235, 232, 226), font=f_small)
    else:
        draw.text((cx - 38, cy - 7), "(empty pan)", fill=(165, 162, 158), font=f_small)

    draw.text(
        (px0 + 16, py0 + 264),
        f"Burner: {burner.upper()}",
        fill=flame_col if burner != "off" else MUTED,
        font=f_head,
    )
    draw.text(
        (px0 + 16, py0 + 290),
        "Visual cues only:",
        fill=INK,
        font=f_small,
    )
    draw.text(
        (px0 + 16, py0 + 306),
        "- Soft steam = warm/safe",
        fill=MUTED,
        font=f_small,
    )
    draw.text(
        (px0 + 16, py0 + 322),
        "- Red waves/sparks = scalding",
        fill=MUTED,
        font=f_small,
    )
    draw.text(
        (px0 + 16, py0 + 338),
        "- Sear stripes = done; smoke = burnt",
        fill=MUTED,
        font=f_small,
    )

    # Center & Right panels: Bowl #1 and Bowl #2
    _draw_bowl(
        draw,
        (298, 130, 566, 488),
        0,
        recipes[0],
        bowls[0],
        state["active_bowl"] == 0,
        f_head,
        f_small,
    )
    _draw_bowl(
        draw,
        (576, 130, WIDTH - 16, 488),
        1,
        recipes[1],
        bowls[1],
        state["active_bowl"] == 1,
        f_head,
        f_small,
    )

    # Bottom status bar
    draw.rounded_rectangle(
        (16, 500, WIDTH - 16, HEIGHT - 12),
        radius=8,
        fill=PANEL,
        outline=BORDER,
    )
    draw.text((28, 516), state["last_note"][:100], fill=INK, font=f_body)

    return img
