"""Render the Cottage Cheese Bowl kitchen bench as an 860x560 RGB image."""

from __future__ import annotations

from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface

WIDTH, HEIGHT = 860, 560

BG = (247, 244, 238)
PANEL = (255, 253, 249)
BORDER = (212, 204, 192)
INK = (34, 31, 28)
MUTED = (118, 110, 100)
TICKET_BG = (255, 248, 224)
TICKET_BORDER = (214, 184, 104)

FLAME_COLORS = {
    "off": (185, 182, 176),
    "low": (240, 180, 60),
    "med": (235, 120, 40),
    "high": (215, 55, 35),
}

ITEM_COLORS = {
    "jammy egg": (248, 196, 56),
    "cherry tomatoes": (214, 64, 52),
    "spiced peaches": (240, 152, 76),
    "smoky bacon": (166, 74, 56),
    "garlic mushrooms": (146, 116, 86),
    "avocado": (118, 168, 72),
    "chives": (68, 142, 64),
    "blueberries": (66, 82, 158),
    "cucumber": (132, 194, 110),
    "chili crisp": (188, 38, 28),
    "hot honey": (228, 154, 28),
    "toasted walnuts": (134, 92, 54),
    "everything seasoning": (86, 76, 66),
}


def _bar(draw, x, y, w, h, frac, fill, target=None):
    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=5, fill=(235, 230, 222), outline=BORDER
    )
    clamped = max(0.0, min(1.0, frac))
    if clamped > 0:
        draw.rounded_rectangle(
            (x, y, x + max(8, int(w * clamped)), y + h), radius=5, fill=fill
        )
    if target is not None:
        lo, hi = target
        x0 = x + int(w * max(0.0, min(1.0, lo)))
        x1 = x + int(w * max(0.0, min(1.0, hi)))
        draw.rectangle((x0, y - 3, x1, y + h + 3), outline=(42, 140, 74), width=2)


def render_kitchen(state: dict) -> Image.Image:
    """Draw the order ticket, stovetop skillet, ceramic bowl, prep counter and status bar."""
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)

    f_title = sans(17, bold=True)
    f_head = sans(14, bold=True)
    f_body = sans(13)
    f_small = sans(11)
    f_mono = typeface("DejaVuSansMono.ttf", 12)

    # Top order ticket
    draw.rounded_rectangle(
        (16, 14, WIDTH - 16, 112),
        radius=10,
        fill=TICKET_BG,
        outline=TICKET_BORDER,
        width=2,
    )
    recipe = state["recipe"]
    draw.text((30, 22), f"ORDER: {recipe['name']}", fill=INK, font=f_title)
    clock = f"Step {state['steps']}/{state['limit']}"
    draw.text((WIDTH - 125, 24), clock, fill=INK, font=f_head)

    base_label = "Creamy (full-fat)" if recipe["base"] == "creamy" else "Lean (low-fat)"
    drain_note = " (DRAIN whey first!)" if state["watery"] else " (already thick)"
    line1 = f"Base: {base_label} cottage cheese{drain_note}"
    line2 = (
        f"Skillet: {recipe['skillet_target']} | cook to doneness "
        f"{recipe['doneness_min']}-{recipe['doneness_max']}, plate at "
        f"{recipe['temp_min']}-{recipe['temp_max']}°C (over {recipe['curdle_temp']}°C curdles!)"
    )
    line3 = (
        f"Assembly order: 1) Cottage base  2) Warm {recipe['skillet_target']}  "
        f"3) Prepped {recipe['fresh']}  4) {recipe['finish']} LAST"
    )
    draw.text((30, 48), line1, fill=INK, font=f_body)
    draw.text((30, 68), line2, fill=INK, font=f_body)
    draw.text((30, 88), line3, fill=MUTED, font=f_small)

    # Left panel: Stovetop Skillet
    px0, py0, px1, py1 = 16, 126, 286, 484
    draw.rounded_rectangle((px0, py0, px1, py1), radius=10, fill=PANEL, outline=BORDER)
    draw.text((px0 + 14, py0 + 12), "STOVETOP SKILLET", fill=INK, font=f_head)

    burner = state["burner"]
    flame_col = FLAME_COLORS[burner]
    cx, cy = (px0 + px1) // 2, py0 + 118
    # Burner ring
    draw.ellipse((cx - 82, cy - 82, cx + 82, cy + 82), outline=flame_col, width=5)
    # Skillet body & handle
    draw.rectangle((cx + 66, cy - 10, cx + 114, cy + 10), fill=(58, 56, 54))
    draw.ellipse(
        (cx - 72, cy - 72, cx + 72, cy + 72),
        fill=(50, 50, 54),
        outline=(88, 86, 84),
        width=3,
    )

    pan_item = state["pan_item"]
    doneness = state["pan_doneness"]
    temp = state["pan_temp"]
    if pan_item:
        base_col = ITEM_COLORS.get(pan_item, (200, 150, 80))
        if doneness >= recipe["burn_at"]:
            base_col = (44, 34, 30)
        elif doneness >= recipe["doneness_min"]:
            base_col = tuple(max(0, c - 18) for c in base_col)
        draw.ellipse(
            (cx - 42, cy - 34, cx + 42, cy + 34),
            fill=base_col,
            outline=(255, 240, 210),
            width=2,
        )
        draw.text((cx - 52, cy - 8), pan_item[:16], fill=(255, 255, 255), font=f_small)
    else:
        draw.text((cx - 38, cy - 8), "(empty pan)", fill=(165, 162, 158), font=f_small)

    draw.text(
        (px0 + 16, py0 + 212),
        f"Burner: {burner.upper()}",
        fill=flame_col if burner != "off" else MUTED,
        font=f_head,
    )

    # Temperature gauge
    temp_fill = (
        (66, 138, 214)
        if temp < recipe["temp_min"]
        else (46, 156, 82)
        if temp <= recipe["temp_max"]
        else (215, 58, 42)
    )
    draw.text((px0 + 16, py0 + 240), f"Pan Temp: {temp}°C", fill=INK, font=f_mono)
    _bar(
        draw,
        px0 + 16,
        py0 + 258,
        238,
        16,
        (temp - 20) / 100.0,
        temp_fill,
        target=((recipe["temp_min"] - 20) / 100.0, (recipe["temp_max"] - 20) / 100.0),
    )
    draw.text(
        (px0 + 16, py0 + 278),
        f"Target: {recipe['temp_min']}-{recipe['temp_max']}°C",
        fill=MUTED,
        font=f_small,
    )

    # Doneness gauge
    done_fill = (
        (224, 174, 52)
        if doneness < recipe["doneness_min"]
        else (46, 156, 82)
        if doneness <= recipe["doneness_max"]
        else (196, 48, 38)
    )
    status_word = (
        "burnt"
        if doneness >= recipe["burn_at"]
        else "perfect"
        if recipe["doneness_min"] <= doneness <= recipe["doneness_max"]
        else "raw/under"
    )
    draw.text(
        (px0 + 16, py0 + 302),
        f"Doneness: {doneness}/{recipe['burn_at']} ({status_word})",
        fill=INK,
        font=f_mono,
    )
    _bar(
        draw,
        px0 + 16,
        py0 + 320,
        238,
        16,
        doneness / max(1, recipe["burn_at"]),
        done_fill,
        target=(
            recipe["doneness_min"] / recipe["burn_at"],
            recipe["doneness_max"] / recipe["burn_at"],
        ),
    )

    # Center panel: Ceramic Bowl
    bx0, by0, bx1, by1 = 300, 126, 578, 484
    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=10, fill=PANEL, outline=BORDER)
    draw.text((bx0 + 14, by0 + 12), "COTTAGE CHEESE BOWL", fill=INK, font=f_head)

    bcx, bcy = (bx0 + bx1) // 2, by0 + 148
    # Outer bowl rim
    draw.ellipse(
        (bcx - 104, bcy - 104, bcx + 104, bcy + 104),
        fill=(230, 224, 214),
        outline=(168, 158, 144),
        width=4,
    )
    draw.ellipse(
        (bcx - 90, bcy - 90, bcx + 90, bcy + 90),
        fill=(248, 245, 240),
        outline=(210, 202, 190),
        width=2,
    )

    if state["bowl_base"]:
        curd_col = (210, 208, 194) if state["curdled"] else (255, 253, 245)
        draw.ellipse(
            (bcx - 82, bcy - 82, bcx + 82, bcy + 82),
            fill=curd_col,
            outline=(228, 224, 212),
            width=2,
        )
        # Curd texture dots
        for dx, dy in [
            (-42, -24),
            (-14, -44),
            (24, -36),
            (44, -8),
            (-36, 18),
            (0, 28),
            (32, 34),
            (-16, -6),
            (14, 6),
        ]:
            draw.ellipse(
                (bcx + dx - 9, bcy + dy - 7, bcx + dx + 9, bcy + dy + 7),
                fill=(246, 243, 232),
            )
        if state["bowl_watery"]:
            # Visible whey pool around edge
            draw.arc(
                (bcx - 78, bcy - 78, bcx + 78, bcy + 78),
                10,
                170,
                fill=(224, 220, 168),
                width=8,
            )
            draw.text(
                (bcx - 42, bcy + 56), "WHEY POOL", fill=(176, 138, 28), font=f_small
            )

    if state["plated_pan"]:
        pcol = ITEM_COLORS.get(state["plated_pan"], (210, 120, 60))
        if state["plated_pan_burnt"]:
            pcol = (44, 34, 30)
        draw.ellipse(
            (bcx - 54, bcy - 38, bcx + 12, bcy + 26),
            fill=pcol,
            outline=(255, 248, 236),
            width=2,
        )

    if state["plated_fresh"]:
        fcol = ITEM_COLORS.get(recipe["fresh"], (104, 164, 72))
        for dx, dy in [(14, -44), (36, -18), (22, 16)]:
            draw.ellipse(
                (bcx + dx - 16, bcy + dy - 12, bcx + dx + 16, bcy + dy + 12),
                fill=fcol,
                outline=(255, 255, 255),
                width=1,
            )

    if state["plated_finish"]:
        dcol = ITEM_COLORS.get(recipe["finish"], (188, 52, 34))
        for dx, dy in [(-24, -18), (0, -4), (24, 10), (-10, 22), (16, -24)]:
            draw.ellipse(
                (bcx + dx - 5, bcy + dy - 5, bcx + dx + 5, bcy + dy + 5), fill=dcol
            )

    # Layer checklist under bowl
    layers = state["layers"]
    draw.text((bx0 + 16, by0 + 266), "Layers in order:", fill=INK, font=f_head)
    if layers:
        for idx, layer in enumerate(layers[:4]):
            draw.text(
                (bx0 + 20, by0 + 286 + idx * 15),
                f"{idx + 1}. {layer}",
                fill=MUTED,
                font=f_small,
            )
    else:
        draw.text((bx0 + 20, by0 + 288), "(empty bowl)", fill=MUTED, font=f_small)

    # Right panel: Prep Counter
    rx0, ry0, rx1, ry1 = 592, 126, WIDTH - 16, 484
    draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=10, fill=PANEL, outline=BORDER)
    draw.text((rx0 + 14, ry0 + 12), "PREP COUNTER", fill=INK, font=f_head)

    y = ry0 + 42
    counter_rows = [
        (
            "Cottage tubs:",
            f"creamy / lean ({'watery' if state['watery'] else 'thick'})",
        ),
        (
            "Skillet A:",
            recipe["skillet_a"]
            + (" [in pan]" if pan_item == recipe["skillet_a"] else ""),
        ),
        (
            "Skillet B:",
            recipe["skillet_b"]
            + (" [in pan]" if pan_item == recipe["skillet_b"] else ""),
        ),
        (
            "Fresh topping:",
            f"{recipe['fresh']} ({'prepped' if state['fresh_prepped'] else 'whole'})",
        ),
        (
            "Finisher:",
            f"{recipe['finish']} ({'added' if state['plated_finish'] else 'ready'})",
        ),
    ]
    for label, val in counter_rows:
        draw.text((rx0 + 14, y), label, fill=MUTED, font=f_small)
        draw.text((rx0 + 14, y + 14), val, fill=INK, font=f_body)
        y += 44

    # Flags box
    flags = []
    if state["curdled"]:
        flags.append("CURDLED!")
    if state["soggy_finish"]:
        flags.append("SOGGY FINISH!")
    if state["plated_pan_burnt"]:
        flags.append("BURNT TOPPING!")
    if flags:
        draw.rounded_rectangle(
            (rx0 + 14, y + 10, rx1 - 14, y + 48),
            radius=6,
            fill=(252, 224, 220),
            outline=(210, 72, 62),
        )
        draw.text((rx0 + 24, y + 22), "  ".join(flags), fill=(180, 34, 26), font=f_head)

    # Bottom status bar
    draw.rounded_rectangle(
        (16, 496, WIDTH - 16, HEIGHT - 14), radius=8, fill=PANEL, outline=BORDER
    )
    draw.text((30, 512), state["status"], fill=INK, font=f_body)
    return img
