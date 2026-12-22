"""Trace the kitchen in 3D, one wall at a time, with the food as it is right now."""

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans
from worlds.hotelroom.scene import planks, rgb, shell, skirting, tiles
from worlds.hotelroom.solid import FINE, FOCAL, MIDDLE, box, can, egg, rod, shadow

WIDTH, ROOM, HEIGHT = 960, 540, 640
FLOOR, WALL = 190.0, 760.0  # the wall behind the worktop
TOP, DEEP = 120.0, 580.0  # worktop height below the eye, and how far away things stand
VIEWS = ("stove", "counter", "shelves", "pass")
WARM, SCALDING = 45, 95

# Every thing on the shelves: what it is for, and its colour raw.
THINGS = {
    "creamy cottage cheese": ("base", "#fbf6e6"),
    "lean cottage cheese": ("base", "#e9eef2"),
    "egg": ("cook", "#f7f2e2"),
    "peaches": ("cook", "#f5a04a"),
    "cherry tomatoes": ("cook", "#d83a2e"),
    "bacon": ("cook", "#d9707a"),
    "mushrooms": ("cook", "#c9b08e"),
    "avocado": ("fresh", "#3f6b2e"),
    "blueberries": ("fresh", "#3b4fa8"),
    "chives": ("fresh", "#4fae45"),
    "cucumber": ("fresh", "#7fc46a"),
    "chili crisp": ("finish", "#a3261c"),
    "hot honey": ("finish", "#e9a920"),
    "everything seasoning": ("finish", "#d8cdb0"),
    "toasted walnuts": ("finish", "#7a5230"),
}
LIDS = {
    "creamy cottage cheese": "#2f6fd0",
    "lean cottage cheese": "#2fa860",
    "chili crisp": "#1d1d1f",
    "hot honey": "#f4e04a",
    "everything seasoning": "#8d8f96",
    "toasted walnuts": "#e9e2d0",
}
SHELF_X = (-270.0, -135.0, 0.0, 135.0, 270.0)
SHELF_Y = (-70.0, 35.0, 140.0)
SPOTS = {  # where each fixed thing in the kitchen stands
    "pan": (-170.0, TOP, DEEP),
    "knob": (-55.0, -10.0, WALL - 12),
    "sink": (60.0, TOP, DEEP),
    "bin": (225.0, TOP, DEEP),
    "mat 1": (-200.0, TOP, DEEP),
    "board": (0.0, TOP, DEEP),
    "mat 2": (200.0, TOP, DEEP),
    "bell": (0.0, TOP, DEEP),
}
RISE = {"sink": 90}  # the tap stands taller than the rest
REACH = {"pan": 110, "knob": 44, "sink": 78, "bin": 40, "board": 62, "bell": 50}
WALL_OF = {
    "pan": "stove",
    "knob": "stove",
    "sink": "stove",
    "bin": "stove",
    "mat 1": "counter",
    "board": "counter",
    "mat 2": "counter",
    "bell": "pass",
}


def stage(done):
    """How cooked something looks: raw, pale, golden, brown or burnt."""
    return (
        ("raw", "raw", "pale", "pale", "golden", "golden", "brown", "brown", "brown")[
            done
        ]
        if done < 9
        else "burnt"
    )


def tint(kind, done=0):
    """A food's colour once it has cooked this much."""
    raw = rgb(THINGS[kind][1])
    look = stage(done)
    if look == "raw":
        return raw
    if look == "pale":
        return raw * 0.6 + rgb("#e8c77a") * 0.4
    if look == "golden":
        return raw * 0.25 + rgb("#e0a030") * 0.75
    if look == "burnt":
        return rgb("#1c1917")
    brown, dark = rgb("#8a4f22"), rgb("#3d2412")

    def seared(spot):
        stripe = np.floor((spot[:, 0] + spot[:, 2]) / 9) % 2 == 0
        return np.where(stripe[:, None], brown, dark)

    return seared


def at(point):
    """Where a point of the kitchen falls in the picture."""
    x, y, z = point
    return x / z * FOCAL + MIDDLE[0], y / z * FOCAL + MIDDLE[1]


def area(name, slots=None):
    """The patch of picture a click must land in to mean this thing."""
    if slots and name in slots:
        column, row = slots[name]
        x, y = at((SHELF_X[column], SHELF_Y[row] - 28, DEEP + 100))
        return x - 92, y - 62, x + 92, y + 62
    x, y = at(SPOTS[name])
    scale = FOCAL / SPOTS[name][2]
    reach = REACH.get(name, 78) * scale
    if name == "knob":
        return x - reach, y - reach, x + reach, y + reach
    return x - reach, y - RISE.get(name, 70) * scale, x + reach, y + 28 * scale


def thing(c, z, kind, spot, done=0, chopped=False):
    """One portion of a food, standing on a point."""
    x, y, deep = spot
    role, _ = THINGS[kind]
    color = tint(kind, done)
    if role == "base" or role == "finish":
        can(
            c,
            z,
            x,
            deep,
            y,
            y - 44,
            26,
            26,
            rgb(THINGS[kind][1]) if done == 0 else color,
        )
        can(c, z, x, deep, y - 44, y - 54, 28, 28, rgb(LIDS[kind]))
        return
    if chopped:
        for k in range(9):
            dx, dz = (k % 3 - 1) * 15, (k // 3 - 1) * 13
            box(
                c,
                z,
                (x + dx - 6, y - 9, deep + dz - 5),
                (x + dx + 6, y, deep + dz + 5),
                color,
            )
        return
    if kind == "egg":
        egg(c, z, (x, y - 24, deep), (19, 24, 19), color)
    elif kind == "peaches":
        for dx in (-22, 22):
            egg(c, z, (x + dx, y - 22, deep), (22, 22, 22), color)
    elif kind == "cherry tomatoes":
        for dx, dz in ((-20, 0), (20, 0), (0, -18), (0, 16)):
            egg(c, z, (x + dx, y - 12, deep + dz), (12, 12, 12), color)
    elif kind == "bacon":
        for k in range(3):
            box(
                c,
                z,
                (x - 34, y - 6 - k * 5, deep - 14 + k * 5),
                (x + 34, y - k * 5, deep + 2 + k * 5),
                color,
            )
    elif kind == "mushrooms":
        for dx in (-24, 0, 24):
            can(
                c,
                z,
                x + dx,
                deep,
                y,
                y - 14,
                5,
                5,
                rgb("#efe6d4") if done == 0 else color,
            )
            egg(c, z, (x + dx, y - 16, deep), (13, 9, 13), color)
    elif kind == "avocado":
        egg(c, z, (x, y - 26, deep), (20, 27, 20), color)
    elif kind == "blueberries":
        can(c, z, x, deep, y, y - 14, 20, 30, rgb("#f2efe8"))
        for dx, dz in ((-12, 0), (12, 0), (0, -10), (0, 10), (0, 0)):
            egg(c, z, (x + dx, y - 17, deep + dz), (8, 8, 8), color)
    elif kind == "chives":
        for k in range(6):
            rod(
                c,
                z,
                (x - 12 + k * 5, y - 3, deep),
                (x - 12 + k * 5, y - 58, deep),
                2.2,
                color,
            )
    elif kind == "cucumber":
        rod(c, z, (x - 34, y - 11, deep), (x + 34, y - 11, deep), 11, color)


def bowl(c, z, spot, held):
    """A bowl with whatever has gone into it, each layer a smaller round on the last."""
    x, y, deep = spot
    shadow(c, z, 1, y, (x + 5, deep), (62, 62))
    can(c, z, x, deep, y, y - 34, 34, 60, rgb("#f4f1ea"))
    level = y - 34
    for k, layer in enumerate(held["layers"][:6]):
        wide = 54 - k * 10
        if k == 0 and held["whey"]:
            can(c, z, x, deep, level, level - 3, 58, 58, rgb("#f1d21f"))
            level -= 3
        can(
            c,
            z,
            x,
            deep,
            level,
            level - 9,
            wide,
            wide,
            tint(layer["kind"], layer["done"]),
        )
        level -= 9
    if held["whey"] and not held["layers"]:
        can(c, z, x, deep, level, level - 3, 58, 58, rgb("#f1d21f"))


def worktop(c, z, color="#d8d2c6", front="#7b8794"):
    box(c, z, (-520, TOP, DEEP - 110), (520, TOP + 12, WALL), rgb(color))
    box(c, z, (-520, TOP + 12, DEEP - 104), (520, FLOOR, WALL), rgb(front))
    for x in (-390, -130, 130, 390):
        rod(
            c,
            z,
            (x - 30, TOP + 44, DEEP - 106),
            (x + 30, TOP + 44, DEEP - 106),
            3,
            rgb("#d9dde2"),
        )


def backdrop(c, z, wall):
    shell(c, z, wall, planks("#b98f63", 70))
    box(c, z, (-900, -270, WALL), (900, FLOOR, WALL + 10), wall)
    skirting(c, z)


def stove(c, z):
    backdrop(c, z, tiles("#e7ecee", 60))
    worktop(c, z)
    box(c, z, (-330, -230, WALL - 120), (-10, -150, WALL), rgb("#9aa3ab"))  # hood
    box(
        c, z, (-320, TOP - 4, DEEP - 100), (-30, TOP, DEEP + 110), rgb("#24262a")
    )  # hob
    x, y, deep = SPOTS["sink"]
    box(c, z, (x - 80, y - 2, deep - 70), (x + 80, y, deep + 70), rgb("#aeb6bd"))
    box(c, z, (x - 66, y - 3, deep - 56), (x + 66, y - 2, deep + 56), rgb("#6f7a84"))
    rod(c, z, (x, y, deep + 90), (x, y - 80, deep + 90), 6, rgb("#c9cfd4"))
    rod(c, z, (x, y - 80, deep + 90), (x, y - 74, deep + 20), 6, rgb("#c9cfd4"))
    x, y, deep = SPOTS["bin"]
    can(c, z, x, deep, y, y - 50, 30, 36, rgb("#3f7d5a"))
    can(c, z, x, deep, y - 50, y - 53, 28, 28, rgb("#16241c"))


def counter(c, z):
    backdrop(c, z, rgb("#e6dccb"))
    worktop(c, z, "#cdbb9c", "#5f7f73")
    for name in ("mat 1", "mat 2"):
        x, y, deep = SPOTS[name]
        box(c, z, (x - 78, y - 3, deep - 75), (x + 78, y, deep + 75), rgb("#5a6ea8"))
        dots = int(name[-1])
        for k in range(dots):
            egg(
                c,
                z,
                (x - 12 * (dots - 1) + 24 * k, y - 4, deep - 64),
                (8, 2, 6),
                rgb("#f6f1e4"),
            )
    x, y, deep = SPOTS["board"]
    box(c, z, (x - 62, y - 8, deep - 60), (x + 62, y, deep + 60), rgb("#b98447"))
    rod(c, z, (x + 80, y - 5, deep - 40), (x + 80, y - 5, deep + 30), 4, rgb("#d9dde2"))
    rod(c, z, (x + 80, y - 5, deep - 70), (x + 80, y - 5, deep - 44), 6, rgb("#2b2622"))


def shelves(c, z):
    backdrop(c, z, rgb("#d5dde0"))
    for y in SHELF_Y:
        box(c, z, (-520, y, DEEP + 40), (520, y + 10, WALL), rgb("#a9825a"))


def hatch(c, z):
    backdrop(c, z, rgb("#e2d6c4"))
    worktop(c, z, "#b9c2c9", "#6a5a4c")
    box(c, z, (-330, -160, WALL - 6), (330, TOP, WALL), rgb("#3a4250"))  # the pass
    for x in (-340, 330):
        box(c, z, (x, -170, WALL - 14), (x + 10, TOP, WALL), rgb("#8f6c48"))
    box(c, z, (-340, -170, WALL - 14), (340, -160, WALL), rgb("#8f6c48"))
    x, y, deep = SPOTS["bell"]
    can(c, z, x, deep, y, y - 6, 40, 40, rgb("#2b2622"))
    egg(c, z, (x, y - 6, deep), (34, 30, 34), rgb("#e3b93c"))
    rod(c, z, (x, y - 36, deep), (x, y - 44, deep), 5, rgb("#2b2622"))


ROOMS = {"stove": stove, "counter": counter, "shelves": shelves, "pass": hatch}
EMPTY, THUMBS = {}, {}


def empty(view):
    if view not in EMPTY:
        canvas = np.zeros((HEIGHT * FINE, WIDTH * FINE, 3), np.float32)
        depth = np.full(canvas.shape[:2], np.inf, np.float32)
        ROOMS[view](canvas, depth)
        EMPTY[view] = canvas, depth
    return EMPTY[view]


def portion(c, z, held, spot):
    if "layers" in held:
        bowl(c, z, spot, held)
    else:
        shadow(c, z, 1, spot[1], (spot[0] + 4, spot[2]), (34, 26), 0.3)
        thing(c, z, held["kind"], spot, held["done"], held["chopped"])


def cue(d, x, y, temp, done=0, size=1.0):
    """What heat looks like: soft steam when warm, red waves and sparks when scalding, smoke when burnt."""
    if stage(done) == "burnt":
        for k in range(4):
            r = (14 + k * 7) * size
            cx, cy = x + (k % 2 * 2 - 1) * 10 * size, y - (30 + k * 26) * size
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(70, 70, 74, 150))
    if temp >= SCALDING:
        for k in (-1, 0, 1):
            points = [
                (
                    x + k * 30 * size + (8 if j % 2 else -8) * size,
                    y - (18 + j * 14) * size,
                )
                for j in range(7)
            ]
            d.line(points, fill=(235, 70, 20, 230), width=max(2, round(4 * size)))
        for k in range(8):
            sx = x + ((k * 37) % 90 - 45) * size
            sy = y - (20 + (k * 53) % 90) * size
            d.ellipse((sx - 3, sy - 3, sx + 3, sy + 3), fill=(255, 196, 40, 255))
    elif temp >= WARM:
        for k in (-1, 0, 1):
            cx = x + k * 26 * size
            for j in range(3):
                r = (8 + j * 3) * size
                cy = y - (26 + j * 26) * size
                d.ellipse(
                    (cx - r, cy - r * 1.6, cx + r, cy + r * 1.6),
                    fill=(250, 250, 250, 120),
                )


def thumb(held):
    """What is in your hand, cut out for the strip."""
    if "layers" in held:
        key = (
            held["whey"],
            *((layer["kind"], layer["done"]) for layer in held["layers"]),
        )
    else:
        key = (held["kind"], held["done"], held["chopped"])
    if key not in THUMBS:
        canvas = np.empty((HEIGHT * FINE, WIDTH * FINE, 3), np.float32)
        canvas[:] = rgb("#b7a78d")
        depth = np.full(canvas.shape[:2], np.inf, np.float32)
        spot = (0.0, 60.0, 1000.0 if "layers" in held else 500.0)
        portion(canvas, depth, held, spot)
        x, y = at(spot)
        cut = Image.fromarray(
            canvas[
                round((y - 100) * FINE) : round((y + 16) * FINE),
                round((x - 90) * FINE) : round((x + 90) * FINE),
            ].astype(np.uint8)
        )
        THUMBS[key] = cut.resize((121, 78), Image.Resampling.LANCZOS)
    return THUMBS[key]


def draw(state):
    """The wall the cook is facing, with what is in their hand along the bottom."""
    view = state["view"]
    room, far = empty(view)
    c, z = room.copy(), far.copy()
    steam = []
    if view == "stove":
        x, y, deep = SPOTS["pan"]
        for k in range(
            state["heat"] * 3
        ):  # flames under the pan, more and taller with the knob
            fx = x - 56 + k * (112 / max(state["heat"] * 3 - 1, 1))
            can(
                c,
                z,
                fx,
                deep - 78,
                y - 4,
                y - 8 - 9 * state["heat"],
                7,
                2,
                rgb("#ff8a1e"),
            )
        can(c, z, x, deep, y - 10, y - 26, 70, 78, rgb("#34373c"))
        rod(
            c,
            z,
            (x - 60, y - 22, deep - 50),
            (x - 120, y - 30, deep - 110),
            7,
            rgb("#1d1d1f"),
        )
        food = state["pan"]
        if food:
            can(c, z, x, deep, y - 26, y - 34, 60, 60, tint(food["kind"], food["done"]))
            steam.append((at((x, y - 34, deep)), state["pan_temp"], food["done"], 1.3))
        else:
            steam.append((at((x, y - 30, deep)), state["pan_temp"], 0, 1.3))
        kx, ky, kd = SPOTS["knob"]
        egg(c, z, (kx, ky, kd + 6), (30, 30, 8), rgb("#e9e6df"))
        angle = np.radians(-135 + 90 * state["heat"])
        rod(
            c,
            z,
            (kx, ky, kd - 3),
            (kx + 26 * np.sin(angle), ky - 26 * np.cos(angle), kd - 3),
            4.5,
            rgb("#d2331f"),
        )
    if view == "counter":
        for k, held in enumerate(state["mats"]):
            if held:
                bowl(c, z, SPOTS[f"mat {k + 1}"], held)
                for layer in held["layers"][1:2]:
                    x, y, deep = SPOTS[f"mat {k + 1}"]
                    steam.append((at((x, y - 60, deep)), layer["temp"], 0, 0.8))
        if state["board"]:
            x, y, deep = SPOTS["board"]
            portion(c, z, state["board"], (x, y - 8, deep))
    if view == "shelves":
        for kind, (column, row) in state["slots"].items():
            spot = (SHELF_X[column], SHELF_Y[row], DEEP + 100)
            shadow(c, z, 1, spot[1], (spot[0] + 4, spot[2]), (34, 26), 0.3)
            thing(c, z, kind, spot)
    image = Image.fromarray(c.astype(np.uint8)).resize(
        (WIDTH, HEIGHT), Image.Resampling.LANCZOS
    )
    d = ImageDraw.Draw(image, "RGBA")
    if view == "stove":  # the four marks round the knob: off, low, medium, high
        kx, ky = at(SPOTS["knob"])
        for level in range(4):
            angle = np.radians(-135 + 90 * level)
            mx, my = kx + 54 * np.sin(angle), ky - 54 * np.cos(angle)
            r = 3 + level * 2.5
            d.ellipse((mx - r, my - r, mx + r, my + r), fill=(240, 240, 240, 255))
    for (x, y), temp, done, size in steam:
        cue(d, x, y, temp, done, size * 1.6)
    d.rectangle((0, ROOM, WIDTH, HEIGHT), fill="#2b2622")
    d.rounded_rectangle(
        (8, ROOM + 8, WIDTH - 8, HEIGHT - 8),
        10,
        fill="#b7a78d",
        outline="#6d5f50",
        width=2,
    )
    d.text(
        (22, ROOM + 20),
        "In your hand",
        font=sans(13, True),
        fill="#3b332c",
        anchor="lm",
    )
    d.text(
        (WIDTH - 22, ROOM + 20),
        f"Wall {VIEWS.index(view) + 1} of 4",
        font=sans(13),
        fill="#3b332c",
        anchor="rm",
    )
    held = state["hand"]
    if held:
        image.paste(thumb(held), (WIDTH // 2 - 60, ROOM + 12))
        if "layers" not in held:
            cue(d, WIDTH // 2 + 100, ROOM + 84, held["temp"], held["done"], 0.35)
    return image
