"""Trace the kitchen in 3D from where the cook stands, with the food as it is right now."""

import threading
from contextlib import contextmanager

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans
from worlds.hotelroom import solid
from worlds.hotelroom.scene import planks, rgb, tiles
from worlds.hotelroom.solid import FINE, MIDDLE

WIDTH, ROOM, HEIGHT = 960, 540, 640
FLOOR, WALL = 190.0, 760.0  # the wall behind the worktop
TOP, DEEP = 120.0, 580.0  # worktop height below the eye, and how far away things stand
VIEWS = ("stove", "counter", "shelves", "pass")
FOCAL = 560.0  # a wider look than the hotel room, so the walls to either side show
PACE = 370.0  # one step; the kitchen is three steps each way
HALF = WALL + PACE  # from the middle of the kitchen to a wall
ROOMY = [
    PACE
]  # from the middle of the kitchen being drawn to where the cook touches a wall


def half():
    """From the middle of the kitchen being drawn to a wall."""
    return WALL + ROOMY[0]


def wide():
    """How far a worktop of the kitchen being drawn runs either side of its middle."""
    return 520 + ROOMY[0] - PACE


POSE = [0, 0.0, 0.0]  # quarter turns right to the wall being drawn, then where the cook
# stands: how far right of the middle of the wall faced, and how far back from reach


def rays():
    xs, ys = np.meshgrid(
        (np.arange(WIDTH * FINE) + 0.5) / FINE - MIDDLE[0],
        (np.arange(HEIGHT * FINE) + 0.5) / FINE - MIDDLE[1],
    )
    way = np.stack([xs / FOCAL, ys / FOCAL, np.ones_like(xs)], -1)
    return (way / np.linalg.norm(way, axis=-1, keepdims=True)).astype(np.float32)


WAY = rays()


DRAWING = threading.RLock()


@contextmanager
def lens():
    """Trace through the kitchen's wider lens, then give the hotel room its own back."""
    with DRAWING:  # the lens, room and pose are shared, so one picture at a time
        kept = solid.WAY, solid.FOCAL
        solid.WAY, solid.FOCAL = WAY, FOCAL
        try:
            yield
        finally:
            solid.WAY, solid.FOCAL = kept


def turned(x, z, turns):
    """A floor point after this many quarter turns about the middle of the kitchen."""
    for _ in range(turns % 4):
        x, z = z, -x
    return x, z


def seen(point):
    """A point given against its own wall, from where the cook stands."""
    x, z = turned(point[0], point[2] + ROOMY[0], POSE[0])
    return x - POSE[1], point[1], z - ROOMY[0] + POSE[2]


def moved(color):
    """A pattern that stays on its surface wherever the cook stands."""
    if not callable(color):
        return color
    turns, right, back = POSE
    reach = ROOMY[0]

    def tint(spot):
        x, z = turned(spot[:, 0] + right, spot[:, 2] + reach - back, -turns)
        return color(np.stack([x, spot[:, 1], z - reach], -1))

    return tint


def box(c, z, low, high, color):
    if z is None:
        a, b = seen(low), seen(high)
        c.add(
            "box", color, low=np.minimum(a, b).tolist(), high=np.maximum(a, b).tolist()
        )
        return
    solid.box(c, z, np.array(seen(low)), np.array(seen(high)), moved(color))


def rod(c, z, a, b, radius, color):
    if z is None:
        c.add("rod", color, a=seen(a), b=seen(b), radius=radius)
        return
    solid.rod(c, z, seen(a), seen(b), radius, moved(color))


def egg(c, z, middle, radii, color):
    if POSE[0] % 2:
        radii = radii[::-1]
    if z is None:
        c.add("egg", color, middle=seen(middle), radii=radii)
        return
    solid.egg(c, z, seen(middle), radii, moved(color))


def can(c, z, x, deep, foot, top, wide, narrow, color):
    x, _, deep = seen((x, 0.0, deep))
    if z is None:
        c.add("can", color, x=x, z=deep, foot=foot, top=top, wide=wide, narrow=narrow)
        return
    solid.can(c, z, x, deep, foot, top, wide, narrow, moved(color))


def shadow(c, z, axis, level, middle, reach, strength=0.38):
    """The shadow of something standing on a flat top."""
    if z is None:  # WebGL draws shadows from the lamps.
        return
    x, _, deep = seen((middle[0], 0.0, middle[1]))
    if POSE[0] % 2:
        reach = reach[::-1]
    solid.shadow(c, z, axis, level, (x, deep), reach, strength)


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
MORE = {  # what the larger kitchen adds along its longer walls
    "pan 2": (570.0, TOP, DEEP),
    "knob 2": (685.0, -10.0, WALL - 12),
    "mat 3": (500.0, TOP, DEEP),
    "mat 4": (760.0, TOP, DEEP),
}
EVERY = SPOTS | MORE
RISE = {"sink": 100}  # the tap stands taller than the rest
HANDLE = 195  # how far left of its middle the pan can be held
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
    "pan 2": "stove",
    "knob 2": "stove",
    "mat 3": "counter",
    "mat 4": "counter",
}


def fixed(floor=3):
    """The fixed things of a kitchen this many steps across."""
    return SPOTS if floor == 3 else EVERY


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


def at(point, pose=None):
    """Where a point given against its own wall falls in the picture, and how far off."""
    with DRAWING:
        stood, POSE[:] = list(POSE), pose or POSE
        x, y, z = seen(point)
        POSE[:] = stood
    deep = max(z, 1.0)
    return x / deep * FOCAL + MIDDLE[0], y / deep * FOCAL + MIDDLE[1], z


def area(name, slots=None, right=0.0):
    """The patch of picture a click must land in to mean this thing, from within reach."""
    pose = [0, right, 0.0]
    if slots and name in slots:
        column, row = slots[name]
        x, y, _ = at((SHELF_X[column], SHELF_Y[row] - 28, DEEP + 100), pose)
        scale = FOCAL / (DEEP + 100)
        return x - 62 * scale, y - 42 * scale, x + 62 * scale, y + 42 * scale
    x, y, _ = at(EVERY[name], pose)
    scale = FOCAL / EVERY[name][2]
    kind = name.split()[0]
    reach = REACH.get(kind, 78) * scale
    if kind == "knob":
        return x - reach, y - reach, x + reach, y + reach
    left = HANDLE * scale if kind == "pan" else reach
    return x - left, y - RISE.get(name, 70) * scale, x + reach, y + 28 * scale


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
    w = wide()
    box(c, z, (-w, TOP, DEEP - 110), (w, TOP + 12, WALL), rgb(color))
    box(c, z, (-w, TOP + 12, DEEP - 104), (w, FLOOR, WALL), rgb(front))
    for x in np.arange(-w + 130, w, 260):
        rod(
            c,
            z,
            (x - 30, TOP + 44, DEEP - 106),
            (x + 30, TOP + 44, DEEP - 106),
            3,
            rgb("#d9dde2"),
        )


def backdrop(c, z, wall):
    box(c, z, (-half(), -900, WALL), (half(), FLOOR, WALL + 10), wall)
    box(c, z, (-half(), FLOOR - 14, WALL - 4), (half(), FLOOR, WALL), rgb("#efe9dc"))


def stove(c, z):
    backdrop(c, z, tiles("#e7ecee", 60))
    worktop(c, z)
    pans = [n for n in fixed(floor()) if n.startswith("pan")]
    for name in pans:
        dx = SPOTS["pan"][0] - EVERY[name][0]
        box(c, z, (-330 - dx, -230, WALL - 120), (-10 - dx, -150, WALL), rgb("#9aa3ab"))
        box(
            c,
            z,
            (-320 - dx, TOP - 4, DEEP - 100),
            (-30 - dx, TOP, DEEP + 110),
            rgb("#24262a"),
        )  # the hood, and the hob under it
    x, y, deep = SPOTS["sink"]
    box(c, z, (x - 80, y - 2, deep - 70), (x + 80, y, deep + 70), rgb("#aeb6bd"))
    box(c, z, (x - 66, y - 3, deep - 56), (x + 66, y - 2, deep + 56), rgb("#6f7a84"))
    rod(c, z, (x, y, deep + 90), (x, y - 80, deep + 90), 6, rgb("#c9cfd4"))
    rod(c, z, (x, y - 80, deep + 90), (x, y - 74, deep + 20), 6, rgb("#c9cfd4"))
    x, y, deep = SPOTS["bin"]
    can(c, z, x, deep, y, y - 50, 30, 36, rgb("#3f7d5a"))
    can(c, z, x, deep, y - 50, y - 53, 28, 28, rgb("#16241c"))
    for name in pans:  # the four marks round each knob: off, low, medium, high
        x, y, deep = EVERY[name.replace("pan", "knob")]
        for level in range(4):
            angle = np.radians(-135 + 90 * level)
            r = 3 + level * 2.5
            egg(
                c,
                z,
                (x + 54 * np.sin(angle), y - 54 * np.cos(angle), WALL - 1),
                (r, r, 2),
                rgb("#f0f0f0"),
            )


def counter(c, z):
    backdrop(c, z, rgb("#e6dccb"))
    worktop(c, z, "#cdbb9c", "#5f7f73")
    for name in (n for n in fixed(floor()) if n.startswith("mat")):
        x, y, deep = EVERY[name]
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
        box(c, z, (-wide(), y, DEEP + 40), (wide(), y + 10, WALL), rgb("#a9825a"))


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


def walls(view):
    """Each wall the cook can see and the quarter turns to it: ahead, right, left."""
    k = VIEWS.index(view)
    return [(VIEWS[(k + turns) % 4], turns) for turns in (0, 1, 3)]


def floor():
    """How many steps across the kitchen being drawn is."""
    return round(ROOMY[0] / PACE) * 2 + 1


def ground(canvas, depth):
    box(
        canvas,
        depth,
        (-half(), FLOOR, WALL - 2 * half()),
        (half(), FLOOR + 10, WALL),
        planks("#b98f63", 70),
    )


def empty(view, eye):
    key = (view, *eye, ROOMY[0])
    if key not in EMPTY:
        if len(EMPTY) >= 16:  # each is a whole traced picture
            EMPTY.pop(next(iter(EMPTY)))
        canvas = np.zeros((HEIGHT * FINE, WIDTH * FINE, 3), np.float32)
        canvas[:] = rgb("#e9e4da")
        depth = np.full(canvas.shape[:2], np.inf, np.float32)
        POSE[:] = [
            -VIEWS.index(view) % 4,
            *eye,
        ]  # the floor lies as the stove wall does
        ground(canvas, depth)
        for wall, turns in walls(view):
            POSE[0] = turns
            ROOMS[wall](canvas, depth)
        EMPTY[key] = canvas.astype(np.uint8), depth
    return EMPTY[key]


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


@lens()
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
        spot = (0.0, 60.0, FOCAL if "layers" in held else FOCAL / 2)
        POSE[:] = [0, 0.0, 0.0]
        portion(canvas, depth, held, spot)
        x, y, _ = at(spot)
        cut = Image.fromarray(
            canvas[
                round((y - 100) * FINE) : round((y + 16) * FINE),
                round((x - 90) * FINE) : round((x + 90) * FINE),
            ].astype(np.uint8)
        )
        THUMBS[key] = cut.resize((121, 78), Image.Resampling.LANCZOS)
    return THUMBS[key]


def draw_pan(c, z, rising, pan, mark):
    """A pan on its flame, what is in it, and its knob on the wall."""
    x, y, deep = EVERY[f"pan{mark}"]
    for k in range(pan["heat"] * 3):  # flames, more and taller with the knob
        fx = x - 56 + k * (112 / max(pan["heat"] * 3 - 1, 1))
        can(
            c,
            z,
            fx,
            deep - 78,
            y - 4,
            y - 8 - 9 * pan["heat"],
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
    food = pan["food"]
    if food:
        can(
            c,
            z,
            x,
            deep,
            y - 26,
            y - 34,
            60,
            60,
            tint(food["kind"], food["done"]),
        )
        rising((x, y - 34, deep), pan["temp"], food["done"], 1.3)
    else:
        rising((x, y - 30, deep), pan["temp"], 0, 1.3)
    kx, ky, kd = EVERY[f"knob{mark}"]
    egg(c, z, (kx, ky, kd + 6), (30, 30, 8), rgb("#e9e6df"))
    angle = np.radians(-135 + 90 * pan["heat"])
    rod(
        c,
        z,
        (kx, ky, kd - 3),
        (kx + 26 * np.sin(angle), ky - 26 * np.cos(angle), kd - 3),
        4.5,
        rgb("#d2331f"),
    )


@lens()
def draw(state):
    """What the cook sees from where they stand, with what is in their hand along the bottom."""
    ROOMY[0] = (state.get("floor", 3) - 1) / 2 * PACE
    try:
        return view(state)
    finally:
        ROOMY[0] = PACE


def contents(c, z, state, views, eye, rising):
    """Draw the movable things in the kitchen, with heat cues at their positions."""
    pans = state.get("pans") or [
        {"food": state["pan"], "heat": state["heat"], "temp": state["pan_temp"]}
    ]
    for wall, turns in views:
        POSE[:] = [turns, *eye]
        if wall == "stove":
            for k, pan in enumerate(pans):
                draw_pan(c, z, rising, pan, "" if k == 0 else f" {k + 1}")
        if wall == "counter":
            for k, held in enumerate(state["mats"]):
                if held:
                    bowl(c, z, EVERY[f"mat {k + 1}"], held)
                    for layer in held["layers"][1:2]:
                        x, y, deep = EVERY[f"mat {k + 1}"]
                        rising((x, y - 60, deep), layer["temp"], 0, 0.8)
            if state["board"]:
                x, y, deep = SPOTS["board"]
                portion(c, z, state["board"], (x, y - 8, deep))
        if wall == "shelves":
            for kind, (column, row) in state["slots"].items():
                spot = (SHELF_X[column], SHELF_Y[row], DEEP + 100)
                shadow(c, z, 1, spot[1], (spot[0] + 4, spot[2]), (34, 26), 0.3)
                thing(c, z, kind, spot)


def view(state):
    room, far = empty(state["view"], state["eye"])
    c, z = room.astype(np.float32), far.copy()
    steam = []

    def rising(spot, temp, done, size):
        x, y, deep = at(spot)
        if deep > 50:
            steam.append((x, y, deep, temp, done, size * spot[2] / deep * FOCAL / 1000))

    contents(c, z, state, walls(state["view"]), state["eye"], rising)
    image = Image.fromarray(c.astype(np.uint8)).resize(
        (WIDTH, HEIGHT), Image.Resampling.LANCZOS
    )
    d = ImageDraw.Draw(image, "RGBA")
    for x, y, deep, temp, done, size in steam:
        if (
            z[
                min(max(int(y * FINE), 0), ROOM * FINE - 1),
                min(max(int(x * FINE), 0), WIDTH * FINE - 1),
            ]
            > deep - 120
        ):
            cue(d, x, y, temp, done, size * 1.6)
    return with_hand(image, state["hand"])


def with_hand(image, held):
    d = ImageDraw.Draw(image, "RGBA")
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
    if held:
        image.paste(thumb(held), (WIDTH // 2 - 60, ROOM + 12))
        if "layers" not in held:
            cue(d, WIDTH // 2 + 100, ROOM + 84, held["temp"], held["done"], 0.35)
    return image
