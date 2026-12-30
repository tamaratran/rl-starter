"""Trace a hotel room in 3D, one wall at a time, with everything lying around in it."""

from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans

from .solid import FINE, FOCAL, MIDDLE, box, can, egg, rod, shadow

WIDTH, ROOM, HEIGHT = 960, 540, 640
WALL, FLOOR, CEILING, SIDE = 1200.0, 190.0, -270.0, 520.0  # the room, from the eye
VIEWS = ("desk", "bed", "bathroom", "wardrobe")
COLORS = {
    "red": "#c8362e",
    "blue": "#2c63c4",
    "green": "#2f8f4e",
    "yellow": "#e6bd22",
    "black": "#2a2c31",
    "white": "#f1f0ea",
    "orange": "#e07a22",
    "purple": "#7a45b5",
}
LINE = "#33302c"
# kind: (width, height, where it can lie, whether it can be striped)
KINDS = {
    "toothbrush": (30, 62, "s", False),
    "bottle": (30, 70, "s", False),
    "mug": (44, 40, "s", False),
    "phone": (34, 60, "s", False),
    "sunglasses": (62, 24, "s", False),
    "passport": (40, 52, "s", False),
    "charger": (58, 40, "s", False),
    "notepad": (54, 30, "s", False),
    "remote": (24, 62, "s", False),
    "book": (64, 36, "s", False),
    "wallet": (48, 30, "s", False),
    "towel": (110, 50, "m", True),
    "laptop": (120, 74, "m", False),
    "backpack": (96, 116, "m", False),
    "shoes": (110, 48, "m", False),
    "hat": (104, 50, "m", True),
    "kettle": (78, 86, "m", False),
    "hair dryer": (96, 76, "m", False),
    "headphones": (80, 80, "m", False),
    "umbrella": (130, 34, "m", True),
    "slippers": (96, 36, "m", False),
    "jacket": (120, 170, "h", True),
    "shirt": (110, 140, "h", True),
    "bathrobe": (120, 200, "h", False),
    "tote bag": (90, 130, "h", True),
}
# Where things can lie on each wall: (x, y, kind of place). Small and medium things stand
# on y; hanging things hang from it.
SLOTS = {
    "desk": [
        *((x, 196, "s") for x in (230, 300, 370, 610, 680)),
        (490, 196, "m"),
        *((x, 338, "s") for x in (215, 395, 575, 700)),
        (300, 338, "m"),
        (485, 338, "m"),
        (640, 338, "m"),
        (820, 150, "h"),
        (100, 505, "m"),
        (830, 510, "m"),
        (560, 520, "m"),
    ],
    "bed": [
        *((x, 352, "s") for x in (60, 110, 160, 800, 850, 900)),
        (330, 372, "m"),
        (480, 372, "m"),
        (640, 372, "m"),
        (170, 520, "m"),
        (460, 525, "m"),
        (780, 520, "m"),
    ],
    "bathroom": [
        *((x, 342, "s") for x in (130, 200, 270, 480, 620, 690, 760, 830)),
        (640, 186, "m"),
        (790, 186, "m"),
        (60, 120, "h"),
        (925, 236, "h"),
        (250, 515, "m"),
        (700, 515, "m"),
    ],
    "wardrobe": [
        *((x, 134, "h") for x in (270, 400, 530, 660)),
        (300, 96, "m"),
        (600, 96, "m"),
        *((x, 430, "m") for x in (290, 460, 630)),
        (820, 330, "s"),
        (880, 330, "s"),
        (90, 515, "m"),
        (850, 515, "m"),
    ],
}


# How far from the wall things hang, and medium things stand, where it is not the usual.
HANG = {"wardrobe": 60}
# The bed is deep, and things lie on the cover in front of the pillows.
DEEP = {"bed": 340}


def rgb(color, by=1.0):
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], float) * by


def striped(color, axis, gap, start=0.0):
    """A fabric with pale bands across one direction of the room."""
    pale = rgb("#f6f1e4" if color != COLORS["white"] else "#8d8f96")
    base = rgb(color)

    def tint(spot):
        band = np.floor((spot[:, axis] - start) / gap) % 2 == 0
        return np.where(band[:, None], base, pale)

    tint.stripes = (axis, gap, start, pale)
    return tint


def base(view):
    """The wall a view shows: "bed 2" is the bed wall of the suite's second room."""
    return view.split()[0]


def stand(view, x, y, place):
    """Where a slot is in the room: the point a thing stands on, or hangs from."""
    view = base(view)
    if place != "h" and y > 440:  # on the floor, nearer the further down the picture
        deep = WALL - (y - 440) * 5
        return np.array([(x - 480) * deep / WALL, FLOOR, deep])
    if place == "h":
        deep = WALL - HANG.get(view, 16)
    else:
        deep = WALL - DEEP.get(view, 60) if place == "m" else WALL - 60
    return np.array([x - 480.0, y - 250.0, deep])


def parts(kind, color, stripes, at):
    """The solids a thing is made of, in the room. `at` is its foot, or its hook."""
    _, h, place, _ = KINDS[kind]
    foot = at + (0, h, 0) if place == "h" else at
    main, dark = rgb(color), rgb(color, 0.62)
    ink, pale, metal = rgb("#26282d"), rgb("#f4f1e8"), rgb("#b9bec4")
    out = []

    def p(x, up, z=0.0):
        return foot + (x, -up, z)

    def slab(x0, u0, z0, x1, u1, z1, tint=main):
        out.append((box, p(x0, u0, z0), p(x1, u1, z1), tint))

    def bar(a, b, radius, tint=main):
        out.append((rod, p(*a), p(*b), radius, tint))

    def tin(x, z, u0, u1, wide, narrow, tint=main):
        spot = p(x, 0, z)
        out.append(
            (can, spot[0], spot[2], foot[1] - u0, foot[1] - u1, wide, narrow, tint)
        )

    def blob(x, up, z, rx, ry, rz, tint=main):
        out.append((egg, p(x, up, z), (rx, ry, rz), tint))

    def bands(axis, gap):
        return striped(color, axis, gap, foot[axis]) if stripes else main

    if kind == "toothbrush":
        tin(0, 0, 0, 34, 12, 14, rgb("#dfe7ea"))
        bar((-3, 6, 0), (7, 56, 0), 2.6)
        slab(3, 52, -3, 12, 62, 3, pale)
    elif kind == "bottle":
        tin(0, 0, 0, 54, 14, 14)
        tin(0, 0, 18, 38, 14.6, 14.6, pale)
        tin(0, 0, 54, 60, 14, 6)
        tin(0, 0, 60, 70, 6, 6, rgb("#d9d9d9"))
    elif kind == "mug":
        tin(-5, 0, 0, 40, 16, 17)
        tin(-5, 0, 40, 40.5, 14, 14, rgb(color, 0.45))
        for a, b in (
            ((11, 30, 0), (20, 26, 0)),
            ((20, 26, 0), (20, 14, 0)),
            ((20, 14, 0), (11, 9, 0)),
        ):
            bar(a, b, 3)
    elif kind == "phone":
        slab(-17, 0, -3, 17, 60, 3)
        slab(-14, 5, -4.5, 14, 55, -3, rgb("#1c2733"))
    elif kind == "sunglasses":
        for x in (-17, 17):
            blob(x, 12, 0, 14, 12, 2.5)
            blob(x, 12, -1.2, 11, 9, 2.5, rgb("#2b3138"))
            bar((x * 1.75, 16, 2), (x * 1.85, 14, 36), 1.8)
        bar((-5, 17, 0), (5, 17, 0), 2.2)
    elif kind == "passport":
        slab(-20, 0, -3, 20, 52, 3)
        bar((0, 32, -3), (0, 32, -3), 7, rgb("#e9d9a0"))
        slab(-10, 10, -4, 10, 13, -3, rgb("#e9d9a0"))
    elif kind == "charger":
        slab(-29, 0, -9, -5, 22, 9)
        for x in (-22, -12):
            bar((x, 22, 0), (x, 34, 0), 1.6, metal)
        for a, b in (
            ((-5, 8, 0), (8, 4, -6)),
            ((8, 4, -6), (20, 4, 6)),
            ((20, 4, 6), (29, 4, -4)),
        ):
            bar(a, b, 2.4)
    elif kind == "notepad":
        slab(-27, 0, -4, 13, 30, 4, pale)
        slab(-27, 24, -5, 13, 30, 5)
        for line in (7, 12, 17):
            slab(-21, line, -4.6, 7, line + 1, -4, rgb("#9aa6b8"))
        for ring in range(-23, 12, 7):
            bar((ring, 29, -5), (ring, 31, -5), 1.2, metal)
        bar((20, 3, -3), (27, 29, 0), 2.6)
    elif kind == "remote":
        slab(-12, 0, -4, 12, 62, 4)
        for row in range(4):
            for x in (-5, 5):
                bar((x, 14 + row * 10, -4), (x, 14 + row * 10, -4), 2.4, rgb("#e8e8e8"))
        bar((0, 55, -4), (0, 55, -4), 3, rgb("#d0342c"))
    elif kind == "book":
        slab(-30, 2, -21, 32, 34, 3, pale)
        slab(-32, 0, -23, 31, 2, 4)
        slab(-32, 34, -23, 31, 36, 4)
        slab(-32, 0, -23, -27, 36, 4)
        slab(-32, 0, -24, 31, 36, -22)
        slab(-18, 22, -25, 18, 28, -24, pale)
        slab(-10, 8, -25, 10, 11, -24, pale)
    elif kind == "wallet":
        slab(-24, 0, -5, 24, 30, 5)
        slab(-24, 18, -6, 24, 19.5, -5, dark)
        slab(11, 13, -7, 19, 22, -5, rgb("#d9b24a"))
    elif kind == "towel":
        for layer in range(3):
            slab(
                -55 + layer,
                layer * 16.5,
                -34,
                55 - layer,
                layer * 16.5 + 15,
                34,
                bands(0, 11),
            )
    elif kind == "laptop":
        slab(-60, 0, -40, 60, 5, 34)
        slab(-48, 5, -30, 48, 5.6, 6, rgb("#3a4654"))
        slab(-60, 5, 34, 60, 74, 38)
        slab(-48, 16, 32.5, 48, 63, 34, rgb("#9fc2e6"))
    elif kind == "backpack":
        slab(-44, 0, -20, 44, 92, 20)
        bar((-26, 92, 0), (26, 92, 0), 19)
        slab(-32, 8, -27, 32, 50, -20, dark)
        for a, b in (
            ((-12, 108, 0), (-8, 116, 0)),
            ((-8, 116, 0), (8, 116, 0)),
            ((8, 116, 0), (12, 108, 0)),
        ):
            bar(a, b, 3, ink)
    elif kind == "shoes":
        for x in (-40, 14):
            slab(x - 14, 0, -13, x + 40, 6, 13, pale)
            bar((x - 2, 18, 0), (x + 28, 15, 0), 12)
            tin(x - 2, 0, 6, 46, 13, 12)
            tin(x - 2, 0, 46, 46.5, 10, 10, ink)
    elif kind == "hat":
        tin(0, 0, 0, 5, 52, 51, dark)
        tin(0, 0, 5, 50, 31, 26, bands(1, 9))
    elif kind == "kettle":
        tin(0, 0, 0, 7, 33, 33, ink)
        tin(0, 0, 7, 70, 31, 23)
        tin(0, 0, 70, 76, 23, 16, ink)
        bar((0, 80, 0), (0, 80, 0), 6, ink)
        bar((-24, 46, 0), (-39, 64, 0), 5)
        for a, b in (
            ((22, 64, 0), (37, 60, 0)),
            ((37, 60, 0), (37, 26, 0)),
            ((37, 26, 0), (28, 16, 0)),
        ):
            bar(a, b, 4, ink)
    elif kind == "hair dryer":
        bar((-26, 56, 0), (22, 56, 0), 19)
        slab(22, 42, -14, 48, 70, 14, ink)
        bar((-16, 40, 0), (-8, 8, 0), 9)
        bar((-8, 8, 0), (-8, 2, 0), 9, dark)
    elif kind == "headphones":
        arc = [
            (34 * np.cos(a), 44 + 30 * np.sin(a), 0) for a in np.linspace(0, np.pi, 9)
        ]
        for a, b in pairwise(arc):
            bar(a, b, 3.5, ink)
        for x in (-33, 33):
            bar((x, 14, 0), (x, 34, 0), 13)
    elif kind == "umbrella":
        out.append((rod, p(-36, 17, 0), p(48, 17, 0), 14, bands(0, 12)))
        bar((48, 17, 0), (63, 17, 0), 3, metal)
        for a, b in (((-50, 17, 0), (-60, 17, 0)), ((-60, 17, 0), (-62, 8, 0))):
            bar(a, b, 4.5, ink)
    elif kind == "slippers":
        for x in (-25, 25):
            slab(x - 17, 0, -34, x + 17, 5, 34, rgb("#e9e2d0"))
            blob(x, 5, -16, 18, 13, 20)
    else:
        cloth = bands(1, 16)
        wide = {"jacket": 42, "shirt": 38, "bathrobe": 45, "tote bag": 45}[kind]
        if kind == "tote bag":
            arc = [
                (22 * np.cos(a), h - 52 + 46 * np.sin(a), 0)
                for a in np.linspace(0, np.pi, 9)
            ]
            for a, b in pairwise(arc):
                bar(a, b, 3, ink)
            out.append((box, p(-wide, 0, -10), p(wide, h - 50, 10), cloth))
        else:
            bar((-wide, h - 12, 0), (wide, h - 12, 0), 3, rgb("#8a6a44"))  # hanger
            bar((0, h - 12, 0), (0, h, 0), 2, metal)
            out.append((box, p(-wide, 0, -10), p(wide, h - 14, 10), cloth))
            reach = {"jacket": 0.55, "shirt": 0.3, "bathrobe": 0.6}[kind] * h
            for side in (-1, 1):
                out.append(
                    (
                        rod,
                        p(side * (wide - 4), h - 26, 0),
                        p(side * (wide + 8), h - 26 - reach, 0),
                        12,
                        cloth,
                    )
                )
            if kind == "shirt":
                slab(-14, h - 22, -12, 14, h - 12, 10, pale)
                slab(-1.5, 0, -11.5, 1.5, h - 22, -10, pale)
            elif kind == "jacket":
                slab(-3, 0, -12, 3, h - 14, -10, dark)
                for x in (-30, 12):
                    slab(x, 22, -12, x + 18, 46, -10, dark)
            else:
                slab(-wide - 1, h * 0.48, -12, wide + 1, h * 0.54, 11, dark)
                slab(-10, h - 60, -12, 10, h - 14, -10, pale)
    return out


def corners(part):
    """Points that bound one solid."""
    kind = part[0]
    if kind is box:
        low, high = part[1], part[2]
        return [
            (x, y, z)
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
    if kind is egg:
        middle, radii = np.asarray(part[1]), np.asarray(part[2])
        return [middle + radii * (i, j, 0) for i in (-1, 1) for j in (-1, 1)]
    if kind is rod:
        a, b, r = part[1], part[2], part[3]
        return [end + (i, j, 0) for end in (a, b) for i in (-r, r) for j in (-r, r)]
    _, x, z, foot, top, wide, narrow, _ = part
    r = max(wide, narrow)
    return [(x + i, y, z - r) for i in (-r, r) for y in (foot, top)] + [
        (x + i, foot, z + r) for i in (-r, r)
    ]


BOUNDS = {}


def depth(item):
    """How far from the eye a thing is."""
    return float(stand(item["view"], item["x"], item["y"], KINDS[item["kind"]][2])[2])


def bounds(item):
    """The rectangle a thing covers in its picture."""
    key = (item["kind"], item["view"], item["x"], item["y"])
    if key not in BOUNDS:
        place = KINDS[item["kind"]][2]
        made = parts(
            item["kind"],
            "#000000",
            False,
            stand(item["view"], item["x"], item["y"], place),
        )
        points = np.array([c for part in made for c in corners(part)], float)
        spots = points[:, :2] / points[:, 2:] * FOCAL + MIDDLE
        BOUNDS[key] = (*spots.min(axis=0), *spots.max(axis=0))
    left, top, right, base = BOUNDS[key]
    return (float(left), float(top), float(right), float(base))


def planks(color, wide):
    base = rgb(color)

    def tint(spot):
        board = np.floor(spot[:, 0] / wide)
        along = np.floor((spot[:, 2] + board * 173) / 420)
        seam = (np.abs(spot[:, 0] / wide - board - 0.5) > 0.47) | (
            np.abs((spot[:, 2] + board * 173) / 420 - along - 0.5) > 0.495
        )
        tone = 0.93 + 0.14 * ((board * 7 + along * 13) % 5) / 4
        return base * np.where(seam, 0.72, tone)[:, None]

    return tint


def tiles(color, size, grout=0.8):
    base = rgb(color)

    def tint(spot):
        lines = (np.abs(spot[:, 0] / size % 1 - 0.5) > 0.47) | (
            np.abs((spot[:, 1] + spot[:, 2]) / size % 1 - 0.5) > 0.47
        )
        return base * np.where(lines, grout, 1.0)[:, None]

    return tint


def shell(canvas, depth, wall, floor):
    box(canvas, depth, (-SIDE, CEILING, WALL), (SIDE, FLOOR, WALL + 10), wall)
    wing = wall if callable(wall) else rgb("#000000") + np.asarray(wall) * 0.93
    box(canvas, depth, (-SIDE - 10, CEILING, 1), (-SIDE, FLOOR, WALL), wing)
    box(canvas, depth, (SIDE, CEILING, 1), (SIDE + 10, FLOOR, WALL), wing)
    box(canvas, depth, (-SIDE, CEILING - 10, 1), (SIDE, CEILING, WALL), rgb("#f3f0e8"))
    box(canvas, depth, (-SIDE, FLOOR, 1), (SIDE, FLOOR + 10, WALL), floor)


def skirting(canvas, depth, color="#efe9dc"):
    box(canvas, depth, (-SIDE, FLOOR - 14, WALL - 4), (SIDE, FLOOR, WALL), rgb(color))
    for side in (-1, 1):
        box(
            canvas,
            depth,
            (side * SIDE, FLOOR - 14, 1),
            (side * (SIDE - 4), FLOOR, WALL),
            rgb(color),
        )


def desk(c, z):
    wood, deep = rgb("#9a6b43"), rgb("#7d5535")
    shell(c, z, rgb("#d9cdb8"), planks("#b98f63", 70))
    skirting(c, z)
    box(c, z, (-440, -190, WALL - 3), (-330, 50, WALL), rgb("#bfe0f2"))  # window
    for a, b in (
        ((-446, -196), (-324, -190)),
        ((-446, 50), (-324, 58)),
        ((-446, -196), (-440, 58)),
        ((-330, -196), (-324, 58)),
        ((-388, -190), (-383, 50)),
    ):
        box(c, z, (a[0], a[1], WALL - 9), (b[0], b[1], WALL), rgb("#f4f1ea"))
    for x in (-452, -326):
        for fold in range(4):
            rod(
                c,
                z,
                (x + fold * 9, -200, WALL - 22),
                (x + fold * 9, 80, WALL - 22),
                7,
                rgb("#8b5d6b"),
            )
    box(c, z, (-290, -54, WALL - 105), (250, -40, WALL), wood)  # shelf
    box(c, z, (-310, 88, WALL - 150), (270, 106, WALL), wood)  # desk top
    for x in (-304, 248):
        for deepness in (WALL - 146, WALL - 22):
            box(c, z, (x, 106, deepness), (x + 18, FLOOR, deepness + 18), deep)
    box(c, z, (80, 106, WALL - 144), (246, 150, WALL - 10), rgb("#8a5f3b"))
    rod(c, z, (163, 128, WALL - 146), (163, 128, WALL - 146), 6, rgb("#d9b24a"))
    box(c, z, (-230, -18, WALL - 26), (-60, 74, WALL - 18), rgb("#15181d"))  # tv
    box(c, z, (-224, -12, WALL - 27), (-66, 68, WALL - 26), rgb("#232a35"))
    box(c, z, (-155, 74, WALL - 34), (-135, 88, WALL - 14), rgb("#15181d"))
    can(c, z, -20, WALL - 40, 88, 82, 16, 14, rgb("#6b5a3c"))  # lamp
    rod(c, z, (-20, 82, WALL - 40), (-20, 40, WALL - 40), 2.5, rgb("#3a3530"))
    can(c, z, -20, WALL - 40, 42, 2, 32, 20, rgb("#f6e6b4"))
    for x in (310, 370):
        rod(c, z, (x, -105, WALL), (x, -105, WALL - 12), 5, rgb("#b9a36a"))
    seat, back = rgb("#5c6f88"), rgb("#6c82a0")  # chair
    box(c, z, (-70, 140, WALL - 250), (40, 152, WALL - 150), seat)
    box(c, z, (-70, 98, WALL - 258), (40, 140, WALL - 248), back)
    for x in (-66, 32):
        for deepness in (WALL - 254, WALL - 158):
            box(c, z, (x, 152, deepness), (x + 6, FLOOR, deepness + 6), rgb("#33302c"))


def bed(c, z):
    shell(c, z, rgb("#cfd6cf"), planks("#b98f63", 70))
    skirting(c, z)
    box(c, z, (-96, -196, WALL - 8), (96, -76, WALL), rgb("#8a6a44"))  # picture
    box(c, z, (-84, -184, WALL - 9), (84, -88, WALL - 8), rgb("#e9e3d2"))
    for x, tall, wide in ((-30, 56, 46), (30, 44, 40)):
        can(c, z, x, WALL - 8.5, -96, -96 - tall, wide, 1, rgb("#7fa58a"))
    box(c, z, (-250, -60, WALL - 16), (250, 150, WALL), rgb("#7d5535"))  # headboard
    box(c, z, (-258, 165, WALL - 330), (258, FLOOR, WALL - 16), rgb("#5a4630"))
    box(c, z, (-262, 142, WALL - 336), (262, 166, WALL - 16), rgb("#f6f4ee"))
    box(c, z, (-266, 139, WALL - 340), (266, 176, WALL - 170), rgb("#7c8fa8"))
    for x in (-125, 125):
        rod(
            c, z, (x - 72, 122, WALL - 40), (x + 72, 122, WALL - 40), 21, rgb("#ffffff")
        )
    for x in (-450, 290):
        box(c, z, (x, 102, WALL - 110), (x + 160, FLOOR, WALL), rgb("#8a5f3b"))
        box(c, z, (x + 4, 144, WALL - 111), (x + 156, 147, WALL - 110), rgb("#5a3d24"))
        for y in (124, 168):
            rod(
                c,
                z,
                (x + 80, y, WALL - 112),
                (x + 80, y, WALL - 112),
                5,
                rgb("#d9b24a"),
            )
    for x in (-370, 370):  # wall lights
        rod(c, z, (x, 0, WALL), (x, 0, WALL - 22), 3, rgb("#8a8172"))
        can(c, z, x, WALL - 24, 12, -22, 14, 22, rgb("#f6e6b4"))


def bathroom(c, z):
    shell(c, z, tiles("#dfeaea", 60, 0.88), tiles("#8f9aa0", 150, 0.84))
    box(c, z, (-186, -186, WALL - 8), (66, 56, WALL), rgb("#f5f5f5"))  # mirror
    box(
        c,
        z,
        (-178, -178, WALL - 9),
        (58, 48, WALL - 8),
        lambda spot: (
            rgb("#c4dde6")
            * (1 + 0.1 * (np.abs((spot[:, 0] + spot[:, 1] + 60) / 90 % 2 - 1) < 0.12))[
                :, None
            ]
        ),
    )
    box(c, z, (-390, 92, WALL - 150), (374, 106, WALL), rgb("#f4f2ee"))  # counter
    box(c, z, (-370, 106, WALL - 140), (358, FLOOR - 12, WALL), rgb("#6f7f86"))
    box(c, z, (-1, 106, WALL - 141), (1, FLOOR - 12, WALL - 140), rgb("#4f5c62"))
    for x in (-40, 40):
        rod(c, z, (x, 130, WALL - 142), (x, 150, WALL - 142), 2.5, rgb("#c9ced2"))
    can(c, z, -90, WALL - 76, 92.4, 92, 50, 50, rgb("#cdd5d9"))  # basin
    can(c, z, -90, WALL - 76, 92.3, 91.8, 40, 40, rgb("#aab4b9"))
    rod(c, z, (-90, 92, WALL - 16), (-90, 62, WALL - 16), 4, rgb("#b4bcc0"))
    rod(c, z, (-90, 62, WALL - 16), (-90, 64, WALL - 52), 4, rgb("#b4bcc0"))
    box(c, z, (90, -64, WALL - 105), (380, -52, WALL), rgb("#f4f2ee"))  # shelf
    for x, y in ((-420, -138), (445, -22)):
        rod(c, z, (x, y, WALL), (x, y, WALL - 14), 5, rgb("#b8bec2"))


def wardrobe(c, z):
    wood, inner, edge = rgb("#8a5f3b"), rgb("#4a3524"), rgb("#a87a4e")
    shell(c, z, rgb("#d9cdb8"), planks("#b98f63", 70))
    skirting(c, z)
    front = WALL - 130
    box(c, z, (-290, -220, WALL - 4), (260, 170, WALL), inner)  # back
    for x in (-290, 244):
        box(c, z, (x, -220, front), (x + 16, FLOOR, WALL), wood)
    box(c, z, (-290, -236, front), (260, -220, WALL), wood)
    box(c, z, (-274, 180, front), (244, FLOOR, WALL), edge)
    box(c, z, (-274, -154, front + 8), (244, -142, WALL), edge)  # top shelf
    rod(
        c, z, (-274, -120, WALL - 60), (244, -120, WALL - 60), 4, rgb("#c9ccd1")
    )  # rail
    box(
        c, z, (-298, -236, front - 150), (-290, FLOOR, front), rgb("#9a6b43")
    )  # open doors
    box(c, z, (260, -236, front - 150), (268, FLOOR, front), rgb("#9a6b43"))
    box(c, z, (310, 80, WALL - 120), (440, FLOOR, WALL), rgb("#6f6f73"))  # safe
    rod(c, z, (375, 135, WALL - 122), (375, 135, WALL - 122), 14, rgb("#2c2d30"))
    box(c, z, (320, -100, WALL - 5), (430, 40, WALL), rgb("#8a6a44"))  # notice
    box(
        c,
        z,
        (326, -94, WALL - 6),
        (424, 34, WALL - 5),
        lambda spot: (
            rgb("#f1ead6")
            * np.where(
                (np.abs(spot[:, 1] % 18 - 9) < 1.2) & (np.abs(spot[:, 0] - 375) < 40),
                0.66,
                1.0,
            )[:, None]
        ),
    )


ROOMS = {"desk": desk, "bed": bed, "bathroom": bathroom, "wardrobe": wardrobe}
EMPTY, THUMBS = {}, {}


def empty(view):
    """A wall with its furniture and nothing lying on it, traced once."""
    view = base(view)
    if view not in EMPTY:
        canvas = np.zeros((HEIGHT * FINE, WIDTH * FINE, 3), np.float32)
        depth = np.full(canvas.shape[:2], np.inf, np.float32)
        ROOMS[view](canvas, depth)
        EMPTY[view] = canvas, depth
    return EMPTY[view]


def lay(canvas, depth, made, place, at):
    """Trace a thing's solids, after the shadow it throws on what it rests against."""
    points = np.array([c for part in made for c in corners(part)], float)
    low, high = points.min(axis=0), points.max(axis=0)
    if place == "h":
        middle = ((low[0] + high[0]) / 2 + 8, (low[1] + high[1]) / 2 + 8)
        shadow(
            canvas,
            depth,
            2,
            at[2] + 16 if abs(at[2] + 16 - WALL) < 1 else WALL - 4,
            middle,
            ((high[0] - low[0]) / 2 + 4, (high[1] - low[1]) / 2),
            0.3,
        )
    else:
        middle = ((low[0] + high[0]) / 2 + 5, (low[2] + high[2]) / 2)
        shadow(
            canvas,
            depth,
            1,
            at[1],
            middle,
            ((high[0] - low[0]) / 2 + 6, (high[2] - low[2]) / 2 + 8),
        )
    for trace, *rest in made:
        trace(canvas, depth, *rest)


def seen(state, wall=None):
    """Which thing shows at every pixel of a wall: its index in the room's items, or -1."""
    wall = wall or state["view"]
    _, far = empty(wall)
    canvas, depth = np.zeros((*far.shape, 3), np.float32), far.copy()
    owner = np.full(far.shape, -1, np.int16)
    for index, item in enumerate(state["items"]):
        if item["view"] != wall or item["packed"]:
            continue
        place = KINDS[item["kind"]][2]
        at = stand(item["view"], item["x"], item["y"], place)
        before = depth.copy()
        for trace, *rest in parts(item["kind"], "#000000", False, at):
            trace(canvas, depth, *rest)
        owner[depth < before] = index
    return owner[::FINE, ::FINE]


def thumb(kind, color, stripes):
    """A thing on its own, cut out for the suitcase."""
    key = (kind, color, stripes)
    if key not in THUMBS:
        _, h, place, _ = KINDS[kind]
        at = np.array([0.0, -h / 2 if place == "h" else h / 2, 1000.0])
        made = parts(kind, COLORS[color], stripes, at)
        canvas = np.empty((HEIGHT * FINE, WIDTH * FINE, 3), np.float32)
        canvas[:] = rgb("#b7a78d")
        depth = np.full(canvas.shape[:2], np.inf, np.float32)
        for trace, *rest in made:
            trace(canvas, depth, *rest)
        points = np.array([c for part in made for c in corners(part)], float)
        spots = (points[:, :2] / points[:, 2:] * FOCAL + MIDDLE) * FINE
        x0, y0 = np.floor(spots.min(axis=0)).astype(int)
        x1, y1 = np.ceil(spots.max(axis=0)).astype(int)
        cut = Image.fromarray(canvas[y0:y1, x0:x1].astype(np.uint8))
        k = min(104 / cut.width, 104 / cut.height, 1) / 2
        THUMBS[key] = cut.resize(
            (
                max(1, round(cut.width * k * 2 / FINE)),
                max(1, round(cut.height * k * 2 / FINE)),
            ),
            Image.Resampling.LANCZOS,
        )
    return THUMBS[key]


def draw(state):
    """The wall the guest is facing, with the open suitcase along the bottom."""
    from worlds import walkthrough

    if walkthrough.enabled:
        from . import walk

        return walk.draw(state)
    room, far = empty(state["view"])
    canvas, depth = room.copy(), far.copy()
    here = [i for i in state["items"] if i["view"] == state["view"] and not i["packed"]]
    for item in sorted(
        here, key=lambda i: -stand(i["view"], i["x"], i["y"], KINDS[i["kind"]][2])[2]
    ):
        place = KINDS[item["kind"]][2]
        at = stand(item["view"], item["x"], item["y"], place)
        made = parts(item["kind"], COLORS[item["color"]], item["striped"], at)
        lay(canvas, depth, made, place, at)
    image = Image.fromarray(canvas.astype(np.uint8)).resize(
        (WIDTH, HEIGHT), Image.Resampling.LANCZOS
    )
    return suitcase(image, state)


def suitcase(image, state):
    d = ImageDraw.Draw(image)
    d.rectangle((0, ROOM, WIDTH, HEIGHT), fill="#2b2622")
    d.rounded_rectangle(
        (8, ROOM + 8, WIDTH - 8, HEIGHT - 8),
        10,
        fill="#b7a78d",
        outline="#6d5f50",
        width=2,
    )
    d.text(
        (22, ROOM + 20), state.get("bag", "Suitcase"), font=sans(13, True), fill="#3b332c", anchor="lm"
    )
    views, space = state.get("views", VIEWS), state.get("space", 14)
    number = views.index(state["view"]) + 1
    d.text(
        (WIDTH - 22, ROOM + 20),
        f"Wall {number} of {len(views)}",
        font=sans(13),
        fill="#3b332c",
        anchor="rm",
    )
    for item in state["items"]:
        if item["packed"]:
            cut = thumb(item["kind"], item["color"], item["striped"])
            if space > 14:  # a fuller suitcase shows its things smaller
                k = pitch(space) / 60
                cut = cut.resize(
                    (max(1, round(cut.width * k)), max(1, round(cut.height * k))),
                    Image.Resampling.LANCZOS,
                )
            image.paste(
                cut,
                (
                    round(cell(item["packed"], space) - cut.width / 2),
                    ROOM + 64 - cut.height // 2,
                ),
            )
    return image


def pitch(space=14):
    """How far apart things sit in a suitcase that holds this many."""
    return 60 if space <= 14 else 840 / (space - 1)


def cell(place, space=14):
    """Where the n-th thing in the suitcase sits along the strip."""
    return 60 + (place - 1) * pitch(space)
