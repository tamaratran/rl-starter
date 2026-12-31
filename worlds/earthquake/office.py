"""The four walls of a small office, built from the same solids as the hotel room.

Loose things are drawn inside `prop(...)`: the walk-through moves them when the floor shakes
(`quake.py`). `skin(...)` names the material the walk-through gives a solid.
"""

from contextlib import contextmanager

from worlds.hotelroom import scene
from worlds.hotelroom.scene import CEILING, FLOOR, WALL, rgb, shell, skirting, tiles

VIEWS = ("workstation", "sofa", "kitchenette", "storage")
# Furniture stands at the heights of the hotel room's, so things lie in the same places.
SEAT = ((330, 372), (480, 372), (640, 372))
SLOTS = dict(zip(VIEWS, (list(scene.SLOTS[view]) for view in scene.VIEWS)))
# The sofa seat is lower and nearer the wall than the hotel bed's cover.
SLOTS["sofa"] = [
    (x, 392 if (x, y) in SEAT else y, place) for x, y, place in SLOTS["sofa"]
]
PAINT, CARPET = "#e7e4dc", "#565d66"
WHITE, STEEL, DARK = "#eceae5", "#9aa2a8", "#26292e"
OAK, WALNUT, TRIM = "#c49a6c", "#7a5438", "#d9d6cf"
# Level tops things can stand on or land on: (height, how far it reaches from the wall, left, right).
SUPPORT = {
    "workstation": [(-160, 95, -290, 250), (-54, 105, -290, 250), (88, 150, -340, 300)],
    "sofa": [(102, 110, -450, -290), (102, 110, 290, 450), (142, 336, -250, 250)],
    "kitchenette": [(-64, 105, 90, 380), (92, 150, -390, 374)],
    "storage": [(-154, 122, -274, 244), (180, 130, -274, 244), (80, 120, 310, 440)],
}
PROPS = {}  # every loose thing: its wall, how it moves and the point it moves about
TAG = scene.TAG = {}  # what the walk-through is told about the solids being drawn
NOW = [None]


@contextmanager
def tagged(**tags):
    kept = dict(TAG)
    TAG.update(tags)
    try:
        yield
    finally:
        TAG.clear()
        TAG.update(kept)


def skin(name):
    return tagged(skin=name)


def prop(name, kind, pivot, **spec):
    """Solids drawn inside move together. `pivot` is (x, y, distance from the wall)."""
    name = f"{NOW[0]} {name}"
    PROPS[name] = {"view": NOW[0], "kind": kind, "pivot": pivot, **spec}
    return tagged(motion=name)


def slab(c, z, x0, y0, x1, y1, near, far, color):
    """A box from (x0, y0) to (x1, y1), between two distances from the wall."""
    scene.box(c, z, (x0, y0, WALL - far), (x1, y1, WALL - near), rgb(color))


def bar(c, z, a, b, radius, color):
    """A rod between two (x, y, distance from the wall) points."""
    a, b = ((p[0], p[1], WALL - p[2]) for p in (a, b))
    scene.rod(c, z, a, b, radius, rgb(color))


def tin(c, z, x, d, foot, top, wide, narrow, color):
    scene.can(c, z, x, WALL - d, foot, top, wide, narrow, rgb(color))


def room(c, z, wall=PAINT):
    shell(c, z, rgb(wall), tiles(CARPET, 150, 0.9))
    skirting(c, z, TRIM)


def frame(c, z, name, x, y, w, h, art, edge=DARK):
    """A framed print on the wall, hung from its top."""
    with prop(name, "hung", (x + w / 2, y, 4), half=3, reach=h):
        slab(c, z, x, y, x + w, y + h, 0, 5, edge)
        with skin("paper"):
            slab(c, z, x + 7, y + 7, x + w - 7, y + h - 7, 5, 6, "#f4f1e8")
            slab(c, z, x + 16, y + 16, x + w - 16, y + h - 16, 6, 6.6, art)


def drawer(c, z, name, x0, y0, x1, y1, front, face, out=70):
    with prop(name, "drawer", ((x0 + x1) / 2, (y0 + y1) / 2, front), out=out):
        slab(c, z, x0 + 2, y0 + 2, x1 - 2, y1 - 2, front - 60, front, "#8d949a")
        slab(c, z, x0, y0, x1, y1, front, front + 3, face)
        with skin("steel"):
            bar(
                c,
                z,
                ((x0 + x1) / 2 - 22, y0 + 10, front + 6),
                ((x0 + x1) / 2 + 22, y0 + 10, front + 6),
                2.5,
                "#b9bec4",
            )


def plant(c, z, name, x, d, pot="#d8d2c6", tall=150):
    with prop(name, "topple", (x, FLOOR, d + 24), half=24):
        tin(c, z, x, d, FLOOR, FLOOR - 46, 20, 26, pot)
        with skin("leaf"):
            bar(c, z, (x, FLOOR - 46, d), (x, FLOOR - tall * 0.6, d), 3, "#4c6b3a")
            for dx, dy, dd, r in (
                (0, 1.0, 0, 30),
                (-26, 0.8, 8, 24),
                (24, 0.85, -6, 26),
                (-12, 0.62, -14, 22),
                (14, 0.6, 14, 22),
                (0, 0.75, 18, 20),
            ):
                scene.egg(
                    c,
                    z,
                    (x + dx, FLOOR - tall * dy, WALL - d - dd),
                    (r, r * 0.8, r * 0.8),
                    rgb("#3f7a46"),
                )


def workstation(c, z):
    room(c, z)
    with skin("glow"):  # the window, with a late afternoon outside
        slab(c, z, -470, -200, -330, 60, 0, 3, "#d6e8f6")
    for x0, y0, x1, y1 in (
        (-478, -208, -322, -200),
        (-478, 60, -322, 70),
        (-478, -208, -470, 70),
        (-330, -208, -322, 70),
        (-402, -200, -398, 60),
    ):
        slab(c, z, x0, y0, x1, y1, 0, 10, "#f1efea")
    slab(c, z, -484, 70, -316, 76, 0, 22, "#f1efea")  # sill
    with prop("blind", "swing", (-400, -200, 13), amp=5):
        for y in range(-196, -96, 11):
            slab(c, z, -468, y, -332, y + 7, 11, 15, "#f3f1ea")
    with skin("wood"):
        slab(c, z, -290, -160, 250, -152, 0, 95, OAK)  # upper shelf
        slab(c, z, -290, -54, 250, -44, 0, 105, OAK)  # shelf
        slab(c, z, -340, 88, 300, 100, 0, 150, OAK)  # desk top
    with skin("steel"):
        for x in (-270, 220):
            slab(c, z, x, -152, x + 6, -130, 0, 80, "#8f979d")
            slab(c, z, x, -44, x + 6, -18, 0, 90, "#8f979d")
        for x in (-334, 288):
            for d in (8, 138):
                slab(c, z, x, 100, x + 6, FLOOR, d, d + 6, "#2b2e33")
            slab(c, z, x, 100, x + 6, 106, 8, 144, "#2b2e33")
    slab(c, z, -328, 100, 288, 150, 6, 10, "#d7d4cd")  # modesty panel
    # books and binders on the upper shelf
    x = -276
    for i, (w, h, color) in enumerate(
        (
            (20, 62, "#b6413a"),
            (16, 56, "#2f5d8c"),
            (24, 66, "#e3ddd0"),
            (18, 60, "#3f7a59"),
            (22, 64, "#d09a3c"),
            (16, 52, "#5b4a7a"),
            (26, 66, "#26292e"),
            (26, 66, "#26292e"),
            (26, 66, "#e3ddd0"),
        )
    ):
        with (
            prop(f"book {i}", "fall", (x + w / 2, -160, 48), half=w / 2),
            skin("paper"),
        ):
            slab(c, z, x, -160 - h, x + w, -160, 14, 82, color)
            slab(
                c,
                z,
                x + 3,
                -160 - h + 10,
                x + w - 3,
                -160 - h + 22,
                82,
                82.6,
                "#f4f1e8",
            )
        x += w + (2 if i != 5 else 22)
    with prop("box", "fall", (190, -160, 50), half=30), skin("paper"):
        slab(c, z, 150, -206, 230, -160, 12, 88, "#b99367")
        slab(c, z, 150, -206, 230, -198, 11, 89, "#a8825a")
    plantpot = "#c8693f"
    with prop("fern", "fall", (80, -160, 46), half=16):
        tin(c, z, 80, 46, -160, -186, 13, 17, plantpot)
        with skin("leaf"):
            for dx, dy, r in ((0, -204, 20), (-16, -196, 15), (17, -198, 15)):
                scene.egg(
                    c, z, (80 + dx, dy, WALL - 46), (r, r * 0.75, r), rgb("#4f8a4b")
                )
    # pedestal with drawers
    slab(c, z, 130, 100, 280, FLOOR - 6, 14, 136, "#c9ccd0")
    for i, y in enumerate((106, 134, 162)):
        drawer(
            c, z, f"drawer {i}", 134, y, 276, y + (26 if i < 2 else 20), 136, "#e4e5e3"
        )
    with prop("monitor", "topple", (-145, 88, 62), half=10):
        with skin("plastic"):
            slab(c, z, -238, -34, -52, 68, 30, 40, "#15171b")
            bar(c, z, (-145, 60, 28), (-145, 86, 28), 7, "#2b2e33")
            slab(c, z, -190, 84, -100, 88, 12, 62, "#2b2e33")
        with skin("screen"):
            slab(c, z, -232, -28, -58, 60, 40, 41, "#3b6ea8")
    with prop("keyboard", "slide", (-145, 88, 105), reach=60), skin("plastic"):
        slab(c, z, -205, 83, -85, 88, 86, 124, "#2e3137")
        slab(c, z, -200, 82, -90, 83, 90, 120, "#484c54")
    with prop("mouse", "fall", (-50, 88, 105), half=4), skin("plastic"):
        scene.egg(c, z, (-50, 84, WALL - 105), (9, 5, 14), rgb("#2e3137"))
    with prop("pens", "fall", (-22, 88, 40), half=13):
        tin(c, z, -22, 40, 88, 58, 13, 13, "#3f6fb0")
        for dx, lean, color in (
            (-6, -5, "#e0a82e"),
            (2, 3, "#c8362e"),
            (6, 8, "#26292e"),
        ):
            bar(c, z, (-22 + dx, 62, 40), (-22 + dx + lean, 34, 40), 1.8, color)
    with prop("lamp", "topple", (-312, 88, 60), half=14):
        with skin("steel"):
            tin(c, z, -312, 44, 88, 82, 16, 16, "#2b2e33")
            bar(c, z, (-312, 82, 44), (-312, 10, 44), 2.5, "#2b2e33")
            bar(c, z, (-312, 10, 44), (-282, -8, 60), 2.5, "#2b2e33")
        tin(c, z, -278, 62, 6, -14, 20, 9, "#2b2e33")
        with skin("lamp"):
            tin(c, z, -278, 62, 7, 6, 15, 15, "#ffe7b8")
    with prop("papers", "slide", (55, 88, 60), reach=120), skin("paper"):
        for i, (dx, dd) in enumerate(((0, 0), (4, 6), (-3, 3))):
            slab(
                c,
                z,
                28 + dx,
                87 - i * 1.2,
                82 + dx,
                88 - i * 1.2,
                26 + dd,
                100 + dd,
                "#f6f4ee",
            )
    with skin("steel"):
        for x in (310, 370):  # coat hooks
            bar(c, z, (x, -105, 0), (x, -105, 12), 5, STEEL)
    frame(c, z, "print", 400, -40, 84, 110, "#6d8fa8")
    # swivel chair
    with prop("chair", "roll", (-15, FLOOR, 204), reach=300):
        with skin("fabric"):
            slab(c, z, -72, 132, 42, 148, 152, 256, "#2f3640")
            slab(c, z, -66, 30, 36, 124, 254, 268, "#2f3640")
        with skin("plastic"):
            for x in (-80, 42):
                slab(c, z, x, 104, x + 8, 110, 160, 240, "#1c1e22")
                bar(c, z, (x + 4, 110, 200), (x + 4, 140, 200), 3, "#1c1e22")
            bar(c, z, (-15, 124, 262), (-15, 148, 252), 5, "#1c1e22")
        with skin("steel"):
            bar(c, z, (-15, 148, 204), (-15, FLOOR - 10, 204), 6, STEEL)
        with skin("plastic"):
            for dx, dd in (
                (52, 0),
                (-52, 0),
                (16, 50),
                (16, -50),
                (-40, 32),
                (-40, -32),
            ):
                bar(
                    c,
                    z,
                    (-15, FLOOR - 10, 204),
                    (-15 + dx, FLOOR - 7, 204 + dd),
                    4,
                    "#1c1e22",
                )
                scene.egg(
                    c,
                    z,
                    (-15 + dx, FLOOR - 5, WALL - 204 - dd),
                    (5, 5, 5),
                    rgb("#111214"),
                )
    with prop("bin", "topple", (-420, FLOOR, 78), half=20), skin("steel"):
        tin(c, z, -420, 60, FLOOR, FLOOR - 56, 17, 21, "#3a3d42")
    plant(c, z, "plant", 440, 60, tall=170)


def sofa(c, z):
    cloth, cushion = "#56707e", "#63808f"
    room(c, z)
    with prop("whiteboard", "hung", (0, -200, 6), half=5, reach=140, wide=400):
        with skin("steel"):
            slab(c, z, -200, -200, 200, -70, 0, 8, "#b4bac0")
        with skin("screen"):
            slab(c, z, -192, -192, 192, -78, 8, 9, "#fbfbf8")
        for x, y, long, color in (
            (-160, -160, 150, "#2c63c4"),
            (-160, -132, 210, "#2c63c4"),
            (-160, -104, 110, "#c8362e"),
            (90, -150, 70, "#2f8f4e"),
        ):
            bar(c, z, (x, y, 9.5), (x + long, y, 9.5), 2.5, color)
        with skin("steel"):
            slab(c, z, -200, -70, 200, -64, 0, 22, "#b4bac0")  # pen tray
    with prop("sofa", "shift", (0, FLOOR, 176), reach=40):
        with skin("fabric"):
            slab(c, z, -258, 166, 258, FLOOR - 10, 16, 330, cloth)
            slab(c, z, -250, 142, -2, 166, 60, 336, cushion)
            slab(c, z, 2, 142, 250, 166, 60, 336, cushion)
            slab(c, z, -258, 30, 258, 166, 16, 60, cloth)
            for x in (-290, 258):  # arms
                slab(c, z, x, 96, x + 32, FLOOR - 10, 16, 336, cloth)
        with skin("wood"):
            for x in (-280, 272):
                for d in (30, 322):
                    slab(c, z, x, FLOOR - 10, x + 10, FLOOR, d, d + 10, WALNUT)
    for i, (x, color) in enumerate(((-216, "#d7b36a"), (176, "#b85c4a"))):
        with (
            prop(f"cushion {i}", "fall", (x + 20, 142, 82), half=12, lazy=True),
            skin("fabric"),
        ):
            slab(c, z, x, 86, x + 56, 142, 62, 84, color)
    for n, x in enumerate((-450, 290)):  # filing cabinets either side
        slab(c, z, x, 102, x + 160, FLOOR, 0, 108, "#b3b9be")
        with skin("wood"):
            slab(c, z, x - 2, 98, x + 162, 102, 0, 112, WALNUT)
        for i, y in enumerate((108, 148)):
            drawer(
                c, z, f"file {n}{i}", x + 6, y, x + 154, y + 36, 108, "#cfd4d8", out=90
            )
    with prop("clock", "hung", (370, -184, 4), half=4, reach=68):
        with skin("plastic"):
            scene.egg(c, z, (370, -150, WALL - 2), (34, 34, 4), rgb(DARK))
        scene.egg(c, z, (370, -150, WALL - 4), (30, 30, 4), rgb("#f7f5ee"))
        bar(c, z, (370, -150, 7), (370, -168, 7), 1.8, DARK)
        bar(c, z, (370, -150, 7), (384, -144, 7), 1.8, DARK)
    frame(c, z, "print a", -420, -170, 90, 120, "#c98b5c")
    frame(c, z, "print b", -310, -130, 70, 90, "#7d9c8a")
    with prop("floor lamp", "topple", (-470, FLOOR, 150), half=20, side=1):
        with skin("steel"):
            tin(c, z, -470, 130, FLOOR, FLOOR - 6, 22, 22, "#2b2e33")
            bar(c, z, (-470, FLOOR - 6, 130), (-470, -90, 130), 3, "#2b2e33")
        with skin("lamp"):
            tin(c, z, -470, 130, -80, -134, 30, 22, "#f4e3c0")


def kitchenette(c, z):
    shell(c, z, rgb("#e6e4dc"), tiles(CARPET, 150, 0.9))
    skirting(c, z, TRIM)
    scene.box(c, z, (-390, -40, WALL - 3), (374, 92, WALL), tiles("#eef0ec", 44, 0.86))
    slab(c, z, -186, -200, 66, -60, 0, 88, WHITE)  # wall cupboard
    with skin("pane"):
        slab(c, z, -180, -194, 60, -66, 86, 88.5, "#3a3d40")
    for n, (x0, x1, hinge) in enumerate(((-186, -60, -186), (-60, 66, 66))):
        with prop(f"door {n}", "door", (hinge, -130, 90), turn=1 if n else -1):
            slab(c, z, x0 + 1, -200, x1 - 1, -60, 88, 92, "#f2f0ea")
            with skin("steel"):
                x = x1 - 14 if n == 0 else x0 + 14
                bar(c, z, (x, -100, 95), (x, -76, 95), 2.5, STEEL)
    for i, (x, y, color) in enumerate(
        (
            (-150, -66, "#e9e2d2"),
            (-112, -66, "#e9e2d2"),
            (-20, -66, "#6f9bb3"),
            (22, -66, "#c96f4a"),
            (-140, -130, "#e9e2d2"),
            (-96, -130, "#d9b04f"),
            (0, -130, "#e9e2d2"),
            (36, -130, "#e9e2d2"),
        )
    ):
        with prop(f"dish {i}", "fall", (x, y, 50), half=10, after=0.9, clear=92):
            tin(c, z, x, 50, y, y - 30, 12, 15, color)
    slab(c, z, -184, -134, 64, -130, 2, 84, "#d9d6cf")  # cupboard shelf
    with skin("stone"):
        slab(c, z, -390, 92, 374, 106, 0, 150, "#4a4d52")  # counter
    slab(c, z, -370, 106, 358, FLOOR - 12, 0, 140, "#f0eee8")
    slab(c, z, -366, FLOOR - 12, 354, FLOOR, 0, 128, "#2b2e33")
    for n, (x0, x1) in enumerate(((-368, -190), (-186, -8), (-4, 174), (178, 356))):
        slab(c, z, x0, 110, x1, FLOOR - 14, 140, 143, "#e6e3dc")
        with skin("steel"):
            x = x1 - 16 if n % 2 == 0 else x0 + 16
            bar(c, z, (x, 124, 146), (x, 150, 146), 2.5, STEEL)
    with skin("steel"):
        tin(c, z, -90, 76, 92.4, 92, 50, 50, "#cdd5d9")  # sink
        tin(c, z, -90, 76, 92.3, 91.8, 40, 40, "#6f777d")
        bar(c, z, (-90, 92, 16), (-90, 56, 16), 4, "#c4cbd0")
        bar(c, z, (-90, 56, 16), (-90, 58, 56), 4, "#c4cbd0")
    with skin("wood"):
        slab(c, z, 90, -64, 380, -52, 0, 105, OAK)  # shelf
    with skin("steel"):
        for x in (110, 350):
            slab(c, z, x, -52, x + 6, -30, 0, 90, "#8f979d")
        for x, y in ((-420, -138), (445, -22)):  # hooks
            bar(c, z, (x, y, 0), (x, y, 14), 5, STEEL)
    with prop("microwave", "fall", (-290, 92, 70), half=40, lazy=True, after=1.4):
        with skin("steel"):
            slab(c, z, -356, 30, -224, 92, 14, 124, "#c9cdd1")
        with skin("screen"):
            slab(c, z, -350, 36, -262, 86, 124, 125, "#1b1d21")
        slab(c, z, -256, 36, -230, 86, 124, 125, "#2b2e33")
    with prop("coffee", "fall", (250, 92, 60), half=26, after=0.8):
        with skin("plastic"):
            slab(c, z, 220, 22, 280, 92, 20, 96, "#23252a")
            slab(c, z, 228, 60, 272, 88, 96, 98, "#111214")
        with skin("steel"):
            tin(c, z, 250, 70, 92, 62, 14, 17, "#d8dde0")
    for i, (x, color) in enumerate(((310, "#d95d39"), (338, "#f0ead8"))):
        with prop(f"jar {i}", "fall", (x, 92, 50), half=11):
            tin(c, z, x, 50, 92, 56, 12, 12, color)
            tin(c, z, x, 50, 56, 50, 13, 13, "#2b2e33")
    with prop("fridge", "shift", (-455, FLOOR, 70), reach=26):
        with skin("steel"):
            slab(c, z, -510, -110, -400, FLOOR - 4, 0, 130, "#d5d8db")
        slab(c, z, -510, -8, -400, -5, 130, 131, "#8f979d")
        with skin("steel"):
            bar(c, z, (-412, -90, 134), (-412, -24, 134), 3, "#8f979d")
            bar(c, z, (-412, 10, 134), (-412, 90, 134), 3, "#8f979d")
    with prop("exit", "swing", (-280, -236, 8), amp=22):
        for x in (-320, -240):
            bar(c, z, (x, CEILING, 8), (x, -200, 8), 1.2, "#8f979d")
        with skin("lamp"):
            slab(c, z, -336, -200, -224, -150, 3, 13, "#2f9f55")
        with skin("glow"):
            bar(c, z, (-312, -175, 14), (-262, -175, 14), 4, "#f4f6f2")
            bar(c, z, (-262, -175, 14), (-276, -187, 14), 3.5, "#f4f6f2")
            bar(c, z, (-262, -175, 14), (-276, -163, 14), 3.5, "#f4f6f2")
    with prop("cooler", "topple", (455, FLOOR, 96), half=26):
        slab(c, z, 425, 40, 485, FLOOR, 36, 96, "#e9e7e1")
        slab(c, z, 437, 84, 473, 120, 96, 98, "#b9bec4")
        with skin("glass"):
            tin(c, z, 455, 66, 40, -44, 27, 27, "#9cc7e6")
            tin(c, z, 455, 66, -44, -58, 27, 12, "#9cc7e6")


def storage(c, z):
    metal, inner, edge = "#7f8a92", "#3f464d", "#a3acb3"
    room(c, z)
    with skin("steel"):
        slab(c, z, -290, -220, 260, 170, 0, 4, inner)  # back of the coat bay
        for x in (-290, 244):
            slab(c, z, x, -220, x + 16, FLOOR, 0, 130, metal)
        slab(c, z, -290, -236, 260, -220, 0, 130, metal)
        slab(c, z, -274, 180, 244, FLOOR, 0, 130, edge)
        slab(c, z, -274, -154, 244, -142, 0, 122, edge)  # top shelf
        bar(c, z, (-274, -120, 60), (244, -120, 60), 4, "#d5d9dd")
    for i, (x, w, h, color) in enumerate(
        ((-250, 120, 60, "#b99367"), (120, 100, 52, "#a8825a"))
    ):
        with (
            prop(f"carton {i}", "fall", (x + w / 2, -154, 60), half=h / 2, lazy=i == 0),
            skin("paper"),
        ):
            slab(c, z, x, -154 - h, x + w, -154, 14, 106, color)
            slab(c, z, x + w / 2 - 6, -154 - h, x + w / 2 + 6, -154, 13, 107, "#d7c49a")
    slab(c, z, 310, 80, 440, FLOOR, 0, 120, "#cfd2d4")  # low cabinet
    with skin("wood"):
        slab(c, z, 306, 76, 444, 80, 0, 124, WALNUT)
    for n, (x0, x1, hinge) in enumerate(((312, 374, 312), (376, 438, 438))):
        with prop(f"door {n}", "door", (hinge, 130, 120), turn=-1 if n == 0 else 1):
            slab(c, z, x0, 84, x1, FLOOR - 6, 120, 123, "#e1e3e3")
            with skin("steel"):
                x = x1 - 10 if n == 0 else x0 + 10
                bar(c, z, (x, 118, 126), (x, 142, 126), 2.5, DARK)
    with prop("cork", "hung", (375, -100, 4), half=3, reach=140, wide=110):
        with skin("wood"):
            slab(c, z, 316, -104, 434, 44, 0, 4, WALNUT)
        slab(c, z, 322, -98, 428, 38, 4, 6, "#b58c5c")
        with skin("paper"):
            for x, y, color in (
                (332, -88, "#f7f3e2"),
                (384, -80, "#f4d35e"),
                (338, -24, "#c9e3f5"),
                (388, -18, "#f7f3e2"),
            ):
                slab(c, z, x, y, x + 36, y + 46, 6, 7, color)
    with prop("stack", "topple", (-390, FLOOR, 140), half=44):
        with skin("paper"):
            for i, (w, color) in enumerate(
                ((100, "#b99367"), (92, "#a8825a"), (84, "#c2a078"))
            ):
                slab(
                    c,
                    z,
                    -390 - w / 2,
                    FLOOR - 62 * (i + 1),
                    -390 + w / 2,
                    FLOOR - 62 * i - 2,
                    50,
                    50 + w * 0.9,
                    color,
                )
    with prop("extinguisher", "topple", (480, FLOOR, 44), half=14, side=-1):
        tin(c, z, 480, 30, FLOOR, FLOOR - 70, 13, 13, "#c8281f")
        tin(c, z, 480, 30, FLOOR - 70, FLOOR - 82, 13, 5, "#c8281f")
        with skin("plastic"):
            bar(c, z, (480, FLOOR - 82, 30), (492, FLOOR - 90, 30), 3, "#1c1e22")


def overhead(c, z):
    """The ceiling lamps and its loose tiles, measured from the first wall."""
    NOW[0] = "ceiling"
    for i, (x, d) in enumerate(((-240, 330), (240, 330), (-240, 900), (240, 900))):
        with prop(f"light {i}", "swing", (x, CEILING, d), amp=16, sway=True):
            with skin("steel"):
                for dx in (-70, 70):
                    bar(
                        c,
                        z,
                        (x + dx, CEILING, d),
                        (x + dx, CEILING + 46, d),
                        1.2,
                        "#8f979d",
                    )
                slab(
                    c,
                    z,
                    x - 90,
                    CEILING + 46,
                    x + 90,
                    CEILING + 56,
                    d - 16,
                    d + 16,
                    "#e9e7e1",
                )
            with skin("lamp"):
                slab(
                    c,
                    z,
                    x - 86,
                    CEILING + 56,
                    x + 86,
                    CEILING + 58,
                    d - 13,
                    d + 13,
                    "#fff3dc",
                )
    for i, (x, d) in enumerate(
        ((-60, 420), (150, 640), (-330, 760), (60, 980), (360, 520), (-200, 250))
    ):
        slab(
            c, z, x - 58, CEILING - 4, x + 58, CEILING + 1, d - 58, d + 58, "#2a2c2f"
        )  # the gap it leaves
        with prop(
            f"tile {i}",
            "fall",
            (x, CEILING + 4, d),
            half=3,
            loose=True,
            after=0.5 + 0.55 * i,
        ):
            slab(
                c,
                z,
                x - 60,
                CEILING + 1,
                x + 60,
                CEILING + 7,
                d - 60,
                d + 60,
                "#f0eee8",
            )


def walled(name, draw):
    def wall(c, z):
        NOW[0] = name
        draw(c, z)

    return wall


WALLS = {
    name: walled(name, draw)
    for name, draw in zip(VIEWS, (workstation, sofa, kitchenette, storage))
}
scene.ROOMS |= WALLS
scene.SLOTS |= SLOTS
scene.HANG["storage"] = scene.HANG["wardrobe"]
scene.DEEP["sofa"] = 110
