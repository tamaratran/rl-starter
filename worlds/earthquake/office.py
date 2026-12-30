"""The four walls of a small office, traced with the same solids as the hotel room."""

from worlds.hotelroom import scene
from worlds.hotelroom.scene import FLOOR, WALL, rgb, shell, skirting, tiles

VIEWS = ("workstation", "sofa", "kitchenette", "storage")
# Furniture stands at the heights of the hotel room's, so things lie in the same places.
SEAT = ((330, 372), (480, 372), (640, 372))
SLOTS = dict(zip(VIEWS, (list(scene.SLOTS[view]) for view in scene.VIEWS)))
# The sofa seat is lower and nearer the wall than the hotel bed's cover.
SLOTS["sofa"] = [(x, 392 if (x, y) in SEAT else y, place) for x, y, place in SLOTS["sofa"]]
PAINT, CARPET = "#dde3e7", "#6c7580"
WHITE, STEEL, DARK = "#eceae5", "#9aa2a8", "#30343a"


def room(c, z, wall=PAINT):
    shell(c, z, rgb(wall), tiles(CARPET, 150, 0.9))
    skirting(c, z, "#c9ced2")


def workstation(c, z):
    box, rod, can = scene.box, scene.rod, scene.can
    top, leg = rgb(WHITE), rgb(STEEL)
    room(c, z)
    box(c, z, (-440, -190, WALL - 3), (-330, 50, WALL), rgb("#bfe0f2"))  # window
    for a, b in (
        ((-446, -196), (-324, -190)),
        ((-446, 50), (-324, 58)),
        ((-446, -196), (-440, 58)),
        ((-330, -196), (-324, 58)),
    ):
        box(c, z, (a[0], a[1], WALL - 9), (b[0], b[1], WALL), rgb("#7f878d"))
    for y in range(-184, -90, 12):  # a blind, half drawn
        box(c, z, (-440, y, WALL - 14), (-330, y + 7, WALL - 10), rgb("#f3f1ea"))
    box(c, z, (-290, -54, WALL - 105), (250, -44, WALL), top)  # shelf
    for x in (-270, 220):
        box(c, z, (x, -44, WALL - 100), (x + 10, -14, WALL), leg)
    box(c, z, (-310, 88, WALL - 150), (270, 100, WALL), top)  # desk top
    for x in (-304, 256):
        box(c, z, (x, 100, WALL - 146), (x + 8, FLOOR, WALL - 8), leg)
    box(c, z, (96, 100, WALL - 140), (246, FLOOR - 8, WALL - 14), rgb("#b9c0c6"))
    for y in (118, 152):  # drawers
        box(c, z, (104, y, WALL - 142), (238, y + 26, WALL - 140), rgb("#d5dadd"))
        rod(c, z, (150, y + 13, WALL - 144), (192, y + 13, WALL - 144), 3, rgb(DARK))
    box(c, z, (-230, -22, WALL - 26), (-60, 70, WALL - 18), rgb("#15181d"))  # monitor
    box(c, z, (-224, -16, WALL - 27), (-66, 64, WALL - 26), rgb("#2c4a6e"))
    rod(c, z, (-145, 70, WALL - 24), (-145, 86, WALL - 24), 6, rgb(DARK))
    box(c, z, (-185, 85, WALL - 44), (-105, 88, WALL - 8), rgb(DARK))
    box(c, z, (-200, 84, WALL - 120), (-90, 88, WALL - 84), rgb("#3a3f46"))  # keyboard
    can(c, z, -20, WALL - 40, 88, 60, 13, 13, rgb("#3f6fb0"))  # pen pot
    for x, lean in ((-26, -5), (-18, 3), (-14, 8)):
        rod(c, z, (x, 62, WALL - 40), (x + lean, 36, WALL - 40), 1.8, rgb("#e0a82e"))
    for x in (310, 370):  # coat hooks
        rod(c, z, (x, -105, WALL), (x, -105, WALL - 12), 5, rgb(STEEL))
    seat = rgb("#2f3640")  # swivel chair
    box(c, z, (-72, 132, WALL - 256), (42, 146, WALL - 152), seat)
    box(c, z, (-66, 40, WALL - 266), (36, 126, WALL - 254), seat)
    rod(c, z, (-15, 146, WALL - 204), (-15, FLOOR - 8, WALL - 204), 6, rgb(STEEL))
    for dx, dz in ((52, 0), (-52, 0), (0, 52), (0, -52)):
        rod(
            c,
            z,
            (-15, FLOOR - 6, WALL - 204),
            (-15 + dx, FLOOR - 6, WALL - 204 + dz),
            5,
            rgb(DARK),
        )


def sofa(c, z):
    box, rod = scene.box, scene.rod
    cloth, cushion = rgb("#4f6b7a"), rgb("#5d7d8e")
    room(c, z)
    box(c, z, (-200, -200, WALL - 8), (200, -70, WALL), rgb("#aeb5ba"))  # whiteboard
    box(c, z, (-192, -192, WALL - 9), (192, -78, WALL - 8), rgb("#fbfbf8"))
    for x, y, long, color in (
        (-160, -160, 150, "#2c63c4"),
        (-160, -132, 210, "#2c63c4"),
        (-160, -104, 110, "#c8362e"),
        (90, -150, 70, "#2f8f4e"),
    ):
        rod(c, z, (x, y, WALL - 9.5), (x + long, y, WALL - 9.5), 2.5, rgb(color))
    box(c, z, (-200, -70, WALL - 22), (200, -64, WALL), rgb("#aeb5ba"))  # pen tray
    box(c, z, (-258, 166, WALL - 330), (258, FLOOR - 10, WALL - 16), cloth)  # sofa
    box(c, z, (-250, 142, WALL - 336), (250, 166, WALL - 60), cushion)
    box(c, z, (-258, 30, WALL - 60), (258, 166, WALL - 16), cloth)
    for x in (-290, 258):  # arms
        box(c, z, (x, 96, WALL - 336), (x + 32, FLOOR - 10, WALL - 16), cloth)
    for x in (-250, 242):
        for deep in (WALL - 326, WALL - 30):
            rod(c, z, (x, FLOOR - 10, deep), (x, FLOOR, deep), 5, rgb(DARK))
    for x in (-450, 290):  # filing cabinets either side
        box(c, z, (x, 102, WALL - 110), (x + 160, FLOOR, WALL), rgb("#aab1b7"))
        for y in (112, 152):
            box(
                c,
                z,
                (x + 6, y, WALL - 112),
                (x + 154, y + 32, WALL - 110),
                rgb("#c3c9ce"),
            )
            rod(
                c,
                z,
                (x + 60, y + 10, WALL - 114),
                (x + 100, y + 10, WALL - 114),
                3,
                rgb(DARK),
            )
    scene.egg(c, z, (370, -150, WALL - 2), (34, 34, 4), rgb(DARK))  # clock
    scene.egg(c, z, (370, -150, WALL - 4), (30, 30, 4), rgb("#f7f5ee"))
    rod(c, z, (370, -150, WALL - 7), (370, -168, WALL - 7), 1.8, rgb(DARK))
    rod(c, z, (370, -150, WALL - 7), (384, -144, WALL - 7), 1.8, rgb(DARK))


def kitchenette(c, z):
    box, rod, can = scene.box, scene.rod, scene.can
    shell(c, z, rgb("#e6e8e4"), tiles(CARPET, 150, 0.9))
    skirting(c, z, "#c9ced2")
    box(c, z, (-390, -40, WALL - 3), (374, 92, WALL), tiles("#f2f4f1", 44, 0.86))
    box(c, z, (-186, -200, WALL - 90), (66, -60, WALL), rgb(WHITE))  # wall cupboard
    box(c, z, (-61, -200, WALL - 91), (-59, -60, WALL - 90), rgb("#b8bdc0"))
    for x in (-74, -46):
        rod(c, z, (x, -100, WALL - 92), (x, -76, WALL - 92), 2.5, rgb(STEEL))
    box(c, z, (-390, 92, WALL - 150), (374, 106, WALL), rgb("#4a4f55"))  # counter
    box(c, z, (-370, 106, WALL - 140), (358, FLOOR - 12, WALL), rgb(WHITE))
    for x in (-188, -6, 176):
        box(c, z, (x, 106, WALL - 141), (x + 2, FLOOR - 12, WALL - 140), rgb("#b8bdc0"))
    for x in (-210, -30, 20, 200):
        rod(c, z, (x, 124, WALL - 142), (x, 148, WALL - 142), 2.5, rgb(STEEL))
    can(c, z, -90, WALL - 76, 92.4, 92, 50, 50, rgb("#cdd5d9"))  # sink
    can(c, z, -90, WALL - 76, 92.3, 91.8, 40, 40, rgb("#8f999f"))
    rod(c, z, (-90, 92, WALL - 16), (-90, 56, WALL - 16), 4, rgb("#b4bcc0"))
    rod(c, z, (-90, 56, WALL - 16), (-90, 58, WALL - 56), 4, rgb("#b4bcc0"))
    box(c, z, (90, -64, WALL - 105), (380, -52, WALL), rgb(WHITE))  # shelf
    for x in (110, 350):
        box(c, z, (x, -52, WALL - 90), (x + 8, -30, WALL), rgb(STEEL))
    for x, y in ((-420, -138), (445, -22)):  # hooks
        rod(c, z, (x, y, WALL), (x, y, WALL - 14), 5, rgb(STEEL))
    box(c, z, (-330, -150, WALL - 5), (-230, -76, WALL), rgb("#2f8f4e"))  # exit sign
    rod(c, z, (-310, -113, WALL - 6), (-262, -113, WALL - 6), 5, rgb("#f4f6f2"))
    rod(c, z, (-262, -113, WALL - 6), (-278, -129, WALL - 6), 4, rgb("#f4f6f2"))
    rod(c, z, (-262, -113, WALL - 6), (-278, -97, WALL - 6), 4, rgb("#f4f6f2"))


def storage(c, z):
    box, rod = scene.box, scene.rod
    metal, inner, edge = rgb("#8d969d"), rgb("#4d545b"), rgb("#aab2b8")
    room(c, z)
    front = WALL - 130
    box(c, z, (-290, -220, WALL - 4), (260, 170, WALL), inner)  # back of the coat bay
    for x in (-290, 244):
        box(c, z, (x, -220, front), (x + 16, FLOOR, WALL), metal)
    box(c, z, (-290, -236, front), (260, -220, WALL), metal)
    box(c, z, (-274, 180, front), (244, FLOOR, WALL), edge)
    box(c, z, (-274, -154, front + 8), (244, -142, WALL), edge)  # top shelf
    rod(c, z, (-274, -120, WALL - 60), (244, -120, WALL - 60), 4, rgb("#d5d9dd"))
    box(c, z, (310, 80, WALL - 120), (440, FLOOR, WALL), rgb("#c9ced2"))  # low cabinet
    box(c, z, (374, 86, WALL - 121), (376, FLOOR - 6, WALL - 120), rgb("#8d969d"))
    for x in (362, 388):
        rod(c, z, (x, 118, WALL - 122), (x, 142, WALL - 122), 2.5, rgb(DARK))
    box(c, z, (320, -100, WALL - 5), (430, 40, WALL), rgb("#b08a5a"))  # cork board
    for x, y, color in (
        (332, -88, "#f7f3e2"),
        (384, -80, "#f4d35e"),
        (338, -24, "#c9e3f5"),
        (388, -18, "#f7f3e2"),
    ):
        box(c, z, (x, y, WALL - 6), (x + 36, y + 46, WALL - 5), rgb(color))


WALLS = dict(zip(VIEWS, (workstation, sofa, kitchenette, storage)))
scene.ROOMS |= WALLS
scene.SLOTS |= SLOTS
scene.HANG["storage"] = scene.HANG["wardrobe"]
scene.DEEP["sofa"] = 110
