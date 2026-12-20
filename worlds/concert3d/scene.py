"""Draw the hall from eye level: walls, stage, light beams, then everyone back to front."""

from math import cos, radians, sin, tan

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from worlds.fonts import sans

WIDTH, HEIGHT = 640, 360
SS = 2  # drawn at twice the size, then shrunk, for smooth edges
EYE, FOV, NEAR = 1.62, 78.0, 0.15
FOCAL = WIDTH * SS / 2 / tan(radians(FOV / 2))
HAZE = np.array([30, 22, 48])
DIM = 0.8  # the hall is dark; the stage lights everyone from the front
SCREEN = ("#ff4fa3", "#d646c8", "#9a4be0", "#5b62f0", "#35a4f2")
BEAMS = ("#ff5fb0", "#6f7dff", "#58d6ff", "#ffd36a", "#b06bff")


def tone(color, depth, glow=0.0):
    """A colour as it looks that far into the haze."""
    rgb = np.array(ImageColor.getrgb(color) if isinstance(color, str) else color)
    fog = min(0.72, depth / 30)
    lit = rgb * DIM * (1 - fog) + HAZE * fog
    return tuple(int(v) for v in lit * (1 - glow) + 255 * glow)


class Camera:
    def __init__(self, spot, heading):
        self.spot = np.asarray(spot)
        self.ahead = np.array([sin(heading), cos(heading)])
        self.right = np.array([cos(heading), -sin(heading)])

    def view(self, points):
        """World (x, y, up) rows to (right, up, depth) rows."""
        points = np.asarray(points, float)
        flat = points[:, :2] - self.spot
        return np.column_stack(
            [flat @ self.right, points[:, 2] - EYE, flat @ self.ahead]
        )

    def polygon(self, draw, corners, fill):
        seen = self.view(corners)
        kept = []
        for a, b in zip(seen, np.roll(seen, -1, axis=0)):  # clip to what is in front
            if a[2] >= NEAR:
                kept.append(a)
            if (a[2] >= NEAR) != (b[2] >= NEAR):
                kept.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
        if len(kept) >= 3:
            draw.polygon([screen(*p) for p in kept], fill=fill)
        return float(seen[:, 2].mean())


def screen(right, up, depth):
    return (
        WIDTH * SS / 2 + FOCAL * right / depth,
        HEIGHT * SS / 2 - FOCAL * up / depth,
    )


def hall(draw, cam, size):
    wide, deep = size
    draw.rectangle((0, 0, WIDTH * SS, HEIGHT * SS // 2), fill="#0b0912")
    for i in range(24):  # the floor lightens toward your feet
        y = HEIGHT * SS // 2 + i * HEIGHT * SS // 48
        draw.rectangle(
            (0, y, WIDTH * SS, y + HEIGHT * SS // 48 + 1), fill=tone("#3a3340", 26 - i)
        )
    top = 7.0
    for a, b in (((0, 0), (wide, 0)), ((0, 0), (0, deep)), ((wide, 0), (wide, deep))):
        cam.polygon(draw, [(*a, 0), (*b, 0), (*b, top), (*a, top)], "#1d182b")
        cam.polygon(draw, [(*a, 0), (*b, 0), (*b, 0.22), (*a, 0.22)], "#352e48")
        cam.polygon(draw, [(*a, 6.6), (*b, 6.6), (*b, top), (*a, top)], "#2b253c")
    for x, inset in ((0.01, 0.02), (wide - 0.01, wide - 0.02)):
        for y in range(2, int(deep), 3):  # acoustic wall pilasters
            cam.polygon(
                draw,
                [(x, y, 0.22), (x, y + 0.35, 0.22), (x, y + 0.35, 6.6), (x, y, 6.6)],
                "#27213a",
            )
        for y in range(3, int(deep), 6):  # exit doors, frames, and signs
            cam.polygon(
                draw,
                [(x, y - 0.35, 0), (x, y + 0.85, 0), (x, y + 0.85, 2.3), (x, y - 0.35, 2.3)],
                "#2f2942",
            )
            cam.polygon(
                draw,
                [(inset, y - 0.25, 0), (inset, y + 0.75, 0), (inset, y + 0.75, 2.2), (inset, y - 0.25, 2.2)],
                "#110e1a",
            )
            cam.polygon(
                draw,
                [(inset, y, 2.4), (inset, y + 0.5, 2.4), (inset, y + 0.5, 2.6), (inset, y, 2.6)],
                "#2fae62",
            )
            cam.polygon(
                draw,
                [(inset, y + 2.8, 3.1), (inset, y + 3.05, 3.1), (inset, y + 3.05, 3.55), (inset, y + 2.8, 3.55)],
                "#ffd38a",
            )
    for y in (0.02,):
        cam.polygon(
            draw,
            [(11.2, y, 0), (12.8, y, 0), (12.8, y, 2.3), (11.2, y, 2.3)],
            "#110e1a",
        )
        cam.polygon(
            draw,
            [(11.6, y, 2.4), (12.4, y, 2.4), (12.4, y, 2.65), (11.6, y, 2.65)],
            "#2fae62",
        )
    cam.polygon(
        draw,
        [(0, deep, 0), (wide, deep, 0), (wide, deep, top), (0, deep, top)],
        "#100d1a",
    )
    rows = len(SCREEN)
    for i, color in enumerate(SCREEN):  # the screen behind the band
        low, high = 2.2 + i * 4 / rows, 2.2 + (i + 1) * 4 / rows
        cam.polygon(
            draw,
            [
                (5, deep - 0.01, low),
                (19, deep - 0.01, low),
                (19, deep - 0.01, high),
                (5, deep - 0.01, high),
            ],
            color,
        )
    for x in (1, 20.5):
        cam.polygon(
            draw,
            [
                (x, deep - 0.01, 2.6),
                (x + 2.5, deep - 0.01, 2.6),
                (x + 2.5, deep - 0.01, 5.4),
                (x, deep - 0.01, 5.4),
            ],
            "#7d6cf0",
        )
    edge = deep - 1.5
    cam.polygon(
        draw,
        [(0, edge, 0), (wide, edge, 0), (wide, edge, 1.3), (0, edge, 1.3)],
        "#08070c",
    )
    cam.polygon(
        draw,
        [(0, edge, 1.3), (wide, edge, 1.3), (wide, deep, 1.3), (0, deep, 1.3)],
        "#1c1826",
    )
    cam.polygon(
        draw,
        [(0, edge, 6.5), (wide, edge, 6.5), (wide, edge, 6.8), (0, edge, 6.8)],
        "#2a2634",
    )
    for x in range(2, int(wide), 2):
        cam.polygon(
            draw,
            [
                (x - 0.15, edge, 6.2),
                (x + 0.15, edge, 6.2),
                (x + 0.15, edge, 6.5),
                (x - 0.15, edge, 6.5),
            ],
            "#fff4d6",
        )


def beams(image, cam, size):
    wide, deep = size
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for i, x in enumerate(range(2, int(wide), 4)):
        fall = x + (-5, 4, -3, 6, -4, 3)[i % 6]
        color = (*ImageColor.getrgb(BEAMS[i % len(BEAMS)]), 34)
        cam.polygon(
            draw,
            [
                (x, deep - 1.5, 6.3),
                (fall - 1.6, deep - 9, 0),
                (fall + 1.6, deep - 9, 0),
            ],
            color,
        )
    image.alpha_composite(layer)


def person(draw, cam, at, who, base=0.0):
    """One standing figure. You see the back of anyone facing the stage ahead of them."""
    right, _, depth = cam.view([(*at, 0)])[0]
    if depth < 0.3:
        return
    px = FOCAL / depth  # pixels per metre at that distance
    x = WIDTH * SS / 2 + right * px
    if not -px < x < WIDTH * SS + px:
        return
    tall = who["height"]
    front = cam.ahead[1] < -0.2  # you have walked past them and turned round

    def y(up):
        return HEIGHT * SS / 2 - (base + up - EYE) * px

    def box(left, low, wide, high, color, radius=0.0):
        draw.rounded_rectangle(
            (x + left * px, y(high), x + (left + wide) * px, y(low)),
            radius * px,
            fill=tone(color, depth),
        )

    draw.ellipse(
        (x - 0.3 * px, y(0) - 0.05 * px, x + 0.3 * px, y(0) + 0.05 * px),
        fill=tone("#0c0a12", depth),
    )
    for left in (-0.16, 0.02):
        box(left, 0, 0.14, 0.5 * tall, who["legs"])
    shade = tuple(int(v * 0.72) for v in ImageColor.getrgb(who["top"]))
    for left in (-0.31, 0.22):
        box(left, 0.5 * tall, 0.09, 0.8 * tall, shade, 0.04)
    body = [(-0.25, 0.83), (0.25, 0.83), (0.2, 0.46), (-0.2, 0.46)]
    draw.polygon([(x + a * px, y(b * tall)) for a, b in body], fill=tone(shade, depth))
    box(-0.25, 0.76 * tall, 0.5, 0.835 * tall, shade, 0.05)
    box(
        -0.15, 0.47 * tall, 0.3, 0.82 * tall, who["top"], 0.06
    )  # the stage light on their back
    box(-0.05, 0.82 * tall, 0.1, 0.87 * tall, who["skin"])
    if who["phone"]:  # an arm up, filming; the lit screen faces whoever stands behind
        box(0.2, 0.78 * tall, 0.08, tall + 0.12, shade, 0.04)
        box(0.21, tall + 0.1, 0.06, tall + 0.17, who["skin"], 0.02)
        lit = tone("#dfeaff", depth, 0.4) if not front else tone("#1b1b20", depth)
        draw.rectangle(
            (x + 0.2 * px, y(tall + 0.3), x + 0.28 * px, y(tall + 0.15)), fill=lit
        )
    if who["long"] and not front:
        box(-0.1, 0.8 * tall, 0.2, tall - 0.1, who["hair"], 0.04)
    head = (x - 0.09 * px, y(tall), x + 0.09 * px, y(tall - 0.23))
    draw.ellipse(head, fill=tone(who["skin"] if front else who["hair"], depth))
    if front:
        draw.pieslice(head, 180, 360, fill=tone(who["hair"], depth))
        for side in (-0.035, 0.035):
            draw.ellipse(
                (
                    x + (side - 0.012) * px,
                    y(tall - 0.11),
                    x + (side + 0.012) * px,
                    y(tall - 0.135),
                ),
                fill="#17120f",
            )
    if who["hat"] == "beanie":
        draw.pieslice(
            (head[0] - 0.012 * px, head[1] - 0.02 * px, head[2] + 0.012 * px, head[3]),
            180,
            360,
            fill=tone(who["hat_color"], depth),
        )
        box(-0.105, tall - 0.125, 0.21, tall - 0.085, who["hat_color"], 0.015)
    elif who["hat"] == "cap":
        draw.pieslice(head, 190, 350, fill=tone(who["hat_color"], depth))
        if front:
            box(-0.1, tall - 0.1, 0.2, tall - 0.075, who["hat_color"])


def draw(state):
    """The picture from where you stand."""
    from . import COLORS, HAIR, HALL, HATS, SKIN

    image = Image.new("RGBA", (WIDTH * SS, HEIGHT * SS))
    pen = ImageDraw.Draw(image)
    cam = Camera(state["spot"], state["heading"])
    hall(pen, cam, HALL)
    beams(image, cam, HALL)
    pen = ImageDraw.Draw(image)
    band = {
        "height": 1.8,
        "legs": "#050507",
        "top": "#050507",
        "skin": "#050507",
        "hair": "#050507",
        "hat": "none",
        "phone": False,
        "long": False,
    }
    for x in (8, 11, 13.5, 16):
        person(pen, cam, (x, HALL[1] - 0.8), band, base=1.3)
    people, colors = state["people"], list(COLORS.values())
    depth = (people["spot"] - cam.spot) @ cam.ahead
    for i in np.argsort(-depth):
        who = {
            "height": people["height"][i],
            "legs": ("#23242e", "#2f3a55", "#1b1b1f")[int(people["sway"][i] * 3)],
            "top": colors[people["top"][i]],
            "skin": SKIN[people["skin"][i]],
            "hair": HAIR[people["hair"][i]],
            "hat": HATS[people["hat"][i]],
            "hat_color": colors[people["hat_color"][i]],
            "phone": people["phone"][i],
            "long": people["sway"][i] % 0.1 < 0.035
            and HATS[people["hat"][i]] == "none",
        }
        person(pen, cam, people["spot"][i], who)
    image = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(image)
    label = f"{state['left']:.0f} s left"
    face = sans(13)
    wide = face.getlength(label) + 14
    pen.rounded_rectangle(
        (WIDTH / 2 - wide / 2, HEIGHT - 26, WIDTH / 2 + wide / 2, HEIGHT - 6),
        6,
        fill="#111114",
    )
    pen.text((WIDTH / 2, HEIGHT - 16), label, anchor="mm", font=face, fill="#f4f3ee")
    return image
