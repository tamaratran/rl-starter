"""The webcam: a lit face with real eye anatomy, a room behind it, a book in front, a noisy sensor.

Lengths on the face are millimetres from the point between the eyes, x to the picture's right
and y down. `zoom` is pixels per millimetre.
"""

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..fonts import sans, serif

WIDTH, HEIGHT = 640, 360
EYEBALL = 12.0  # radius the iris turns on
EYE_X, BROW_Y = 32.0, -17.0  # half the distance between the eyes; the brows above them
IRIS, EYE_HALF = 5.9, 14.5
DEPTH = {
    "face": 30.0,
    "eyes": 80.0,
    "brows": 86.0,
    "glasses": 96.0,
    "nose": 102.0,
    "mouth": 88.0,
}
SKINS = (
    (236, 200, 176),
    (224, 178, 146),
    (198, 150, 114),
    (164, 114, 80),
    (120, 80, 56),
    (88, 58, 42),
)
HAIRS = (
    (28, 22, 20),
    (52, 36, 26),
    (92, 60, 36),
    (150, 110, 64),
    (120, 118, 116),
    (110, 44, 26),
)
IRISES = (
    (84, 54, 30),
    (60, 38, 24),
    (110, 84, 44),
    (76, 110, 140),
    (84, 116, 88),
    (112, 122, 128),
)
SHIRTS = (
    (60, 70, 86),
    (120, 48, 50),
    (70, 96, 78),
    (190, 186, 176),
    (44, 44, 48),
    (150, 120, 70),
)
COVERS = (
    (36, 52, 84),
    (110, 36, 40),
    (40, 80, 62),
    (70, 50, 90),
    (150, 100, 40),
    (30, 30, 34),
)
WALLS = (
    (206, 198, 184),
    (188, 198, 204),
    (214, 208, 200),
    (176, 170, 160),
    (200, 190, 170),
)


def cast(rng, zoom):
    """Who is reading, where, and in what light: everything that stays the same through a clip."""
    tone = int(rng.integers(len(SKINS)))
    dark_hair = int(rng.integers(3)) if tone >= 3 else int(rng.integers(len(HAIRS)))
    eyes = int(rng.integers(3)) if tone >= 3 else int(rng.integers(len(IRISES)))
    side = float(rng.choice((-1, 1)))
    return {
        "zoom": zoom * float(rng.uniform(0.96, 1.04)),
        "skin": np.array(SKINS[tone], float) * rng.uniform(0.95, 1.03),
        "hair": np.array(HAIRS[dark_hair], float),
        "iris": np.array(IRISES[eyes], float),
        "shirt": np.array(SHIRTS[int(rng.integers(len(SHIRTS)))], float),
        "cover": COVERS[int(rng.integers(len(COVERS)))],
        "wall": np.array(WALLS[int(rng.integers(len(WALLS)))], float),
        "long": bool(rng.random() < 0.45),
        "glasses": bool(rng.random() < 0.3),
        "brow": float(rng.uniform(3.2, 5.0)),
        "eye": float(rng.uniform(0.94, 1.06)),
        "pupil": float(rng.uniform(1.7, 2.3)),
        "fringe": float(rng.uniform(-8, 10)),
        "streak": float(rng.uniform(0, 6.28)),
        "light": (side * float(rng.uniform(0.25, 0.6)), -float(rng.uniform(0.1, 0.35))),
        "strength": float(rng.uniform(0.16, 0.3)),
        "warmth": float(rng.uniform(-0.05, 0.06)),
        "exposure": float(rng.uniform(0.9, 1.06)),
        "grain": float(rng.uniform(2.0, 3.6)),
        "quality": int(rng.integers(68, 86)),
        "room": int(rng.integers(1 << 30)),
        "centre": (
            WIDTH / 2 + float(rng.uniform(-22, 22)),
            148 + float(rng.uniform(-10, 12)),
        ),
    }


def backdrop(person):
    """The room behind the reader, out of focus."""
    rng = np.random.default_rng(person["room"])
    side = person["light"][0]
    ramp = np.linspace(-1, 1, WIDTH)[None, :, None] * np.sign(side)
    fall = np.linspace(0.06, -0.1, HEIGHT)[:, None, None]
    wall = person["wall"] * (0.88 + 0.16 * ramp + fall)
    image = Image.fromarray(np.clip(wall, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    lit = 40 if side < 0 else WIDTH - 190
    if rng.random() < 0.6:  # a window on the lit side
        draw.rectangle((lit, 20, lit + 150, 210), fill=(236, 240, 244))
        draw.rectangle((lit, 20, lit + 150, 210), outline=(250, 250, 250), width=6)
        draw.line((lit + 75, 20, lit + 75, 210), fill=(250, 250, 250), width=5)
        draw.rectangle(
            (lit - 26, 10, lit - 4, 260),
            fill=tuple(int(c * 0.7) for c in person["shirt"]),
        )
    else:  # or a lamp
        draw.ellipse((lit + 40, 60, lit + 130, 130), fill=(250, 232, 190))
        draw.rectangle((lit + 80, 130, lit + 90, 360), fill=(90, 80, 70))
    left = WIDTH - 230 if side < 0 else 20
    if rng.random() < 0.7:  # shelves of books on the other side
        draw.rectangle((left, 0, left + 210, HEIGHT), fill=(96, 72, 52))
        for shelf in range(0, HEIGHT, 92):
            at = left + 8
            while at < left + 196:
                thick = int(rng.integers(9, 22))
                tall = int(rng.integers(52, 80))
                colour = tuple(int(c) for c in rng.integers(70, 170, 3))
                draw.rectangle(
                    (at, shelf + 86 - tall, at + thick, shelf + 86), fill=colour
                )
                at += thick + 1
            draw.rectangle(
                (left, shelf + 86, left + 210, shelf + 92), fill=(70, 52, 38)
            )
    else:  # or a picture and a door
        draw.rectangle((left + 40, 40, left + 160, 130), fill=(60, 50, 40))
        draw.rectangle(
            (left + 48, 48, left + 152, 122),
            fill=tuple(int(c) for c in rng.integers(90, 220, 3)),
        )
        draw.rectangle((left + 190, 0, left + 204, HEIGHT), fill=(238, 236, 230))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(5.5)), float)


def jacket(person, title, author):
    """The open book seen from outside: back cover, spine, front cover, and the fingers holding it."""
    wide, tall = 420, 150
    image = Image.new("RGBA", (wide, tall), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    base = person["cover"]
    shade = tuple(int(c * 0.78) for c in base)
    gold = (226, 206, 150)
    draw.polygon([(24, 16), (204, 4), (204, tall), (24, tall)], fill=shade)
    draw.polygon([(216, 4), (396, 16), (396, tall), (216, tall)], fill=base)
    draw.rectangle((204, 4, 216, tall), fill=tuple(int(c * 0.55) for c in base))
    draw.line([(226, 14), (386, 24), (386, tall)], fill=gold, width=1)
    draw.line([(226, 14), (226, tall)], fill=gold, width=1)
    for row, text in enumerate(title):
        draw.text((306, 40 + row * 20), text, gold, serif(15), anchor="mm")
    draw.text((306, 44 + len(title) * 20), author, gold, sans(9), anchor="mm")
    for row in range(5):  # the blurb on the back
        draw.line(
            (48, 34 + row * 7, 180 - 22 * (row == 4), 32 + row * 7),
            fill=(200, 196, 186),
            width=2,
        )
    skin = tuple(int(c * 0.96) for c in person["skin"])
    dark = tuple(int(c * 0.72) for c in person["skin"])
    for edge, way in ((24, 1), (396, -1)):
        for finger in range(4):
            y = 40 + finger * 24
            box = (
                edge - 8 if way > 0 else edge - 30,
                y,
                edge + 30 if way > 0 else edge + 8,
                y + 19,
            )
            draw.rounded_rectangle(box, 9, fill=skin, outline=dark)
    return image.filter(ImageFilter.GaussianBlur(0.7))


def frame(person, back, book, pose, look, shut, rng):
    """One exposure.

    `pose` is the head: (x, y) pixels of the point between the eyes, zoom, roll, yaw and pitch in
    radians, and the book's (x, y, turn). `look` is how far the eyes are turned in the head,
    (right, down) in radians, as the reader feels it. `shut` is how far a blink has closed them.
    """
    (cx, cy), zoom, roll, yaw, pitch, held, gain = pose
    ys, xs = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    c, s = np.cos(roll), np.sin(roll)
    px, py = (xs - cx) / zoom, (ys - cy) / zoom
    hx, hy = c * px + s * py, -s * px + c * py
    image = back.astype(np.float32)
    skin, hair = person["skin"], person["hair"]
    lx, ly = person["light"]

    def edge(distance):  # coverage of a pixel `distance` millimetres outside a shape
        return np.clip(0.5 - distance * zoom, 0, 1)

    def paint(alpha, colour):
        image[:] += alpha[..., None] * (colour - image)

    def moved(part):  # a feature in front of the neck slides as the head turns
        return hx + DEPTH[part] * np.sin(yaw), hy - DEPTH[part] * np.sin(pitch)

    def soft(x, y, at, radii):
        return np.exp(-(((x - at[0]) / radii[0]) ** 2) - ((y - at[1]) / radii[1]) ** 2)

    # Shoulders, collar and neck do not turn with the head.
    torso = np.hypot(px / 235, (py - 335) / 165)
    round_ = np.sqrt(np.clip(1 - (px / 235) ** 2, 0.05, 1))
    cloth = (
        person["shirt"]
        * (0.72 + 0.3 * round_ + person["strength"] * lx * px / 235)[..., None]
    )
    paint(edge((torso - 1) * 165), cloth)
    if person["long"]:
        fx, fy = moved("face")
        fall = np.hypot(fx / 96, (fy - 20) / 160)
        paint(
            edge((fall - 1) * 96),
            hair * (0.7 + 0.25 * np.cos(fx / 96 * 1.4))[..., None],
        )
    neck = np.maximum(np.abs(px) - 46 - 0.0009 * (py - 120) ** 2, 100 - py)
    under = np.clip((py - 118) / 60, 0, 1)
    paint(
        edge(neck) * (torso < 1.25),
        skin * (0.6 + 0.22 * under + 0.1 * lx * px / 46)[..., None],
    )
    collar = np.maximum(np.abs(px) * 1.25 - (215 - py), 170 - py)
    paint(
        edge(collar) * edge((np.hypot(px / 235, (py - 335) / 165) - 1) * 165),
        skin * 0.74,
    )

    # The head.
    fx, fy = moved("face")
    for sign in (-1, 1):
        ear = np.hypot((hx - sign * 77) / 9, (hy - 14) / 20)
        paint(edge((ear - 1) * 9), skin * 0.8)
    narrow = np.clip((fy - 20) / 100, 0, 1)
    half = 75 * (1 - 0.2 * narrow * narrow * (3 - 2 * narrow))
    nx, ny = fx / half, (fy - 8) / 118
    inside = np.hypot(nx, ny)
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0.03, 1))
    tone = 0.8 + 0.27 * nz + person["strength"] * (nx * lx + ny * ly) * 1.6
    ex, ey = moved("eyes")
    for sign in (-1, 1):
        tone = tone - 0.07 * soft(ex, ey, (sign * EYE_X, -3), (21, 11))
    ox, oy = moved("nose")
    tone = tone + 0.05 * soft(ox, oy, (0, 22), (4, 26))
    tone = tone - 0.11 * soft(ox, oy, (-np.sign(lx) * 10, 30), (6, 20))
    tone = tone - 0.1 * soft(ox, oy, (0, 53), (15, 4))
    for sign in (-1, 1):  # the wings of the nose and the folds beside the mouth
        wing = np.abs(np.hypot((ox - sign * 9) / 8, (oy - 43) / 7) - 1)
        tone = tone - 0.07 * np.exp(-((wing * 5) ** 2)) * (sign * (ox - sign * 9) > -2)
        tone = tone - 0.04 * soft(ox, oy, (sign * 24, 62), (3, 12))
    tone = (
        tone
        + 0.05 * soft(ox, oy, (0, 44), (5, 4))
        - 0.06 * soft(fx, fy, (0, 92), (16, 4))
    )
    flesh = skin * tone[..., None]
    blush = soft(fx, fy, (-40, 42), (22, 18)) + soft(fx, fy, (40, 42), (22, 18))
    flesh = flesh + blush[..., None] * np.array((7.0, -3.0, -3.0))
    face = edge((inside - 1) * 75)
    paint(face, flesh)
    for sign in (-1, 1):
        nostril = np.hypot((ox - sign * 7.5) / 4.2, (oy - 47.5) / 2.3)
        paint(edge((nostril - 1) * 2.3) * 0.55 * face, skin * 0.35)

    # The mouth.
    mx, my = moved("mouth")
    lip = skin * np.array((0.86, 0.6, 0.6))
    across = np.clip(1 - (mx / 25) ** 2, 0, 1)
    line = 74 + 1.2 * (mx / 25) ** 2
    paint(
        edge(np.maximum(line - 4.6 * across**0.7 - my, my - line)) * 0.75 * face,
        lip * 0.86,
    )
    paint(
        edge(np.maximum(line - my, my - line - 7.5 * across)) * 0.7 * face, lip * 1.02
    )
    paint(edge(np.abs(my - line) - 0.55) * (np.abs(mx) < 25) * 0.7 * face, skin * 0.3)

    # Hair over the forehead and temples.
    u = fx / 75
    hairline = -62 + person["fringe"] * np.cos(u * 2.2) + 30 * u * u + 62 * u**8
    crown = np.hypot(fx / 85, (fy + 16) / 102)
    strands = 0.07 * np.sin(fx * 1.3 + 3 * np.sin(fy * 0.09) + person["streak"])
    locks = (
        hair
        * (0.78 + 0.3 * np.sqrt(np.clip(1 - crown, 0, 1)) + strands + 0.2 * lx * u)[
            ..., None
        ]
    )
    paint(
        edge((crown - 1) * 85) * np.clip(0.5 - (fy - hairline) * zoom / 3, 0, 1), locks
    )

    # Brows, eyes and lids.
    bx, by = moved("brows")
    turn_x, turn_y = EYEBALL * np.sin(look[0]), EYEBALL * np.sin(look[1])
    size = person["eye"]
    for sign in (-1, 1):
        t = (bx - sign * (EYE_X + 1)) / 21
        arc = BROW_Y - 3.5 * (1 - t * t) - 1.2 * sign * t
        thick = person["brow"] * (1 - 0.45 * np.abs(t)) / 2
        paint(
            edge(np.maximum(np.abs(by - arc) - thick, (np.abs(t) - 1) * 21)) * 0.85,
            np.minimum(hair * 0.85 + skin * 0.1, skin * 0.55),
        )

        ux = sign * (ex - sign * EYE_X)  # towards the temple
        uy = ey + 0.05 * ux
        t = np.clip(ux / (EYE_HALF * size), -1, 1)
        within = np.abs(ux) < EYE_HALF * size
        lift = np.clip(
            4.6 * size - 0.9 * turn_y, 1.2, 7.0
        )  # the lid follows the eye down
        drop = np.clip(4.0 * size + 0.45 * turn_y, 2.6, 5.4)
        lower = drop * (1 - t * t)
        upper = (1 - shut) * -lift * (
            1 - np.abs(t + 0.12 * (1 - t * t)) ** 2.2
        ) + shut * lower
        crease = -lift * 1.0 * (1 - np.abs(t) ** 2.2) - 3.2
        paint(edge(np.abs(uy - crease) - 0.3) * within * 0.3 * (1 - shut), skin * 0.62)
        opening = edge(np.maximum(upper - uy, uy - lower)) * within
        ball = np.array((232.0, 226.0, 220.0)) * (1 - 0.24 * t * t)[..., None]
        ball = ball * (0.66 + 0.34 * np.clip((uy - upper) / 2.2, 0, 1))[..., None]
        ball = ball + (np.clip(-t - 0.6, 0, 1) * 30)[..., None] * np.array(
            (0.6, -0.5, -0.5)
        )
        ix, iy = -sign * turn_x, turn_y  # the camera faces the reader
        r = np.hypot(ux - ix, uy - iy)
        ring = person["iris"] * (0.6 + 0.55 * r / IRIS)[..., None]
        ring = ring * (1 - 0.55 * np.clip((r - 4.5) / 1.4, 0, 1))[..., None]
        ring = ring * (0.72 + 0.28 * np.clip((uy - upper) / 2.2, 0, 1))[..., None]
        disc = edge(r - IRIS)[..., None]
        ball = ball + disc * (ring - ball)
        ball = ball + edge(r - person["pupil"])[..., None] * (
            np.array((12.0, 10.0, 10.0)) - ball
        )
        glint = np.hypot(ux - 0.4 * ix - sign * lx * 3.5, uy - 0.4 * iy + 1.5)
        ball = ball + (edge(glint - 0.8) * 0.8)[..., None] * (245 - ball)
        paint(opening, ball)
        lash = 0.5 + 0.3 * np.clip(t, 0, 1) + 0.25 * shut
        paint(
            edge(np.abs(uy - upper) - lash)
            * (np.abs(ux) < EYE_HALF * size + 0.8)
            * 0.85,
            hair * 0.3 + 14,
        )
        paint(edge(np.abs(uy - lower) - 0.3) * within * 0.28, skin * 0.55)

    if person["glasses"]:
        gx, gy = moved("glasses")
        rim = np.array((30.0, 28.0, 30.0))
        for sign in (-1, 1):
            lens = (
                np.abs((gx - sign * 33) / 24) ** 3 + np.abs((gy + 3) / 18) ** 3
            ) ** (1 / 3)
            paint(edge((lens - 1) * 18) * 0.06, np.array((235.0, 240.0, 250.0)))
            paint(edge((np.abs(lens - 1) * 18) - 0.8) * 0.9, rim)
            arm = np.maximum(
                np.abs(gy + 9) - 0.9, np.maximum(56 - sign * gx, sign * gx - 80)
            )
            paint(edge(arm) * 0.9, rim)
        bridge = np.maximum(np.abs(gy + 9 - 0.02 * gx * gx) - 0.8, np.abs(gx) - 9.5)
        paint(edge(bridge) * 0.9, rim)

    # The book in front of the chin.
    out = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    turned = book.rotate(held[2], resample=Image.Resampling.BICUBIC, expand=False)
    out.paste(
        turned,
        (round(WIDTH / 2 - book.width / 2 + held[0]), round(HEIGHT - 82 + held[1])),
        turned,
    )

    # The camera: soft lens, exposure, colour cast, vignette, grain, then compression.
    shot = np.asarray(out.filter(ImageFilter.GaussianBlur(0.55)), float)
    vignette = 1 - 0.16 * (
        ((xs - WIDTH / 2) / (WIDTH / 2)) ** 2 + ((ys - HEIGHT / 2) / (HEIGHT / 2)) ** 2
    )
    cast_ = np.array((1 + person["warmth"], 1.0, 1 - person["warmth"]))
    shot = shot * (vignette * person["exposure"] * gain)[..., None] * cast_
    grain = rng.normal(0, person["grain"], (HEIGHT, WIDTH, 1))
    chroma = rng.normal(0, person["grain"] * 0.5, (HEIGHT // 2, WIDTH // 2, 3))
    shot = shot + grain + chroma.repeat(2, axis=0).repeat(2, axis=1)
    packed = io.BytesIO()
    Image.fromarray(np.clip(shot, 0, 255).astype(np.uint8)).save(
        packed, "JPEG", quality=person["quality"]
    )
    return np.asarray(Image.open(packed).convert("RGB"))
