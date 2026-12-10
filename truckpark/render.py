"""The UI and vision agent consume the same north-up image."""

from functools import lru_cache
from math import cos, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .physics import CAB_NOSE, REAR, point

S = 18
WIDTH, HEIGHT = 58 * S, 32 * S


def px(pt):
    x, y = pt
    return (round(x * S), round(HEIGHT - y * S))


def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=1)
def ground():
    rng = np.random.default_rng(21)
    grain = rng.integers(-3, 4, (HEIGHT, WIDTH, 1), dtype=np.int16)
    canvas = Image.fromarray((np.array([215, 219, 212]) + grain).astype("uint8"))
    d = ImageDraw.Draw(canvas)

    def rect(x0, y0, x1, y1, c):
        d.rectangle([px((x0, y1)), px((x1, y0))], fill=c)

    def path(points, c, w=1):
        d.line([px(p) for p in points], fill=c, width=w)

    def label(x, y, s, n, c, bold=False):
        d.text(px((x, y)), s, font=font(n, bold), fill=c, anchor="mm")

    # Concrete seams and drain covers, flush with the driveable surface.
    for x in range(2, 59, 6):
        path([(x, 0), (x, 32)], "#c6ccc4")
    for y in range(2, 33, 6):
        path([(0, y), (58, y)], "#c6ccc4")
    for y in (1.4, 30.6):
        for x in (5, 18, 31):
            rect(x, y, x + 1.25, y + 0.26, "#85908a")
            for j in range(6):
                path(
                    [(x + 0.11 + j * 0.19, y + 0.04), (x + 0.11 + j * 0.19, y + 0.22)],
                    "#bec6bf",
                )
    path([(0, 0.35), (37.6, 0.35)], "#ecebe0", 2)
    path([(0, 31.65), (37.6, 31.65)], "#ecebe0", 2)
    # Roof sections above and below the cutaway bay.
    for y0, y1 in [(0, 13.9), (18.1, 32)]:
        rect(38, y0, 58, y1, "#a1aba4")
        for x in range(39, 59):
            path([(x, y0), (x, y1)], "#8e9a91", 2)
            path([(x + 0.11, y0), (x + 0.11, y1)], "#b4bdb6")
        rect(38, y0, 38.35, y1, "#515f59")
        for y in (y0, y1):
            path([(38, y), (58, y)], "#6c7a72", 3)
    rect(38, 13.9, 57, 18.1, "#b5cbad")
    # Rooftop equipment is above the solid warehouse footprint.
    for x, y in [(41.3, 26.4), (47.0, 26.4), (43.3, 4.1), (49, 4.1)]:
        rect(x + 0.12, y - 0.16, x + 4.26, y + 1.8, "#849088")
        rect(x, y, x + 4.12, y + 1.97, "#727e77")
        rect(x + 0.12, y + 0.12, x + 4, y + 1.85, "#bdc6be")
        for j in range(2):
            cx, cy = px((x + 1.03 + 2 * j, y + 0.98))
            d.ellipse(
                [cx - 12, cy - 12, cx + 12, cy + 12],
                fill="#78857d",
                outline="#929e95",
                width=2,
            )
            for k in range(-8, 9, 4):
                d.line([(cx - 7, cy + k), (cx + 7, cy + k)], fill="#a4afa5")
    rect(57, 13.9, 58, 18.1, "#59665f")
    for y in (14.1, 17.9):
        path([(38.4, y), (56.75, y)], "#517b54", 2)
    for x in np.arange(33.4, 56, 0.9):
        path([(x, 16), (x + 0.43, 16)], "#f1f1d9", 2)
    for y in (13.9, 18.1):
        for n in range(5):
            rect(
                38 + n * 0.32,
                y - 0.15,
                38.32 + n * 0.32,
                y + 0.15,
                "#e8bc53" if n % 2 == 0 else "#323d38",
            )
    path([(56, 14.2), (56, 17.8)], "#416d46", 4)
    label(48, 22.25, "RECEIVING", 18, "#49584e", True)
    label(48, 20.8, "BAY 01", 12, "#54665a", True)
    label(54.4, 12.75, "REAR STOP", 11, "#344b3b", True)
    # Stationary trailer, in exactly the collision rectangle used by the verifier.
    rect(3, 3, 15, 5.55, "#65726f")
    rect(3.14, 3.12, 14.86, 5.43, "#a7b0ab")
    for x in np.arange(3.5, 14.8, 0.43):
        path([(x, 3.26), (x, 5.28)], "#c4cbc5", 2)
    rect(14.72, 3.15, 14.88, 5.4, "#687670")
    # Scale bar, visible in every observation.
    path([(1.3, 30), (6.3, 30)], "#647067", 2)
    for x in (1.3, 6.3):
        path([(x, 29.8), (x, 30.2)], "#647067", 2)
    label(3.8, 30.6, "5 m", 12, "#546058", True)
    return canvas


def draw_frame(p, steer):
    image = ground().copy()
    d = ImageDraw.Draw(image)

    def shape(angle, coords, fill, outline=None):
        points = [px(point(p, angle, x, y)) for x, y in coords]
        d.polygon(points, fill=fill)
        if outline:
            d.line(points + [points[0]], fill=outline, width=2)

    def slab(angle, a, b, w, c, edge=None):
        shape(angle, [(a, -w), (b, -w), (b, w), (a, w)], c, edge)

    def line(angle, coords, c, width=1):
        d.line([px(point(p, angle, x, y)) for x, y in coords], fill=c, width=width)

    # Tractor chassis, wheels and drawbar.
    slab(p.cab, -0.8, 4.3, 0.82, "#34423e")
    for x in (0, 3.65):
        for side in (-0.95, 0.95):
            a = radians(steer) if x > 0 else 0
            pts = [
                (x + u * cos(a) - v * sin(a), side + u * sin(a) + v * cos(a))
                for u, v in ((-0.42, -0.15), (0.42, -0.15), (0.42, 0.15), (-0.42, 0.15))
            ]
            shape(p.cab, pts, "#25322f")
    # White insulated box, shadowed roof rim, door hinges at the rear.
    slab(p.trailer, REAR, 0.85, 1.25, "#eaece3", "#344640")
    slab(p.trailer, REAR + 0.16, 0.66, 1.11, "#fafbf3")
    for x in np.arange(REAR + 0.5, 0.4, 0.45):
        line(p.trailer, [(x, -1.04), (x, 1.04)], "#dce1d8")
    line(p.trailer, [(REAR + 0.04, -1.13), (REAR + 0.04, 1.13)], "#44544f", 3)
    for side in (-1, 1):
        line(
            p.trailer,
            [(REAR + 0.1, side * 1.16), (REAR + 1, side * 1.16)],
            "#e6a249",
            3,
        )
    # Cab roof, windshield, bonnet, headlights.
    shape(
        p.cab,
        [
            (1.05, -1.14),
            (3.52, -1.16),
            (CAB_NOSE, -0.94),
            (CAB_NOSE, 0.94),
            (3.52, 1.16),
            (1.05, 1.14),
        ],
        "#e97b34",
        "#523e2c",
    )
    slab(p.cab, 1.25, 2.5, 0.98, "#f49b58")
    shape(p.cab, [(2.68, -1.02), (3.25, -0.9), (3.25, 0.9), (2.68, 1.02)], "#314641")
    line(p.cab, [(3.45, -0.85), (3.45, 0.85)], "#f5aa6b", 2)
    for side in (-1, 1):
        line(p.cab, [(4.5, side * 0.88), (4.53, side * 0.58)], "#fff0cc", 3)
    return image
