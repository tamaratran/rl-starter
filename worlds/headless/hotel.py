"""Two cameras on the same hotel desk, suitcase and six objects."""

from functools import lru_cache
from math import pi, sin

from PIL import Image

from .tabletop import Camera, surface
from .views import AMBER, INK, font, split_at


def draw_item(c, item, x, y, z):
    if item == "Wrapped soap":
        c.slab(x, y, z, 0.60, 0.38, 0.16, "#ebdfc5", bevel=0.08)
        c.slab(x, y, z + 0.16, 0.24, 0.38, 0.012, "#659487")
        c.line([(x - 0.07, y, z + 0.18), (x + 0.07, y, z + 0.18)], "#e7e7d8", 2)
    elif item == "Hotel postcard":
        c.slab(x, y, z, 0.70, 0.44, 0.025, "#f5e9d1", bevel=0.01)
        c.slab(x - 0.10, y, z + 0.027, 0.43, 0.36, 0, "#88b1b3")
        c.draw.polygon(
            [
                c.xy(x + a, y + b, z + 0.03)
                for a, b in [(-0.31, 0.15), (-0.13, -0.09), (0.10, 0.15)]
            ],
            fill="#3e706a",
        )
        c.slab(x + 0.24, y - 0.105, z + 0.03, 0.10, 0.10, 0, "#c57450", bevel=0)
        for i in range(3):
            c.line(
                [
                    (x + 0.15, y + i * 0.045, z + 0.03),
                    (x + 0.29, y + i * 0.045, z + 0.03),
                ],
                "#958a77",
            )
    elif item == "Spring water":
        c.disc(x, y, z, 0.18, 0.40, "#79aeb7")
        c.disc(x, y, z + 0.15, 0.183, 0.16, "#e5e5d9")
        c.disc(x, y, z + 0.40, 0.13, 0.07, "#aecac8")
        c.disc(x, y, z + 0.47, 0.092, 0.08, "#446d75")
        c.disc(x, y, z + 0.55, 0.076, 0, "#9ac1c8")
    elif item == "Salted almonds":
        c.slab(x, y, z, 0.46, 0.58, 0.11, "#c77f45", bevel=0.06)
        c.slab(x, y - 0.24, z + 0.11, 0.45, 0.05, 0.012, "#efb977", bevel=0.01)
        c.slab(x, y + 0.24, z + 0.11, 0.45, 0.05, 0.012, "#efb977", bevel=0.01)
        c.disc(x, y, z + 0.113, 0.135, 0, "#f1d7aa")
        c.slab(x, y, z + 0.117, 0.09, 0.15, 0.01, "#926540")
    elif item == "Paper slippers":
        for dx in (-0.13, 0.13):
            c.slab(x + dx, y, z, 0.22, 0.54, 0.045, "#ece8dc", bevel=0.07)
            c.slab(
                x + dx, y - 0.06, z + 0.045, 0.20, 0.18, 0.025, "#d8d1be", bevel=0.03
            )
    elif item == "Espresso pods":
        for dx, col in ((-0.14, "#5a3727"), (0.0, "#8c5c3a"), (0.14, "#3d2b24")):
            c.disc(x + dx, y, z, 0.08, 0.14, col)
    elif item == "Linen tote bag":
        c.slab(x, y, z, 0.56, 0.44, 0.045, "#dfd3bc", bevel=0.03)
        c.slab(x, y - 0.14, z + 0.048, 0.24, 0.06, 0.01, "#8b7d66")
    elif item == "Compact umbrella":
        c.slab(x, y, z, 0.62, 0.18, 0.12, "#354a54", bevel=0.06)
        c.slab(x - 0.05, y, z + 0.122, 0.06, 0.18, 0.008, "#cfac72")
    elif item == "Artisan chocolate":
        c.slab(x, y, z, 0.62, 0.38, 0.065, "#5c3424", bevel=0.03)
        c.slab(x + 0.08, y, z + 0.067, 0.36, 0.34, 0.01, "#c79a4b")
    elif item == "Waffle bathrobe":
        c.slab(x, y, z, 0.64, 0.56, 0.13, "#e4dfd2", bevel=0.07)
        c.slab(x, y + 0.06, z + 0.132, 0.58, 0.08, 0.015, "#b3aa98")
    elif item == "Bath towel":
        for i in range(3):
            c.slab(
                x + i * 0.013,
                y - i * 0.016,
                z + i * 0.065,
                0.68,
                0.45,
                0.06,
                "#eae9dd",
                bevel=0.055,
            )
            c.slab(
                x - 0.22,
                y - i * 0.016,
                z + i * 0.065 + 0.061,
                0.035,
                0.44,
                0,
                "#919e93",
                bevel=0.008,
            )
    else:
        c.line(
            [
                (x - 0.07, y + 0.30, z),
                (x - 0.20, y + 0.38, z),
                (x - 0.31, y + 0.35, z),
                (x - 0.39, y + 0.21, z),
            ],
            "#999a92",
            2,
        )
        c.slab(x - 0.05, y + 0.13, z, 0.13, 0.35, 0.10, "#657174")
        c.slab(x + 0.21, y - 0.08, z + 0.03, 0.24, 0.14, 0.12, "#59676a")
        c.slab(x - 0.03, y - 0.08, z, 0.46, 0.29, 0.20, "#788487", bevel=0.09)
        for i in range(3):
            c.line(
                [
                    (x - 0.19 + i * 0.031, y - 0.14, z + 0.205),
                    (x - 0.19 + i * 0.031, y - 0.02, z + 0.205),
                ],
                "#465253",
                2,
            )


def camera(image, angled):
    w, h = image.size
    return Camera(
        image,
        angled=angled,
        scale=min(w / (3.9 if angled else 3.55), h / (3.45 if angled else 4.45)),
        origin=(w * 0.51, h * (0.56 if angled else 0.52)),
    )


@lru_cache(maxsize=6)
def desk(size, angled):
    image = surface(size).copy()
    c = camera(image, angled)
    c.slab(0, 1.02, 0, 3.13, 1.29, 0.08, "#111213", bevel=0.17)
    c.slab(0, 0.97, 0.08, 3.11, 1.32, 0.14, "#b0794f", bevel=0.16)
    c.slab(0, 0.97, 0.22, 3.02, 1.24, 0.02, "#afa18c", bevel=0.12)
    c.slab(0, 0.97, 0.245, 2.93, 1.15, 0.008, "#414549", bevel=0.11)
    for x in (-0.98, 0.98):
        c.slab(x, 0.97, 0.26, 0.075, 1.12, 0.012, "#555b5a", bevel=0.01)
        c.slab(x, 1.631, 0.13, 0.17, 0.04, 0.07, "#cbb797", bevel=0.01)
    for x in (-0.22, 0.22):
        c.slab(x, 1.70, 0.06, 0.055, 0.18, 0.055, "#b49b7f")
    c.slab(0, 1.78, 0.06, 0.48, 0.055, 0.07, "#9a7154")
    return image


def room_views(order, choices, size, *, fraction=1.0, moving=False):
    """Interpolate only the latest recorded decision during video playback."""
    w, h = size
    split = split_at(w)
    image = Image.new("RGB", size, "#101112")
    for offset, panel_w, angled in (
        (0, split, False),
        (split + 2, w - split - 2, True),
    ):
        view = desk((panel_w, h), angled).copy()
        c = camera(view, angled)
        objects = []
        cols = 6 if len(order) > 10 else (5 if len(order) > 6 else 3)
        for i, item in enumerate(order):
            x = (i % cols - (cols - 1) / 2) * (
                0.52 if cols == 6 else (0.62 if cols == 5 else 0.95)
            )
            y = -1.35 + (i // cols) * (0.72 if cols >= 5 else 0.84)
            z = 0.012
            focus = (i == len(choices) - 1) if moving else (i == len(choices))
            if i < len(choices) and choices[i]:
                t = fraction if moving and focus else 1.0
                slot = sum(choices[:i])
                dest_y = 0.68 + (slot // cols) * 0.48
                dest_x = (slot % cols - (cols - 1) / 2) * (
                    0.47 if cols == 6 else (0.56 if cols == 5 else 0.84)
                )
                x = x * (1 - t) + dest_x * t
                y = y * (1 - t) + dest_y * t
                z += 0.27 * t + 0.47 * sin(pi * t)
            objects.append((c.xy(x, y)[1], item, x, y, z, focus))
        for _, item, x, y, z, focus in sorted(objects):
            c.slab(
                x + 0.035,
                y + 0.04,
                max(0.01, z - 0.04),
                0.57,
                0.31,
                0,
                "#252626",
                bevel=0.13,
            )
            if focus:
                for sign in (-1, 1):
                    c.line(
                        [
                            (x + sign * 0.34, y + 0.23, z),
                            (x + sign * 0.40, y + 0.23, z),
                            (x + sign * 0.40, y + 0.12, z),
                        ],
                        AMBER,
                        2,
                    )
            draw_item(c, item, x, y, z)
        if not angled:
            for y, title in ((-0.04, "ROOM"), (0.45, "SUITCASE")):
                u, v = c.xy(0, y)
                c.draw.text(
                    (u, v),
                    title,
                    anchor="mm",
                    font=font(15, True),
                    fill=AMBER if y > 0 else INK,
                    stroke_width=2,
                    stroke_fill="#252626",
                )
        image.paste(view, (offset, 0))
    return image
