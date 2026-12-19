"""Make a forger's copy of a painting and hang it under the original on a gallery wall."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from worlds.fonts import serif

W, H = 900, 640  # one canvas
FRAME, SIDE, TOP, PLAQUE = 30, 50, 26, 50
WIDTH = W + 2 * (FRAME + SIDE)
HEIGHT = TOP + 2 * (H + 2 * FRAME + PLAQUE)
CORNERS = tuple(
    (SIDE + FRAME, TOP + FRAME + n * (H + 2 * FRAME + PLAQUE)) for n in range(2)
)  # top-left of the original's canvas, then of the copy's
PAINTINGS = tuple(
    sorted(p.stem for p in Path(__file__).with_name("paintings").glob("*.jpg"))
)
WAYS = ("recolour", "swap", "mirror", "enlarge")
# Hue turned a third of the way round: the matrix that does it to red, green and blue.
TURN = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32)


@lru_cache
def canvas(name):
    path = Path(__file__).with_name("paintings") / f"{name}.jpg"
    return np.asarray(Image.open(path).convert("RGB"), np.float32)


def patch(spot):
    """The square of canvas round a change, and how strongly each pixel of it is changed."""
    x, y, r = spot["x"], spot["y"], spot["r"]
    ys, xs = np.mgrid[y - r : y + r + 1, x - r : x + r + 1]
    far = np.hypot(xs - x, ys - y) / r
    return (slice(y - r, y + r + 1), slice(x - r, x + r + 1)), np.clip(
        (1 - far) / 0.3, 0, 1
    )[..., None]


def change(picture, spot):
    """Repaint one small round patch of the picture the way the forger did."""
    where, soft = patch(spot)
    old = picture[where]
    r, way = spot["r"], spot["way"]
    if way == "recolour":
        new = old @ TURN.T
    elif way == "mirror":
        new = old[:, ::-1]
    elif way == "enlarge":
        zoomed = Image.fromarray(old.astype(np.uint8)).resize(
            (3 * r, 3 * r), Image.Resampling.BICUBIC
        )
        new = np.asarray(zoomed, np.float32)[r // 2 :, r // 2 :][
            : 2 * r + 1, : 2 * r + 1
        ]
    else:  # paint over it with what is beside it
        dx, dy = spot["from"]
        new = picture[
            where[0].start + dy : where[0].stop + dy,
            where[1].start + dx : where[1].stop + dx,
        ]
    picture[where] = old * (1 - soft) + new * soft


def shows(before, after, spot):
    """How different the patch now looks, as the mean change per colour out of 255."""
    where, soft = patch(spot)
    gap = np.abs(after[where] - before[where]).mean(axis=2, keepdims=True)
    return float((gap * soft).sum() / soft.sum())


def forge(name, spots, rng):
    """The copy: the forger's changes, on a canvas photographed a little differently."""
    picture = canvas(name).copy()
    for spot in spots:
        change(picture, spot)
    # A copy never matches tone for tone, so nothing can be found by overlaying the two.
    picture = 255 * (picture / 255) ** rng.uniform(0.95, 1.06)
    picture = picture * rng.uniform(0.97, 1.03, 3) + rng.normal(0, 2.0, picture.shape)
    image = Image.fromarray(picture.clip(0, 255).astype(np.uint8))
    return image.filter(ImageFilter.GaussianBlur(0.5))


def hang(original, copy):
    """Both canvases in gilt frames, the original above the copy, with a plaque under each."""
    wall = np.full((HEIGHT, WIDTH, 3), (188, 180, 166), np.float32)
    glow = np.exp(-(((np.arange(WIDTH) - WIDTH / 2) / (WIDTH * 0.75)) ** 2))
    image = Image.fromarray(
        (wall * (0.82 + 0.2 * glow[None, :, None])).clip(0, 255).astype(np.uint8)
    )
    draw = ImageDraw.Draw(image)
    for (x, y), picture, label in zip(
        CORNERS, (original, copy), ("Original", "Copy"), strict=True
    ):
        draw.rectangle(
            [x - FRAME + 7, y - FRAME + 10, x + W + FRAME + 6, y + H + FRAME + 9],
            fill="#9a9486",
        )
        for inset, color in (
            (0, "#6f5118"),
            (4, "#c9a24a"),
            (11, "#8d6a25"),
            (17, "#dcb95e"),
            (25, "#4f3a12"),
        ):
            pad = FRAME - inset
            draw.rectangle(
                [x - pad, y - pad, x + W + pad - 1, y + H + pad - 1], fill=color
            )
        image.paste(picture, (x, y))
        middle, below = x + W / 2, y + H + FRAME + PLAQUE / 2 + 4
        draw.rectangle(
            [middle - 62, below - 13, middle + 62, below + 13],
            fill="#e9e4d6",
            outline="#8a8372",
        )
        draw.text((middle, below), label, anchor="mm", font=serif(17), fill="#2c2a26")
    return image
