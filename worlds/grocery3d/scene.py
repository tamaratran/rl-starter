"""Show a rendered queue with its live sign, or draw an archived shop procedurally."""

from functools import lru_cache
from math import floor, radians, tan
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from worlds.fonts import sans

WIDTH, HEIGHT = 960, 540
SS = 2  # drawn at twice the size, then shrunk, for smooth edges
EYE, FOV, NEAR = 1.62, 70.0, 0.4
FOCAL = WIDTH * SS / 2 / tan(radians(FOV / 2))
PITCH = 2.6  # metres between lanes
HEAD, GAP = 9.0, 1.45  # where the shopper being served stands, and queue spacing
CEILING, BACK = 4.6, 17.0
GOODS = ("#d8443c", "#f2d13a", "#3fa860", "#3b6fd6", "#f08a24", "#e9e6df", "#8a55c8")


def shade(color, depth, light=1.0):
    """A colour under shop lighting, greying a little with distance."""
    rgb = np.array(ImageColor.getrgb(color) if isinstance(color, str) else color)
    fog = min(0.35, depth / 60)
    return tuple(int(v) for v in (rgb * light * (1 - fog) + 226 * fog).clip(0, 255))


class View:
    def __init__(self, x):
        self.x = x * PITCH
        self.image = Image.new("RGB", (WIDTH * SS, HEIGHT * SS), "#dcd8cf")
        self.pen = ImageDraw.Draw(self.image)

    def at(self, x, y, up):
        y = max(y, NEAR)
        return (
            WIDTH * SS / 2 + FOCAL * (x - self.x) / y,
            HEIGHT * SS / 2 - FOCAL * (up - EYE) / y,
        )

    def face(self, corners, color, light=1.0, outline=None):
        if all(c[1] < NEAR for c in corners):
            return
        depth = sum(c[1] for c in corners) / len(corners)
        self.pen.polygon(
            [self.at(*c) for c in corners],
            fill=shade(color, depth, light),
            outline=outline,
        )

    def box(self, x0, x1, y0, y1, z0, z1, color):
        """A block, drawn as the faces you can see from here."""
        if x0 > self.x:
            self.face(
                [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], color, 0.78
            )
        if x1 < self.x:
            self.face(
                [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], color, 0.78
            )
        if z1 < EYE:
            self.face(
                [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], color, 1.08
            )
        if z0 > EYE:
            self.face(
                [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], color, 0.6
            )
        self.face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], color, 0.92)

    def text(self, x, y, up, words, metres, color, bold=True):
        """Words on a surface facing you, their capitals that many metres tall."""
        size = int(metres * FOCAL / y * 1.35)
        if size >= 5:
            self.pen.text(
                self.at(x, y, up), words, anchor="mm", font=sans(size, bold), fill=color
            )


def shop(view, lanes):
    """Ceiling, floor and the far wall with the way out."""
    left, right = -3 * PITCH, (lanes + 2) * PITCH
    view.face(
        [
            (left, NEAR, CEILING),
            (right, NEAR, CEILING),
            (right, BACK, CEILING),
            (left, BACK, CEILING),
        ],
        "#f1efe9",
    )
    for y in range(3, int(BACK), 3):  # strip lights
        for x in np.arange(left + 1, right, PITCH):
            view.face(
                [
                    (x, y, CEILING - 0.02),
                    (x + 1.4, y, CEILING - 0.02),
                    (x + 1.4, y + 0.25, CEILING - 0.02),
                    (x, y + 0.25, CEILING - 0.02),
                ],
                "#ffffff",
                1.3,
            )
    view.face(
        [(left, NEAR, 0), (right, NEAR, 0), (right, BACK, 0), (left, BACK, 0)],
        "#cfc9bb",
    )
    for y in np.arange(1, BACK, 1.0):  # floor tiles
        view.pen.line(
            [view.at(left, y, 0), view.at(right, y, 0)],
            fill=shade("#b9b2a2", y),
            width=SS,
        )
    for x in np.arange(left, right, 1.0):
        view.pen.line(
            [view.at(x, NEAR, 0), view.at(x, BACK, 0)], fill="#bdb6a6", width=SS
        )
    view.face(
        [
            (left, BACK, 0),
            (right, BACK, 0),
            (right, BACK, CEILING),
            (left, BACK, CEILING),
        ],
        "#e7e2d6",
    )
    for x in np.arange(left + 0.5, right - 2, 3.2):  # shop-front windows
        view.face(
            [
                (x, BACK - 0.01, 0.9),
                (x + 2.6, BACK - 0.01, 0.9),
                (x + 2.6, BACK - 0.01, 3.3),
                (x, BACK - 0.01, 3.3),
            ],
            "#a9cfe6",
        )
    mid = (lanes - 1) * PITCH / 2
    view.face(
        [
            (mid - 1.6, BACK - 0.02, 0),
            (mid + 1.6, BACK - 0.02, 0),
            (mid + 1.6, BACK - 0.02, 2.6),
            (mid - 1.6, BACK - 0.02, 2.6),
        ],
        "#6f8b98",
    )
    view.face(
        [
            (mid - 0.9, BACK - 0.03, 2.75),
            (mid + 0.9, BACK - 0.03, 2.75),
            (mid + 0.9, BACK - 0.03, 3.2),
            (mid - 0.9, BACK - 0.03, 3.2),
        ],
        "#2e8b57",
    )
    view.text(mid, BACK - 0.03, 2.97, "EXIT", 0.26, "#ffffff")


def sign(view, number, x, kind):
    from . import SIGNS

    y, low, high, half = HEAD + 1.2, 2.72, 3.72, 1.12
    lit = kind != "closed"
    board = {"express": "#b3261e", "self": "#1f5fa8", "closed": "#4a4d52"}.get(
        kind, "#1f6b45"
    )
    for side in (-0.8, 0.8):  # hangers
        view.pen.line(
            [view.at(x + side, y, high), view.at(x + side, y, CEILING)],
            fill="#8d8d8d",
            width=SS,
        )
    view.face(
        [
            (x - half, y, low),
            (x + half, y, low),
            (x + half, y, high),
            (x - half, y, high),
        ],
        board,
    )
    title, rule = SIGNS[kind]
    ink = "#ffffff" if lit else "#b9bcc0"
    view.text(x - half + 0.34, y, (low + high) / 2, str(number), 0.5, ink)
    view.text(x + 0.26, y, high - 0.3, title, 0.17 if len(title) < 9 else 0.135, ink)
    if rule:
        view.face(
            [
                (x - half + 0.66, y, low + 0.1),
                (x + half - 0.06, y, low + 0.1),
                (x + half - 0.06, y, low + 0.46),
                (x - half + 0.66, y, low + 0.46),
            ],
            "#fff3c4",
        )
        view.text(
            x + 0.3, y, low + 0.28, rule, 0.1 if len(rule) < 12 else 0.085, "#1c1c1c"
        )
    lamp = "#58e07a" if lit else "#5b2a2a"
    cx, cy = view.at(x, y, high + 0.22)
    r = 0.13 * FOCAL / y
    view.pen.ellipse((cx - r, cy - r, cx + r, cy + r), fill=lamp, outline="#333333")


def till(view, x, kind):
    """The counter to the right of the queue, or four machines for self-checkout."""
    if kind == "self":
        for dx, dy in ((0.95, 0.4), (0.95, 2.0), (-0.95, 0.4), (-0.95, 2.0))[::-1]:
            view.box(
                x + dx - 0.3,
                x + dx + 0.3,
                HEAD + dy,
                HEAD + dy + 0.6,
                0,
                1.0,
                "#d9dde2",
            )
            view.box(
                x + dx - 0.22,
                x + dx + 0.22,
                HEAD + dy,
                HEAD + dy + 0.1,
                1.0,
                1.45,
                "#22303c",
            )
        return
    view.box(x + 0.6, x + 1.25, HEAD + 2.2, HEAD + 3.0, 0, 1.25, "#8a8f96")  # till
    view.box(x + 0.6, x + 1.25, HEAD - 0.4, HEAD + 2.2, 0, 0.9, "#c9ccd1")
    view.face(
        [
            (x + 0.68, HEAD - 0.3, 0.905),
            (x + 1.17, HEAD - 0.3, 0.905),
            (x + 1.17, HEAD + 1.9, 0.905),
            (x + 0.68, HEAD + 1.9, 0.905),
        ],
        "#2b2d31",
    )
    if kind == "closed":  # a chain across the way in
        view.pen.line(
            [view.at(x - 0.75, HEAD - 0.4, 0.95), view.at(x + 0.6, HEAD - 0.4, 0.95)],
            fill="#b3261e",
            width=3 * SS,
        )


def trolley(view, x, y, shopper):
    """A wire trolley ahead of its shopper, with the goods you can see through it."""
    rng = np.random.default_rng(shopper["goods"])
    full = shopper["load"] == "full trolley"
    x0, x1, y0, y1 = x - 0.3, x + 0.3, y + 0.42, y + 1.22
    view.box(x0, x1, y0, y1, 0.18, 0.24, "#7c8087")
    layers = 3 if full else 1
    for layer in range(layers)[:: -1 if EYE > 1.4 else 1][::-1]:
        for row in (2, 1, 0):
            for col in range(2):
                if not full and rng.random() < 0.35:
                    continue
                bx = x0 + 0.03 + col * 0.28 + rng.uniform(0, 0.03)
                by = y0 + 0.03 + row * 0.26
                bz = 0.5 + layer * 0.24
                tall = rng.uniform(0.14, 0.24)
                view.box(
                    bx,
                    bx + 0.24,
                    by,
                    by + 0.22,
                    bz,
                    bz + tall,
                    GOODS[rng.integers(len(GOODS))],
                )
    wire = shade("#6d7279", y)
    for a, b in (
        ((x0, y0, 0.5), (x0, y1, 0.5)),
        ((x1, y0, 0.5), (x1, y1, 0.5)),
        ((x0, y0, 1.0), (x0, y1, 1.0)),
        ((x1, y0, 1.0), (x1, y1, 1.0)),
        ((x0, y0, 0.5), (x1, y0, 0.5)),
        ((x0, y0, 1.0), (x1, y0, 1.0)),
        ((x0, y0, 0.5), (x0, y0, 1.0)),
        ((x1, y0, 0.5), (x1, y0, 1.0)),
        ((x0, y1, 0.5), (x0, y1, 1.0)),
        ((x1, y1, 0.5), (x1, y1, 1.0)),
        ((x0, y0, 0.75), (x0, y1, 0.75)),
        ((x1, y0, 0.75), (x1, y1, 0.75)),
        ((x0, y0, 1.0), (x0, y0 - 0.14, 1.06)),
        ((x1, y0, 1.0), (x1, y0 - 0.14, 1.06)),
        ((x0, y0 - 0.14, 1.06), (x1, y0 - 0.14, 1.06)),
        ((x0, y0, 0.5), (x0, y0, 0.2)),
        ((x1, y0, 0.5), (x1, y0, 0.2)),
        ((x0, y1, 0.5), (x0, y1, 0.2)),
        ((x1, y1, 0.5), (x1, y1, 0.2)),
    ):
        if max(a[1], b[1]) > NEAR:
            view.pen.line(
                [view.at(*a), view.at(*b)],
                fill=wire,
                width=max(SS, int(0.02 * FOCAL / y)),
            )


def figure(view, x, y, who):
    """One shopper seen from behind."""
    px = FOCAL / y
    cx, _ = view.at(x, y, 0)
    tall = who["height"]

    def up(z):
        return HEIGHT * SS / 2 - (z - EYE) * px

    def block(left, low, wide, high, color, radius=0.0, light=1.0):
        view.pen.rounded_rectangle(
            (cx + left * px, up(high), cx + (left + wide) * px, up(low)),
            radius * px,
            fill=shade(color, y, light),
        )

    view.pen.ellipse(
        (cx - 0.3 * px, up(0) - 0.05 * px, cx + 0.3 * px, up(0) + 0.05 * px),
        fill=shade("#a8a294", y),
    )
    for left in (-0.16, 0.02):
        block(left, 0, 0.14, 0.5 * tall, who["legs"])
        block(left - 0.01, 0, 0.16, 0.05, "#1c1c1f")
    for left in (-0.31, 0.22):
        block(left, 0.5 * tall, 0.09, 0.8 * tall, who["top"], 0.04, 0.8)
        block(left + 0.01, 0.47 * tall, 0.07, 0.52 * tall, who["skin"], 0.03)
    body = [(-0.25, 0.83), (0.25, 0.83), (0.2, 0.46), (-0.2, 0.46)]
    view.pen.polygon(
        [(cx + a * px, up(b * tall)) for a, b in body], fill=shade(who["top"], y)
    )
    block(-0.25, 0.76 * tall, 0.5, 0.835 * tall, who["top"], 0.05)
    block(-0.05, 0.82 * tall, 0.1, 0.87 * tall, who["skin"])
    view.pen.ellipse(
        (cx - 0.09 * px, up(tall), cx + 0.09 * px, up(tall - 0.23)),
        fill=shade(who["hair"], y),
    )
    if who["load"] == "basket":  # carried at their side
        rng = np.random.default_rng(who["goods"])
        block(0.3, 0.36 * tall, 0.34, 0.36 * tall + 0.2, "#c8372d", 0.02)
        for i in range(3):
            block(
                0.32 + i * 0.1,
                0.36 * tall + 0.2,
                0.09,
                0.36 * tall + 0.2 + rng.uniform(0.04, 0.1),
                GOODS[rng.integers(len(GOODS))],
            )
        view.pen.arc(
            (
                cx + 0.32 * px,
                up(0.36 * tall + 0.42),
                cx + 0.62 * px,
                up(0.36 * tall + 0.1),
            ),
            180,
            360,
            fill=shade("#7a1f19", y),
            width=max(SS, int(0.025 * px)),
        )


def classic(state):
    """The picture from where you stand, facing the checkouts."""
    view = View(state["x"])
    lanes = state["lanes"]
    shop(view, len(lanes))
    for number, lane in enumerate(lanes, 1):
        sign(view, number, (number - 1) * PITCH, lane["kind"])
    # Far side first on each side of you, so nearer lanes cover farther ones.
    order = sorted(range(len(lanes)), key=lambda i: -abs(i * PITCH - view.x))
    for i in order:
        x = i * PITCH
        till(view, x, lanes[i]["kind"])
        for place, shopper in enumerate(lanes[i]["queue"]):
            y = HEAD - place * GAP
            if shopper["load"] != "basket":
                trolley(view, x, y, shopper)
            figure(view, x, y, shopper)
    image = view.image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(image)
    face = sans(15)
    wide = face.getlength(state["note"]) + 18
    pen.rounded_rectangle(
        (WIDTH / 2 - wide / 2, HEIGHT - 30, WIDTH / 2 + wide / 2, HEIGHT - 6),
        6,
        fill="#111114",
    )
    pen.text(
        (WIDTH / 2, HEIGHT - 18), state["note"], anchor="mm", font=face, fill="#f4f3ee"
    )
    return image


@lru_cache(maxsize=40)
def background(view):
    with Image.open(Path(__file__).with_name("views") / f"{view}.jpg") as source:
        return source.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def checkout(state, index):
    """The saved queue plus the sign assigned to this position in this shop."""
    from . import SIGNS

    lane = state["lanes"][index]
    image = background(lane["view"]).copy()
    pen = ImageDraw.Draw(image)
    title, rule = SIGNS[lane["kind"]]
    sign = "   /   ".join(filter(None, (f"LANE {index + 1}", title, rule)))
    if lane["trainee"]:
        sign += "   /   TRAINEE"
    if lane["bagger"]:
        sign += "   /   BAGGER"
    color = "#9b2929" if lane["kind"] == "closed" else "#00523e"
    face = sans(20, bold=True)
    wide = face.getlength(sign) + 32
    pen.rounded_rectangle(
        (WIDTH - wide - 15, 14, WIDTH - 15, 57), 8, fill=color, outline="white", width=2
    )
    pen.text((WIDTH - 31, 35), sign, fill="white", font=face, anchor="rm")
    face = sans(16)
    pen.rounded_rectangle(
        (14, HEIGHT - 43, face.getlength(state["note"]) + 42, HEIGHT - 12),
        7,
        fill="#152328",
    )
    pen.text((28, HEIGHT - 28), state["note"], fill="white", font=face, anchor="lm")
    return image


def draw(state):
    """Integer positions are observations. Films slide between adjacent views."""
    if "view" not in state["lanes"][0]:
        return classic(state)
    left = floor(state["x"])
    offset = round((state["x"] - left) * WIDTH)
    image = checkout(state, left)
    if offset:
        image.paste(image.copy(), (-offset, 0))
        image.paste(checkout(state, left + 1), (WIDTH - offset, 0))
    return image
