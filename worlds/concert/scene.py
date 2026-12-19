"""Draw the venue as a camera above the floor sees it: a lit crowd of people, no markers."""

import hashlib
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from worlds.fonts import sans

COLS, ROWS, CELL = 9, 10, 60
BANNER, STAGE = 76, 64
TOP = BANNER + STAGE
WIDTH, HEIGHT = COLS * CELL, TOP + ROWS * CELL
S = 2  # drawn at twice the size and scaled down, so edges are soft like footage

HATS = {
    "red": (214, 48, 49),
    "white": (240, 240, 235),
    "yellow": (245, 205, 50),
    "blue": (50, 110, 220),
}
TOPS = {
    "orange": (235, 125, 40),
    "green": (60, 160, 80),
    "pink": (235, 120, 170),
    "purple": (130, 80, 180),
    "white": (232, 232, 228),
    "red": (190, 45, 50),
}
PLAIN = [(38, 38, 42), (70, 100, 150), (130, 130, 135), (92, 70, 52), (28, 44, 80)]
DULL = [(30, 30, 34), (58, 60, 66), (74, 52, 40), (40, 56, 44)]
HAIR = [(28, 22, 18), (60, 40, 24), (110, 75, 40), (200, 170, 100), (150, 60, 30)]
SKIN = [(236, 200, 170), (214, 170, 135), (170, 120, 85), (110, 75, 55)]
HOODIE = (40, 200, 185)  # yours; nobody else wears it


def outfits(player, friend, crowd):
    """Clothes for everyone on a starting floor, fixed by the floor itself.

    The friend's cap and jacket are named in the message. A few strangers share the cap
    or the jacket, never both.
    """
    people = sorted(crowd)
    digest = hashlib.sha256(repr((player, friend, people)).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    hat = list(HATS)[rng.integers(len(HATS))]
    top = list(TOPS)[rng.integers(len(TOPS))]

    def person(cap=None, jacket=None):
        return {
            "hat": cap,
            "top": TOPS[jacket] if jacket else None,
            "plain": PLAIN[rng.integers(len(PLAIN))],
            "hair": HAIR[rng.integers(len(HAIR))],
            "skin": SKIN[rng.integers(len(SKIN))],
            "dx": float(rng.uniform(-0.13, 0.13)),
            "dy": float(rng.uniform(-0.13, 0.13)),
            "turn": float(rng.normal(0, 0.3)),
            "arms": bool(rng.random() < 0.3),
            "phone": bool(rng.random() < 0.12),
            "build": float(rng.uniform(0.9, 1.1)),
        }

    looks = {}
    for cell in people:
        cap = None
        if rng.random() < 0.3:  # most caps and beanies are dark
            dull = DULL[rng.integers(len(DULL))]
            cap = list(HATS)[rng.integers(len(HATS))] if rng.random() < 0.4 else dull
        jacket = list(TOPS)[rng.integers(len(TOPS))] if rng.random() < 0.4 else None
        if cap == hat and jacket == top:
            jacket = None
        looks[cell] = person(cap, jacket)
    # Look-alikes: the same cap on another jacket, the same jacket under another head.
    spare = [people[i] for i in rng.permutation(len(people))[:5]]
    others = [name for name in TOPS if name != top]
    for i, cell in enumerate(spare):
        if i < 3:
            looks[cell] = person(hat, others[rng.integers(len(others))])
        else:
            looks[cell] = person(None, top)
    looks[friend] = person(hat, top)
    looks[friend]["arms"] = False
    looks["you"] = {**person(), "hood": True, "arms": False, "phone": False}
    return looks, f"{hat} cap and {top} jacket"


def stranger(cell):
    """Someone who walked in after the floor was dressed."""
    rng = np.random.default_rng(cell[0] * 31 + cell[1])
    return {
        "hat": None,
        "top": None,
        "plain": PLAIN[rng.integers(len(PLAIN))],
        "hair": HAIR[rng.integers(len(HAIR))],
        "skin": SKIN[rng.integers(len(SKIN))],
        "dx": 0.0,
        "dy": 0.0,
        "turn": 0.0,
        "arms": False,
        "phone": False,
        "build": 1.0,
    }


@lru_cache
def venue():
    """Stage, barrier and floor under coloured stage light, before anyone walks in."""
    w, h = WIDTH * S, (HEIGHT - BANNER) * S
    rng = np.random.default_rng(5)
    grain = rng.normal(0, 5, (h // 4, w // 4))
    base = np.clip(46 + grain, 0, 255).astype(np.uint8)
    im = Image.fromarray(base).resize((w, h), Image.Resampling.BICUBIC).convert("RGB")
    d = ImageDraw.Draw(im)
    for _ in range(40):  # scuffs and spilled drinks
        x, y = rng.integers(w), rng.integers(STAGE * S, h)
        r = int(rng.integers(6, 26))
        shade = int(rng.integers(30, 44))
        d.ellipse((x - r, y - r // 2, x + r, y + r // 2), fill=(shade,) * 3)
    for x in range(0, w, 240):  # floor panel seams
        d.line((x, STAGE * S, x, h), fill=(40, 40, 42), width=2)
    # Stage deck, monitors and the crowd barrier.
    d.rectangle((0, 0, w, STAGE * S - 22), fill=(24, 22, 28))
    for x in range(0, w, 34):
        d.line((x, 0, x, STAGE * S - 22), fill=(31, 29, 36), width=2)
    for x in (w * 0.2, w * 0.5, w * 0.8):
        d.polygon(
            [(x - 44, 72), (x + 44, 72), (x + 34, 100), (x - 34, 100)],
            fill=(12, 12, 14),
        )
    d.rectangle((w * 0.42, 14, w * 0.58, 52), fill=(58, 44, 30))  # drum riser
    for x, r in ((0.47, 14), (0.53, 14), (0.5, 20)):
        d.ellipse((w * x - r, 34 - r, w * x + r, 34 + r), fill=(196, 190, 176))
    d.rectangle((0, STAGE * S - 22, w, STAGE * S - 8), fill=(120, 124, 130))
    for x in range(0, w, 56):
        d.rectangle((x, STAGE * S - 22, x + 5, STAGE * S - 2), fill=(70, 72, 78))
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    return im


@lru_cache
def lights():
    """Pools of stage light and the lens darkening toward the corners."""
    w, h = WIDTH * S, (HEIGHT - BANNER) * S
    glow = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(glow)
    for x, y, rx, ry, color in [
        (0.2, 0.2, 0.3, 0.26, (150, 40, 170)),
        (0.78, 0.24, 0.3, 0.28, (30, 90, 190)),
        (0.5, 0.08, 0.38, 0.16, (190, 150, 90)),
        (0.45, 0.62, 0.36, 0.26, (120, 60, 30)),
    ]:
        d.ellipse((w * (x - rx), h * (y - ry), w * (x + rx), h * (y + ry)), fill=color)
    glow = glow.filter(ImageFilter.GaussianBlur(90))
    ys, xs = np.mgrid[0:h, 0:w]
    edge = ((xs / w - 0.5) ** 2 + (ys / h - 0.45) ** 2) ** 0.5
    shade = np.clip(1.08 - 0.5 * edge**1.6, 0, 1.08)[..., None]
    return np.asarray(glow, dtype=np.float32) * 0.28, shade.astype(np.float32)


def spot(cell, look):
    x = (cell[0] + 0.5 + look["dx"]) * CELL * S
    y = (STAGE + (cell[1] + 0.5 + look["dy"]) * CELL) * S
    return x, y


def body(d, shadow, cell, look, fallen=False):
    """One person from above: shoulders, head, and sometimes arms or a phone held up."""
    x, y = spot(cell, look)
    k = look["build"] * S
    turn = look["turn"] + (1.3 if fallen else 0)
    ax, ay = math.cos(turn), math.sin(turn)  # along the shoulders
    fx, fy = ay, -ax  # the way they face: the stage
    top = HOODIE if look.get("hood") else look["top"] or look["plain"]
    wide, deep = 22 * k, 11.5 * k
    corners = []
    for step in range(20):
        a = step * math.tau / 20
        ca, sa = math.cos(a), math.sin(a)  # squared off, like shoulders
        px = wide * math.copysign(abs(ca) ** 0.6, ca)
        py = deep * math.copysign(abs(sa) ** 0.75, sa)
        corners.append((x + px * ax - py * fx, y + px * ay - py * fy))
    shadow.polygon([(px + 7 * S, py + 9 * S) for px, py in corners], fill=150)
    d.polygon(corners, fill=top)
    dark = tuple(int(c * 0.72) for c in top)
    d.line([corners[11], corners[14], corners[17]], fill=dark, width=S)  # back fold
    if look["arms"] or look["phone"]:
        for side in (-1, 1) if look["arms"] else (1,):
            sx, sy = x + side * 17 * k * ax, y + side * 17 * k * ay
            hx, hy = sx + fx * 19 * k, sy + fy * 19 * k
            d.line((sx, sy, hx, hy), fill=top, width=int(6 * k))
            d.ellipse(
                (hx - 3 * k, hy - 3 * k, hx + 3 * k, hy + 3 * k), fill=look["skin"]
            )
            if look["phone"]:
                d.rectangle(
                    (hx - 3 * k, hy - 8 * k, hx + 3 * k, hy - 2 * k),
                    fill=(215, 232, 255),
                )
    r = 8.6 * k
    hx, hy = x + fx * 1.5 * k, y + fy * 1.5 * k
    if look.get("hood"):
        d.ellipse((hx - r * 1.1, hy - r * 1.1, hx + r * 1.1, hy + r * 1.1), fill=HOODIE)
        d.ellipse(
            (hx - r * 0.5, hy - r * 0.5, hx + r * 0.5, hy + r * 0.5),
            fill=tuple(int(c * 0.8) for c in HOODIE),
        )
    elif look["hat"]:
        color = HATS.get(look["hat"], look["hat"])
        bx, by = hx + fx * r * 0.95, hy + fy * r * 0.95  # brim over the face
        d.ellipse((bx - r * 0.7, by - r * 0.7, bx + r * 0.7, by + r * 0.7), fill=color)
        d.ellipse((hx - r, hy - r, hx + r, hy + r), fill=color)
        d.ellipse(
            (hx - r * 0.2, hy - r * 0.2, hx + r * 0.2, hy + r * 0.2),
            fill=tuple(int(c * 0.8) for c in color),
        )
    else:
        nx, ny = hx + fx * r * 0.5, hy + fy * r * 0.5
        d.ellipse(
            (nx - r * 0.75, ny - r * 0.75, nx + r * 0.75, ny + r * 0.75),
            fill=look["skin"],
        )
        d.ellipse((hx - r, hy - r, hx + r, hy + r), fill=look["hair"])


def banner(text, remaining, reason):
    """The message on your phone, the only place the friend is described."""
    im = Image.new("RGB", (WIDTH, BANNER), (14, 14, 16))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8, 8, WIDTH - 8, BANNER - 8), 14, fill=(38, 39, 44))
    d.ellipse((20, 20, 56, 56), fill=(88, 120, 200))
    d.text((38, 38), "M", anchor="mm", font=sans(18, True), fill="white")
    d.text((68, 16), "Maya", font=sans(14, True), fill=(240, 240, 240))
    clock = {
        "walking": f"set starts in {remaining} s",
        "met friend": "found her",
        "knockdown": "you knocked someone over",
        "out of time": "the set has started",
    }.get(reason, "")
    d.text((WIDTH - 22, 16), clock, anchor="ra", font=sans(13), fill=(255, 190, 110))
    d.text((68, 36), text, font=sans(14), fill=(214, 214, 220))
    return im


def render(
    player, friend, crowd, remaining, reason, looks=None, brief=None, fallen=None
):
    if looks is None:
        looks, brief = outfits(player, friend, crowd)
    w, h = WIDTH * S, (HEIGHT - BANNER) * S
    im = venue().copy()
    shadow = Image.new("L", (w, h))
    people = Image.new("RGBA", (w, h))
    d, ds = ImageDraw.Draw(people), ImageDraw.Draw(shadow)
    you = looks["you"]
    if player == friend:  # side by side once you arrive
        you = {**you, "dx": looks[friend]["dx"] + 0.42, "dy": looks[friend]["dy"] + 0.1}
    for cell in sorted([*crowd, friend], key=lambda c: (c[1], c[0])):
        body(d, ds, cell, looks.get(cell) or stranger(cell), fallen=cell == fallen)
    body(d, ds, player, you)
    shadow = shadow.filter(ImageFilter.GaussianBlur(7))
    im = Image.composite(Image.new("RGB", (w, h), (10, 10, 12)), im, shadow)
    im.paste(people, (0, 0), people)
    glow, shade = lights()
    lit = (np.asarray(im, dtype=np.float32) + glow) * shade
    floor = Image.fromarray(np.clip(lit, 0, 255).astype(np.uint8))
    floor = floor.resize((WIDTH, HEIGHT - BANNER), Image.Resampling.LANCZOS)
    frame = Image.new("RGB", (WIDTH, HEIGHT))
    frame.paste(banner(f"I'm in the {brief}, come find me!", remaining, reason))
    frame.paste(floor, (0, BANNER))
    return np.asarray(frame)
