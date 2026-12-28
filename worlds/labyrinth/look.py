"""Draw the line board as birch plywood under a lamp: grain, shadows and a steel marble."""

import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .scene import COLS, ROWS
from .scene import HOLE as MAZE_HOLE

WIDTH, HEIGHT = 960, 640
BALL, HOLE, TALL = 0.2, 0.27, 0.26
LEAN, RISE = 0.16, math.radians(57)
AWAY, ZOOM = 15.0, 1330.0
EDGE, DEEP = 0.42, 0.55  # the frame's width and the box's depth
INCH = 112  # texture pixels to one cell
OVER = 2  # the picture is drawn this many times larger, then shrunk
LAMP = np.array((-0.45, -0.5, 0.74))
BIRCH, WALNUT = (226, 190, 136), (120, 76, 44)


def lens(tilt):
    """A function from a point on the board (x, y, height) to the picture."""

    def see(x, y, z=0.0):
        px, py = x - COLS / 2, y - ROWS / 2
        pz = z - LEAN * (px * tilt[0] + py * tilt[1])
        deep = AWAY - py * math.cos(RISE) - pz * math.sin(RISE)
        down = py * math.sin(RISE) - pz * math.cos(RISE)
        return (
            OVER * (WIDTH / 2 + ZOOM * px / deep),
            OVER * (318 + ZOOM * down / deep),
        )

    return see


def cloud(rng, shape, grid):
    """Smooth noise from -1 to 1."""
    small = rng.random((max(2, shape[0] // grid[0]), max(2, shape[1] // grid[1])))
    image = Image.fromarray((small * 255).astype(np.uint8))
    return np.asarray(image.resize(shape[::-1], Image.BICUBIC), dtype=float) / 127.5 - 1


def wood(rng, shape, color, plank=0):
    """Grain running left to right: long streaks, growth rings and a little speckle."""
    y, _ = np.mgrid[: shape[0], : shape[1]]
    bend = 9 * cloud(rng, shape, (90, 260)) + 3 * cloud(rng, shape, (30, 120))
    rings = np.sin((y + bend) / 4.6) * 0.5 + np.sin((y + bend) / 13.0) * 0.5
    tone = 1 + 0.045 * rings + 0.05 * cloud(rng, shape, (5, 160))
    tone += 0.035 * cloud(rng, shape, (160, 300)) + 0.012 * rng.standard_normal(shape)
    if plank:
        tone += 0.03 * (cloud(rng, (shape[0] // plank + 1, 2), (1, 1))[y // plank, 0])
    return np.clip(tone[..., None] * np.array(color), 0, 255)


def spot(xy):
    return (EDGE + xy[0]) * INCH, (EDGE + xy[1]) * INCH


def disc(d, xy, r, **style):
    x, y = spot(xy)
    d.ellipse((x - r * INCH, y - r * INCH, x + r * INCH, y + r * INCH), **style)


def board(state):
    """The board from straight above, before the camera: wood, line, holes and shadows."""
    seed = state["start"] if "start" in state else state["line"]
    rng = np.random.default_rng(int(np.abs(seed).sum() * 1e6) % 2**32)
    size = (round((ROWS + 2 * EDGE) * INCH), round((COLS + 2 * EDGE) * INCH))
    top = wood(rng, size, BIRCH)
    frame = wood(rng, size, WALNUT)
    inner = np.zeros(size, bool)
    a, b = round(EDGE * INCH), round((EDGE + ROWS) * INCH)
    inner[a:b, a : round((EDGE + COLS) * INCH)] = True
    image = Image.fromarray(np.where(inner[..., None], top, frame).astype(np.uint8))
    shade = Image.new("L", size[::-1], 0)
    s = ImageDraw.Draw(shade)
    s.rectangle((0, 0, size[1], size[0]), fill=150)
    s.rectangle((a + 4, a + 4, size[1] - a - 4, b - 4), fill=0)
    for left, up, right, base in state["bars"][4:]:
        s.rectangle(
            (*spot((left + 0.05, up + 0.06)), *spot((right + 0.1, base + 0.12))),
            fill=170,
        )
    shade = shade.filter(ImageFilter.GaussianBlur(INCH * 0.09))
    s = ImageDraw.Draw(shade)
    s.rectangle((0, 0, size[1], a - 1), fill=0)
    s.rectangle((0, b, size[1], size[0]), fill=0)
    s.rectangle((0, 0, a - 1, size[0]), fill=0)
    s.rectangle((size[1] - a, 0, size[1], size[0]), fill=0)
    image = Image.composite(
        Image.new("RGB", image.size, (40, 26, 14)),
        image,
        shade.point(lambda v: v * 0.55),
    )
    if "start" in state:
        # The 3D maze cuts real holes. Only the start and goal rings are painted.
        d = ImageDraw.Draw(image)
        disc(d, state["start"], 0.36, outline="#3f6fb5", width=round(0.04 * INCH))
        disc(d, state["goal"], MAZE_HOLE + 0.13, fill="#229747")
        return image
    paint = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(paint)
    ink = (34, 30, 28, 235)
    d.line(
        [spot(p) for p in state["line"]],
        fill=ink,
        width=round(0.075 * INCH),
        joint="curve",
    )
    disc(d, state["line"][0], 0.3, outline=ink, width=round(0.05 * INCH))
    disc(d, state["line"][0], 0.09, fill=ink)
    disc(d, state["goal"], HOLE + 0.13, fill=(46, 150, 82, 255))
    for hole in (*state["holes"], state["goal"]):
        disc(d, hole, HOLE + 0.025, fill=(150, 112, 70, 255))
        disc(d, hole, HOLE, fill=(92, 62, 36, 255))
        disc(d, (hole[0], hole[1] + 0.085), HOLE * 0.86, fill=(16, 11, 8, 255))
    cut = Image.new("L", image.size, 0)
    c = ImageDraw.Draw(cut)
    for hole in (*state["holes"], state["goal"]):
        disc(c, hole, HOLE, fill=255)
    paint.putalpha(ImageChops.lighter(paint.getchannel("A"), cut))
    hollow = Image.composite(paint, Image.new("RGBA", image.size, (0, 0, 0, 0)), cut)
    paint = paint.filter(ImageFilter.GaussianBlur(0.8))
    image.paste(paint, (0, 0), paint)
    hollow = hollow.filter(ImageFilter.GaussianBlur(1.6))
    image.paste(hollow, (0, 0), cut.filter(ImageFilter.GaussianBlur(1.0)))
    return image


def warp(points):
    """PIL's eight numbers for the view that puts the texture's corners on these points."""
    w, h = (COLS + 2 * EDGE) * INCH, (ROWS + 2 * EDGE) * INCH
    rows, right = [], []
    for (x, y), (u, v) in zip(points, ((0, 0), (w, 0), (w, h), (0, h)), strict=True):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        right += [u, v]
    return np.linalg.solve(np.array(rows, dtype=float), np.array(right, dtype=float))


def table():
    """A dark desk with the lamp's pool of light on it."""
    y, x = np.mgrid[: HEIGHT * OVER, : WIDTH * OVER]
    far = np.hypot((x / OVER - 430) / 620, (y / OVER - 300) / 430)
    glow = np.clip(1.12 - 0.62 * far**1.6, 0.25, 1.2)
    rng = np.random.default_rng(7)
    felt = 1 + 0.02 * rng.standard_normal(glow.shape)
    return np.clip((glow * felt)[..., None] * np.array((58, 66, 70)), 0, 255).astype(
        np.uint8
    )


def steel(size):
    """A polished steel ball: the lamp's highlight, the room above and the wood below."""
    y, x = (np.mgrid[:size, :size] + 0.5) / size * 2 - 1
    r2 = x**2 + y**2
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    normal = np.stack((x, y * 0.82 - z * 0.57, z * 0.82 + y * 0.57), axis=-1)
    back = 2 * normal[..., 2:3] * normal - np.array((0, 0, 1.0))
    up = back[..., 2]
    sky, dark, floor = (
        np.array((232, 236, 242.0)),
        np.array((48, 50, 56.0)),
        np.array((176, 150, 118.0)),
    )
    high = np.clip((up - 0.02) / 0.3, 0, 1)[..., None]
    low = np.clip((-up - 0.02) / 0.5, 0, 1)[..., None]
    color = dark + (sky - dark) * high**0.7 + (floor - dark) * low**0.8
    color *= (0.62 + 0.38 * np.clip(normal @ LAMP, 0, 1))[..., None]
    color *= (0.35 + 0.65 * z**0.5)[..., None]
    shine = np.clip(back @ LAMP, 0, 1) ** 120
    color = color + 255 * shine[..., None] * 1.5
    alpha = np.clip((1 - np.sqrt(r2)) * size / 2, 0, 1)
    rgba = np.dstack((np.clip(color, 0, 255), alpha * 255)).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


CACHE = {}


def cached(key, make):
    if key not in CACHE:
        if len(CACHE) > 6:
            CACHE.clear()
        CACHE[key] = make()
    return CACHE[key]


def tint(color, k):
    return tuple(max(0, min(255, round(c * k))) for c in color)


def block(d, see, box):
    """A wall: the faces the player can see, far side first."""
    left, top, right, base = box
    side = right if (left + right) / 2 < COLS / 2 else left
    d.polygon(
        [see(side, top), see(side, base), see(side, base, TALL), see(side, top, TALL)],
        fill=tint(WALNUT, 0.78),
    )
    d.polygon(
        [
            see(left, base),
            see(right, base),
            see(right, base, TALL),
            see(left, base, TALL),
        ],
        fill=tint(WALNUT, 0.6),
    )
    lid = [
        see(left, top, TALL),
        see(right, top, TALL),
        see(right, base, TALL),
        see(left, base, TALL),
    ]
    d.polygon(lid, fill=tint(WALNUT, 1.18))
    d.line([lid[0], lid[1]], fill=tint(WALNUT, 1.4), width=OVER)
    d.line([lid[3], lid[2]], fill=tint(WALNUT, 0.9), width=OVER)


def marble(image, see, ball, sunk):
    z = -0.16 if sunk else BALL
    x, y = see(ball[0], ball[1], z)
    r = float(see(ball[0] + BALL, ball[1], z)[0] - x) * (0.78 if sunk else 1)
    if not sunk:
        soft = Image.new("L", image.size, 0)
        sx, sy = see(ball[0] + 0.09, ball[1] + 0.1)
        ImageDraw.Draw(soft).ellipse(
            (sx - r * 1.05, sy - r * 0.62, sx + r * 1.05, sy + r * 0.62), fill=150
        )
        box = (int(sx - 3 * r), int(sy - 3 * r), int(sx + 3 * r), int(sy + 3 * r))
        part = soft.crop(box).filter(ImageFilter.GaussianBlur(r * 0.22))
        image.paste((20, 12, 6), box, part)
    size = max(2, round(2 * r))
    ball_image = cached("steel", lambda: steel(160)).resize((size, size), Image.LANCZOS)
    if sunk:
        dim = ball_image.getchannel("A")
        ball_image = Image.merge(
            "RGBA", (*ball_image.convert("RGB").point(lambda v: v * 0.5).split(), dim)
        )
    image.paste(ball_image, (round(x - r), round(y - r)), ball_image)


def draw(state):
    key = state["line"].tobytes() + np.asarray(state["bars"]).tobytes()
    top = cached(key, lambda: board(state))
    desk = cached("desk", table)
    see = lens(state["tilt"])
    low, high = -EDGE, COLS + EDGE
    deep = ROWS + EDGE
    corners = [see(low, low), see(high, low), see(high, deep), see(low, deep)]
    image = Image.fromarray(desk)
    cast = Image.new("L", image.size, 0)
    under = [
        see(low + 0.5, low + 0.9, -DEEP * 2.2),
        see(high + 0.7, low + 0.9, -DEEP * 2.2),
    ]
    under += [
        see(high + 0.7, deep + 0.5, -DEEP * 2.2),
        see(low + 0.5, deep + 0.5, -DEEP * 2.2),
    ]
    ImageDraw.Draw(cast).polygon(under, fill=165)
    image.paste((12, 14, 16), (0, 0), cast.filter(ImageFilter.GaussianBlur(26)))
    d = ImageDraw.Draw(image)
    front = [
        see(low, deep, TALL),
        see(high, deep, TALL),
        see(high, deep, -DEEP),
        see(low, deep, -DEEP),
    ]
    d.polygon(front, fill=tint(WALNUT, 0.55))
    d.line([front[3], front[2]], fill=tint(WALNUT, 0.35), width=2 * OVER)
    knob = see(COLS / 2, deep, -DEEP * 0.5)
    r = 0.2 * (corners[2][0] - corners[3][0]) / (COLS + 2 * EDGE)
    d.ellipse(
        (knob[0] - r, knob[1] - r * 0.9, knob[0] + r, knob[1] + r * 0.9),
        fill=tint(WALNUT, 0.36),
    )
    d.ellipse(
        (knob[0] - r * 0.6, knob[1] - r * 0.55, knob[0] + r * 0.6, knob[1] + r * 0.55),
        fill=tint(WALNUT, 0.7),
    )
    shape = Image.new("L", image.size, 0)
    ImageDraw.Draw(shape).polygon(
        [see(0, 0), see(COLS, 0), see(COLS, ROWS), see(0, ROWS)], fill=255
    )
    flat = top.transform(
        image.size, Image.PERSPECTIVE, tuple(warp(corners)), Image.BICUBIC
    )
    image.paste(flat, (0, 0), shape)
    d = ImageDraw.Draw(image)
    inside = [see(0, 0), see(COLS, 0), see(COLS, ROWS), see(0, ROWS)]
    raised = [
        see(0, 0, TALL),
        see(COLS, 0, TALL),
        see(COLS, ROWS, TALL),
        see(0, ROWS, TALL),
    ]
    d.polygon([inside[0], inside[1], raised[1], raised[0]], fill=tint(WALNUT, 0.62))
    d.polygon([inside[0], inside[3], raised[3], raised[0]], fill=tint(WALNUT, 0.8))
    d.polygon([inside[1], inside[2], raised[2], raised[1]], fill=tint(WALNUT, 0.8))
    rim = [
        see(low, low, TALL),
        see(high, low, TALL),
        see(high, deep, TALL),
        see(low, deep, TALL),
    ]
    lid = top.transform(image.size, Image.PERSPECTIVE, tuple(warp(rim)), Image.BICUBIC)
    ring = Image.new("L", image.size, 0)
    ImageDraw.Draw(ring).polygon(rim, fill=255)
    ImageDraw.Draw(ring).polygon(raised, fill=0)
    near = Image.new("L", image.size, 0)
    ImageDraw.Draw(near).polygon([raised[3], raised[2], rim[2], rim[3]], fill=255)
    image.paste(lid, (0, 0), ImageChops.subtract(ring, near))
    veil = Image.new("RGBA", image.size, (0, 0, 0, 0))
    v = ImageDraw.Draw(veil)
    ghosts = state["trail"]
    for k, place in enumerate(ghosts):
        if np.hypot(*(np.asarray(place) - state["ball"])) < 0.02:
            continue
        x, y = see(place[0], place[1], 0.02)
        r = 0.085 * (see(place[0] + 1, place[1])[0] - see(place[0], place[1])[0])
        strength = round(70 + 150 * (k + 1) / len(ghosts))
        v.ellipse(
            (x - r, y - r * 0.6, x + r, y + r * 0.6),
            fill=(238, 242, 248, strength),
            outline=(60, 70, 84, strength),
        )
    image.paste(veil, (0, 0), veil)
    d = ImageDraw.Draw(image)
    sunk = state["sunk"]
    if sunk:
        marble(image, see, state["ball"], True)
    placed = sunk
    for box in sorted(state["bars"][4:], key=lambda b: (b[3], b[1])):
        if not placed and box[3] > state["ball"][1] + 0.05:
            marble(image, see, state["ball"], False)
            placed = True
            d = ImageDraw.Draw(image)
        block(d, see, box)
    if not placed:
        marble(image, see, state["ball"], False)
    image.paste(lid, (0, 0), near)
    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)
