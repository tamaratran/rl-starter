"""Draw the hall from eye level: walls, stage, lights, then everyone back to front.

Everything that moves is a function of the clock alone, so a replay of the same
commands draws the same pictures. None of it changes where anyone stands.
"""

from functools import lru_cache
from math import cos, exp, hypot, pi, radians, sin, tan

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

from worlds.fonts import sans

WIDTH, HEIGHT = 640, 360
SS = 2  # drawn at twice the size, then shrunk, for smooth edges
EYE, FOV, NEAR = 1.62, 78.0, 0.15
FOCAL = WIDTH * SS / 2 / tan(radians(FOV / 2))
HAZE = (30, 22, 48)
DIM = 0.8  # the hall is dark; the stage lights everyone from the front
BEAT = 2.0  # the band plays at 120 beats a minute
SCREEN = ("#ff4fa3", "#d646c8", "#9a4be0", "#5b62f0", "#35a4f2")
BEAMS = ("#ff5fb0", "#6f7dff", "#58d6ff", "#ffd36a", "#b06bff", "#ff7a5c")
LEGS = ("#23242e", "#2f3a55", "#1b1b1f", "#3d4a6b", "#4a4338")
SHOES = ("#e8e6e0", "#15151a", "#6e2f2a", "#2b2b33")
STAGE, RISE, TOP = 1.5, 1.3, 7.0  # stage depth, stage height, ceiling


@lru_cache(maxsize=4096)
def rgb(color):
    return ImageColor.getrgb(color) if isinstance(color, str) else tuple(color)


def shade(color, k):
    return tuple(min(255, int(v * k)) for v in rgb(color))


def tone(color, depth, glow=0.0, wash=None, dim=DIM):
    """A colour as it looks that far into the haze, under whatever light falls on it."""
    fog = min(0.72, depth / 30)
    out = []
    for i, v in enumerate(rgb(color)):
        lit = v * dim
        if wash is not None:
            lit = lit * (1 + wash[i] * 0.12) + wash[i] * 14
        lit = lit * (1 - fog) + HAZE[i] * fog
        out.append(max(0, min(255, int(lit * (1 - glow) + 255 * glow))))
    return tuple(out)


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

    def wall(self, draw, a, b, low, high, fill):
        """An upright rectangle standing on the floor line from a to b."""
        return self.polygon(draw, [(*a, low), (*b, low), (*b, high), (*a, high)], fill)

    def slab(self, draw, x0, x1, y0, y1, up, fill):
        """A level rectangle at one height."""
        return self.polygon(
            draw, [(x0, y0, up), (x1, y0, up), (x1, y1, up), (x0, y1, up)], fill
        )

    def box(self, draw, x0, x1, y0, y1, low, high, fill, lid=None):
        """A crate seen from the hall: its two near sides, its front, and its lid."""
        for x in (x0, x1):
            self.wall(draw, (x, y0), (x, y1), low, high, shade(fill, 0.7))
        self.wall(draw, (x0, y0), (x1, y0), low, high, fill)
        if high < EYE:
            self.slab(draw, x0, x1, y0, y1, high, lid or shade(fill, 1.25))

    def dot(self, draw, point, radius, fill):
        """A ball of a given radius in metres, drawn as a disc."""
        right, up, depth = self.view([point])[0]
        if depth < NEAR:
            return
        x, y = screen(right, up, depth)
        r = radius * FOCAL / depth
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def screen(right, up, depth):
    return (
        WIDTH * SS / 2 + FOCAL * right / depth,
        HEIGHT * SS / 2 - FOCAL * up / depth,
    )


def pulse(clock):
    """One on the beat, falling away to nothing before the next."""
    return exp(-4 * ((clock * BEAT) % 1))


def lamps(clock, size):
    """Where each moving light hangs, where it lands on the floor, and its colour."""
    wide, deep = size
    out = []
    for i, x in enumerate(range(2, int(wide), 4)):
        fall = x + (-5, 4, -3, 6, -4, 3)[i % 6] + 3.0 * sin(0.5 * clock + i * 1.3)
        back = deep - 9 + 3.0 * sin(0.37 * clock + i * 2.1)
        out.append(((x, deep - STAGE, 6.3), (fall, back), rgb(BEAMS[i % len(BEAMS)])))
    return out


def hall(draw, cam, size, clock):
    wide, deep = size
    mid = wide / 2 - 12  # the stage set was laid out for a hall 24 m across
    draw.rectangle((0, 0, WIDTH * SS, HEIGHT * SS // 2), fill="#0b0912")
    for i in range(24):  # the floor lightens toward your feet
        y = HEIGHT * SS // 2 + i * HEIGHT * SS // 48
        draw.rectangle(
            (0, y, WIDTH * SS, y + HEIGHT * SS // 48 + 1), fill=tone("#3a3340", 26 - i)
        )
    for y in range(2, int(deep), 4):  # roof trusses and the house lights, switched low
        cam.slab(draw, 0, wide, y, y + 0.3, TOP - 0.05, "#191527")
        for x in range(3, int(wide), 6):
            cam.slab(draw, x, x + 0.5, y + 0.05, y + 0.25, TOP - 0.1, "#4a4066")
    for a, b in (((0, 0), (wide, 0)), ((0, 0), (0, deep)), ((wide, 0), (wide, deep))):
        cam.wall(draw, a, b, 0, TOP, "#1d182b")
        cam.wall(draw, a, b, 0, 0.22, "#352e48")
        cam.wall(draw, a, b, 6.6, TOP, "#2b253c")
        cam.wall(draw, a, b, 2.85, 2.95, "#2a2440")  # a dado rail round the room
    for x, inset in ((0.01, 0.02), (wide - 0.01, wide - 0.02)):
        for y in range(2, int(deep), 3):  # acoustic wall pilasters
            cam.wall(draw, (x, y), (x, y + 0.35), 0.22, 6.6, "#27213a")
        for y in range(3, int(deep), 6):  # exit doors, frames, and signs
            cam.wall(draw, (x, y - 0.35), (x, y + 0.85), 0, 2.3, "#2f2942")
            cam.wall(draw, (inset, y - 0.25), (inset, y + 0.75), 0, 2.2, "#110e1a")
            cam.wall(draw, (inset, y + 0.2), (inset, y + 0.3), 0.9, 1.1, "#5b5670")
            cam.wall(draw, (inset, y), (inset, y + 0.5), 2.4, 2.6, "#2fae62")
            cam.wall(draw, (inset, y + 2.8), (inset, y + 3.05), 3.1, 3.55, "#ffd38a")
        for y in range(5, int(deep) - 3, 6):  # tour posters between the doors
            for j, color in enumerate(("#3b2f5e", "#5a2f52")):
                low = 3.3 + j * 1.3
                cam.wall(draw, (inset, y), (inset, y + 0.8), low, low + 1.1, color)
                cam.wall(
                    draw,
                    (inset, y + 0.1),
                    (inset, y + 0.7),
                    low + 0.7,
                    low + 0.95,
                    shade(color, 1.6),
                )
    # The bar runs along the left wall: a lit back shelf of bottles over a dark counter.
    cam.wall(draw, (0.03, 6.4), (0.03, 8.6), 1.15, 2.25, "#3b2a1c")
    for shelf in (1.25, 1.6, 1.95):
        cam.wall(draw, (0.04, 6.5), (0.04, 8.5), shelf, shelf + 0.04, "#ffca7a")
        for k in range(11):
            y = 6.55 + k * 0.18
            color = ("#7fd0a0", "#e9b45a", "#d9655a", "#9fc2e8")[
                (k + int(shelf * 20)) % 4
            ]
            cam.wall(
                draw, (0.05, y), (0.05, y + 0.07), shelf + 0.04, shelf + 0.27, color
            )
    cam.wall(draw, (0.06, 6.4), (0.06, 8.6), 0, 1.1, "#17131f")
    cam.wall(draw, (0.07, 6.4), (0.07, 8.6), 1.06, 1.12, "#8d7a5a")
    cam.wall(draw, (0.04, 6.9), (0.04, 8.1), 2.4, 2.7, "#ff5fb0")  # neon over the bar
    cam.wall(draw, (0.05, 7.0), (0.05, 8.0), 2.47, 2.63, "#ffd0e6")
    # Merchandise hangs high on the right wall, out of the crowd's colours.
    cam.wall(draw, (wide - 0.03, 6.4), (wide - 0.03, 8.6), 2.3, 3.6, "#221c33")
    for k, color in enumerate(("#d9d4c8", "#191920", "#6a5a8a")):
        y = 6.6 + k * 0.7
        cam.wall(draw, (wide - 0.04, y), (wide - 0.04, y + 0.5), 2.55, 3.2, color)
        cam.wall(
            draw, (wide - 0.04, y - 0.08), (wide - 0.04, y + 0.58), 3.0, 3.2, color
        )
    for y in (0.02,):
        cam.wall(draw, (11.2, y), (12.8, y), 0, 2.3, "#110e1a")
        cam.wall(draw, (11.95, y), (12.05, y), 0, 2.3, "#1e1a2b")
        cam.wall(draw, (11.6, y), (12.4, y), 2.4, 2.65, "#2fae62")
    # The sound desk sits against the back wall beside the doors, under a small lamp.
    cam.wall(draw, (14.0, 0.03), (17.0, 0.03), 0, 1.25, "#15121d")
    cam.wall(draw, (14.1, 0.04), (16.9, 0.04), 1.25, 1.5, "#2a2538")
    for k in range(12):
        x = 14.2 + k * 0.22
        cam.wall(
            draw,
            (x, 0.05),
            (x + 0.08, 0.05),
            1.3,
            1.45,
            ("#7dffb0", "#ffd36a", "#ff6b6b")[k % 3],
        )
    cam.wall(draw, (0, deep), (wide, deep), 0, TOP, "#100d1a")
    rows = len(SCREEN)
    drift = (clock * 0.25) % rows  # the picture behind the band scrolls upward
    for i in range(rows * 2):
        low = 2.2 + (i - drift) * 4 / rows / 2 * 2
        low, high = max(2.2, low), min(6.2, low + 4 / rows)
        if high > low:
            cam.wall(
                draw,
                (mid + 5, deep - 0.01),
                (mid + 19, deep - 0.01),
                low,
                high,
                SCREEN[i % rows],
            )
    beat = pulse(clock)
    for k in range(3):  # rings widen on every beat
        r = 0.5 + 0.55 * k + 0.5 * (1 - beat)
        ring = [
            (mid + 12 + r * 1.5 * cos(a), deep - 0.012, 4.2 + r * sin(a))
            for a in np.linspace(0, 2 * pi, 25)[:-1]
        ]
        seen = cam.view(ring + ring[:1])
        if (seen[:, 2] > NEAR).all():
            draw.line(
                [screen(*p) for p in seen],
                fill=shade("#ffe9f6", 0.8 + 0.2 * beat),
                width=max(1, round(0.09 * FOCAL / seen[:, 2].mean())),
            )
    for x in (mid + 1, mid + 20.5):  # side screens carry the singer
        cam.wall(draw, (x, deep - 0.01), (x + 2.5, deep - 0.01), 2.6, 5.4, "#7d6cf0")
        nod = 0.08 * sin(clock * BEAT * pi)
        cam.wall(
            draw, (x + 0.6, deep - 0.012), (x + 1.9, deep - 0.012), 2.6, 3.7, "#2c2456"
        )
        head = [
            (x + 1.25 + nod + 0.42 * cos(a), deep - 0.013, 4.2 + 0.55 * sin(a))
            for a in np.linspace(0, 2 * pi, 17)[:-1]
        ]
        cam.polygon(draw, head, "#2c2456")
    edge = deep - STAGE
    cam.wall(draw, (0, edge), (wide, edge), 0, RISE, "#08070c")
    cam.slab(draw, 0, wide, edge, deep, RISE, "#1c1826")
    # Speaker stacks stand on both ends of the stage and line arrays hang above them.
    for x in (0.4, wide - 1.8):
        cam.box(draw, x, x + 1.4, edge + 0.1, edge + 1.0, RISE, 3.3, "#16141c")
        for low in (1.5, 2.45):
            cone = [
                (x + 0.7 + 0.36 * cos(a), edge + 0.09, low + 0.4 + 0.36 * sin(a))
                for a in np.linspace(0, 2 * pi, 17)[:-1]
            ]
            cam.polygon(draw, cone, "#0a090e")
    for x in (3.4, wide - 4.2):
        for k in range(6):
            low = 4.0 + k * 0.38
            cam.wall(
                draw, (x, edge - 0.3), (x + 0.8, edge - 0.3), low, low + 0.33, "#15131b"
            )
    # The drum riser, the kit, and the amplifiers behind the band.
    cam.box(draw, 10.6, 13.4, deep - 0.75, deep - 0.05, RISE, RISE + 0.35, "#211c2c")
    cam.dot(draw, (12, deep - 0.6, RISE + 0.78), 0.33, "#d9d4c8")
    cam.dot(draw, (12, deep - 0.6, RISE + 0.78), 0.26, "#221d2c")
    for x in (mid + 11.35, mid + 12.65):
        cam.dot(draw, (x, deep - 0.6, RISE + 1.0), 0.17, "#6e6a78")
        cam.wall(
            draw,
            (x - 0.25, deep - 0.55),
            (x + 0.25, deep - 0.55),
            RISE + 1.42,
            RISE + 1.46,
            "#d8b45a",
        )
    for x in (mid + 6.6, mid + 9.0, mid + 14.6, mid + 17.0):
        cam.box(draw, x, x + 0.9, deep - 0.5, deep - 0.1, RISE, RISE + 1.0, "#1a1722")
        cam.wall(
            draw,
            (x + 0.08, deep - 0.51),
            (x + 0.82, deep - 0.51),
            RISE + 0.1,
            RISE + 0.75,
            "#2b2634",
        )
        cam.dot(draw, (x + 0.75, deep - 0.52, RISE + 0.9), 0.03, "#ff5a4a")
    for x in (7.2, 10.2, 13.8, 16.8):  # monitor wedges at the lip of the stage
        cam.box(draw, x, x + 0.7, edge + 0.05, edge + 0.4, RISE, RISE + 0.28, "#121017")
    # The lighting truss over the lip, and a lamp for every beam.
    cam.wall(draw, (0, edge), (wide, edge), 6.5, 6.8, "#2a2634")
    cam.wall(draw, (0, edge), (wide, edge), 6.62, 6.68, "#14121a")
    for x in range(1, int(wide), 1):
        cam.wall(draw, (x - 0.02, edge), (x + 0.02, edge), 6.5, 6.8, "#14121a")
    for x in range(2, int(wide), 2):
        cam.wall(draw, (x - 0.15, edge), (x + 0.15, edge), 6.2, 6.5, "#fff4d6")
    for (x, y, up), _, color in lamps(clock, size):
        cam.wall(
            draw,
            (x - 0.22, y - 0.02),
            (x + 0.22, y - 0.02),
            up - 0.25,
            up + 0.2,
            "#0d0c12",
        )
        cam.dot(draw, (x, y - 0.03, up - 0.05), 0.16, shade(color, 0.9 + 0.3 * beat))
    # The crowd barrier in front of the stage.
    rail = edge - 0.04
    cam.wall(draw, (0, rail), (wide, rail), 1.0, 1.1, "#8a8894")
    cam.wall(draw, (0, rail), (wide, rail), 0.05, 0.9, "#1b1922")
    for x in np.arange(0.5, wide, 1.2):
        cam.wall(
            draw, (x - 0.03, rail - 0.01), (x + 0.03, rail - 0.01), 0, 1.1, "#6f6d7a"
        )


def beams(image, cam, size, clock):
    """Light through the haze: soft shafts, pools on the floor, and the screen's glow."""
    deep = size[1]
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    beat = pulse(clock)
    for i, (lamp, (fx, fy), color) in enumerate(lamps(clock, size)):
        strength = int(58 + 40 * beat * (i % 2 == int(clock * BEAT) % 2))
        for spread, share in ((1.7, 0.6), (0.8, 1.0)):
            cam.polygon(
                draw,
                [lamp, (fx - spread, fy, 0), (fx + spread, fy, 0)],
                (*color, int(strength * share)),
            )
        pool = [
            (fx + 1.9 * cos(a), fy + 1.9 * sin(a), 0.01)
            for a in np.linspace(0, 2 * pi, 17)[:-1]
        ]
        cam.polygon(draw, pool, (*color, 80))
    cam.wall(
        draw, (3.5, deep - 0.05), (20.5, deep - 0.05), 1.6, 6.8, (214, 70, 200, 26)
    )
    layer = layer.filter(ImageFilter.GaussianBlur(3 * SS))
    image.alpha_composite(layer)


def person(draw, cam, at, who, base=0.0, facing=None):
    """One standing figure, seen from behind, from the side, or face on."""
    right, _, depth = cam.view([(*at, 0)])[0]
    if depth < 0.3:
        return
    px = FOCAL / depth  # pixels per metre at that distance
    x = WIDTH * SS / 2 + right * px
    if not -px < x < WIDTH * SS + px:
        return
    if facing is None:  # everyone faces the stage, so this is how far round you are
        away = np.asarray(at) - cam.spot
        facing = away[1] / max(hypot(*away), 1e-6)
    front, sideways = facing < -0.3, abs(facing) <= 0.3
    toward = 1 if cam.right[1] >= 0 else -1  # which way on screen the stage lies
    turn = 0.58 + 0.42 * abs(facing)  # a body is narrower side on
    fine = px > 26  # far figures skip hands, shoes, and faces
    tall, sw = who["height"], who["build"]
    bob, lean, wash = who["bob"], who["lean"], who["wash"]
    dim = 0.95 if front else DIM  # the stage lights faces, not backs
    kit = who["top"]
    dark = shade(kit, 0.72)

    def y(up):
        lift = bob if up > 0.3 * tall else 0
        return HEIGHT * SS / 2 - (base + up + lift - EYE) * px

    def at_(a, up):
        """A point on the body: a metres right of the spine, up metres off the floor."""
        return (x + (a * turn + lean * up / tall) * px, y(up))

    def ink(color, lit=True):
        return tone(color, depth, wash=wash if lit else None, dim=dim)

    def box(left, low, wide, high, color, radius=0.0):
        (x0, y1), (x1, y0) = at_(left, low), at_(left + wide, high)
        if y1 - y0 > 0.5:
            draw.rounded_rectangle(
                (x0, y0, x1, y1),
                min(radius * px, (x1 - x0) / 2, (y1 - y0) / 2),
                fill=ink(color),
            )

    def oval(a, up, rx, ry, color, lit=True):
        cx, cy = at_(a, up)
        draw.ellipse(
            (cx - rx * turn * px, cy - ry * px, cx + rx * turn * px, cy + ry * px),
            fill=ink(color, lit),
        )

    def limb(points, width, color):
        line = [at_(a, up) for a, up in points]
        w = max(1, round(width * px))
        draw.line(line, fill=ink(color), width=w, joint="curve")
        if fine:
            for cx, cy in line:
                draw.ellipse(
                    (cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2), fill=ink(color)
                )

    draw.ellipse(
        (x - 0.3 * px, y(0) - 0.05 * px, x + 0.3 * px, y(0) + 0.05 * px),
        fill=tone("#0c0a12", depth),
    )
    hip = 0.5 * tall
    for foot in (-0.09, 0.09):  # legs taper from hip to ankle and stay planted
        draw.polygon(
            [
                at_(foot - 0.085, hip),
                at_(foot + 0.085, hip),
                (x + (foot + 0.06) * turn * px, y(0.04)),
                (x + (foot - 0.06) * turn * px, y(0.04)),
            ],
            fill=ink(shade(who["legs"], 0.8)),
        )
        if fine:
            draw.rounded_rectangle(
                (
                    x + (foot - 0.07) * turn * px,
                    y(0.09),
                    x + (foot + 0.07) * turn * px,
                    y(0),
                ),
                0.03 * px,
                fill=ink(who["shoes"]),
            )
    shoulder = 0.79 * tall
    pose, swing = who["pose"], who["swing"]
    reach = tall + 0.14
    arms = {
        -1: [(-sw, shoulder), (-sw - 0.035, 0.63 * tall), (-sw - 0.01, 0.47 * tall)],
        1: [(sw, shoulder), (sw + 0.035, 0.63 * tall), (sw + 0.01, 0.47 * tall)],
    }
    if pose == "phone":  # one arm up, filming
        arms[1] = [(sw, shoulder), (sw + 0.05, 0.93 * tall), (sw - 0.04, reach)]
    elif pose == "hands":  # both arms up, waving in time
        for s in (-1, 1):
            arms[s] = [
                (s * sw, shoulder),
                (s * (sw + 0.09), 0.92 * tall),
                (s * (sw + 0.03) + 0.07 * swing, reach + 0.04),
            ]
    elif pose == "fist":  # one fist pumping
        arms[-1] = [
            (-sw, shoulder),
            (-sw - 0.08, 0.9 * tall),
            (-sw - 0.02, reach - 0.06 + 0.1 * abs(swing)),
        ]
    elif pose == "clap":  # hands meeting overhead on the beat
        gap = 0.03 + 0.13 * (1 - abs(swing))
        for s in (-1, 1):
            arms[s] = [
                (s * sw, shoulder),
                (s * (sw + 0.1), 0.95 * tall),
                (s * gap, reach + 0.08),
            ]
    raised = {s for s in arms if arms[s][-1][1] > shoulder}
    for s, arm in arms.items():
        if s not in raised:
            limb(arm, 0.085, dark)
            if fine:
                oval(arm[-1][0], arm[-1][1] - 0.03, 0.04, 0.045, who["skin"])
    torso = [
        (-sw, shoulder),
        (-sw * 0.8, 0.825 * tall),
        (-0.06, 0.84 * tall),
        (0.06, 0.84 * tall),
        (sw * 0.8, 0.825 * tall),
        (sw, shoulder),
        (sw * 0.88, 0.47 * tall),
        (-sw * 0.88, 0.47 * tall),
    ]
    draw.polygon([at_(a, up) for a, up in torso], fill=ink(kit))
    if fine:
        for s in (-1, 1):  # the sides fall into shadow, and a hem closes the jacket
            draw.polygon(
                [
                    at_(s * sw, shoulder),
                    at_(s * sw * 0.72, 0.78 * tall),
                    at_(s * sw * 0.66, 0.48 * tall),
                    at_(s * sw * 0.88, 0.47 * tall),
                ],
                fill=ink(dark),
            )
        box(-sw * 0.88, 0.47 * tall, sw * 1.76, 0.495 * tall, dark, 0.01)
        if front:  # an open collar and a zip
            draw.polygon(
                [at_(-0.06, 0.84 * tall), at_(0.06, 0.84 * tall), at_(0, 0.74 * tall)],
                fill=ink(who["skin"]),
            )
            draw.line(
                [at_(0, 0.74 * tall), at_(0, 0.48 * tall)],
                fill=ink(dark),
                width=max(1, round(0.012 * px)),
            )
        elif not sideways:
            if who["hood"]:
                oval(0, 0.8 * tall, 0.11, 0.04, shade(kit, 0.84))
            draw.line(
                [at_(0, 0.77 * tall), at_(0, 0.5 * tall)],
                fill=ink(dark),
                width=max(1, round(0.01 * px)),
            )
    if wash is not None and not front:  # the stage rims shoulders in coloured light
        rim = tone(kit, depth, glow=0.12, wash=[w * 3 for w in wash])
        draw.line(
            [at_(a, up) for a, up in torso[:6]],
            fill=rim,
            width=max(1, round(0.012 * px)),
        )
    box(-0.045, 0.815 * tall, 0.09, 0.875 * tall, who["skin"])
    for s in raised:
        limb(arms[s], 0.08, dark)
        hx, hy = arms[s][-1]
        if fine or pose == "phone":
            oval(hx, hy + 0.03, 0.04, 0.05, who["skin"])
    if pose == "phone":  # the lit screen faces whoever stands behind
        hx, hy = arms[1][-1]
        (x0, y1), (x1, y0) = at_(hx - 0.04, hy + 0.04), at_(hx + 0.04, hy + 0.2)
        draw.rounded_rectangle(
            (x0, y0, x1, y1), 0.008 * px, fill=tone("#101014", depth)
        )
        if not front and x1 - x0 > 2:
            inset = max(1, (x1 - x0) * 0.1)
            draw.rectangle(
                (x0 + inset, y0 + inset, x1 - inset, y1 - inset),
                fill=tone("#dfeaff", depth, 0.4),
            )
            if fine:  # a tiny stage on the screen
                mid = (y0 + y1) / 2
                draw.rectangle(
                    (
                        x0 + inset,
                        mid - (y1 - y0) * 0.12,
                        x1 - inset,
                        mid + (y1 - y0) * 0.12,
                    ),
                    fill=tone("#d646c8", depth, 0.2),
                )
    crown, hat = tall, who["hat"]
    style = who["style"] if hat == "none" else "short"
    nose = toward * 0.035 if sideways else 0.0
    if style == "long" and not front:
        box(-0.105, 0.74 * tall, 0.21, crown - 0.1, who["hair"], 0.05)
    cx, cy = at_(0, crown - 0.115)
    rx, ry = 0.09 * (0.9 + 0.1 * turn) * px, 0.115 * px
    head = (cx - rx, cy - ry, cx + rx, cy + ry)
    if wash is not None and not front and fine:
        draw.ellipse(
            (head[0] - 0.008 * px, head[1] - 0.012 * px, head[2] + 0.008 * px, head[3]),
            fill=tone(who["hair"], depth, glow=0.15, wash=[w * 3 for w in wash]),
        )
    if fine and not sideways:
        for s in (-1, 1):
            oval(s * 0.088, crown - 0.125, 0.014, 0.028, who["skin"])
    bald = style == "bald"
    draw.ellipse(head, fill=ink(who["skin"]))
    if sideways:  # hair covers the back of the head, the face looks at the stage
        draw.ellipse(head, fill=ink(who["skin"] if bald else who["hair"]))
        face = (
            head[0] + nose * 1.4 * px,
            head[1] + 0.035 * px,
            head[2] + nose * 1.4 * px,
            head[3],
        )
        draw.ellipse(face, fill=ink(who["skin"]))
        if not bald:
            draw.chord(head, 180, 360, fill=ink(who["hair"]))
        if fine:
            ex = cx + toward * 0.07 * turn * px
            draw.ellipse(
                (ex - 0.011 * px, cy - 0.02 * px, ex + 0.011 * px, cy + 0.004 * px),
                fill="#17120f",
            )
    elif front:
        if not bald:
            draw.chord(head, 195, 345, fill=ink(who["hair"]))
        if fine:
            for s in (-0.035, 0.035):
                ex = cx + s * px
                draw.ellipse(
                    (
                        ex - 0.012 * px,
                        cy - 0.012 * px,
                        ex + 0.012 * px,
                        cy + 0.012 * px,
                    ),
                    fill="#17120f",
                )
            draw.line(
                [
                    (cx - 0.025 * px, cy + 0.055 * px),
                    (cx + 0.025 * px, cy + 0.055 * px),
                ],
                fill=ink(shade(who["skin"], 0.6)),
                width=max(1, round(0.01 * px)),
            )
    elif not bald:  # from behind: hair down to the nape
        draw.ellipse(head, fill=ink(who["hair"]))
        if fine and hat == "none" and style in ("short", "bun"):
            draw.chord(head, 58, 122, fill=ink(who["skin"]))
    if style == "bun":
        oval(0, crown + 0.02, 0.045, 0.045, who["hair"])
    elif style == "tail" and not front:
        box(-0.03, 0.77 * tall, 0.06, crown - 0.1, who["hair"], 0.03)
    if hat == "beanie":
        draw.pieslice(
            (head[0] - 0.012 * px, head[1] - 0.02 * px, head[2] + 0.012 * px, head[3]),
            180,
            360,
            fill=ink(who["hat_color"]),
        )
        box(-0.105, crown - 0.125, 0.21, crown - 0.085, who["hat_color"], 0.015)
        if fine:
            band = shade(who["hat_color"], 0.8)
            for a in (-0.06, -0.02, 0.02, 0.06):  # the knit of the turned-up brim
                draw.line(
                    [at_(a, crown - 0.122), at_(a, crown - 0.088)],
                    fill=ink(band),
                    width=max(1, round(0.006 * px)),
                )
    elif hat == "cap":
        draw.pieslice(head, 190, 350, fill=ink(who["hat_color"]))
        if front:
            box(-0.1, crown - 0.1, 0.2, crown - 0.075, who["hat_color"])
        elif sideways:
            box(
                toward * 0.05 - 0.05,
                crown - 0.1,
                0.13 if toward > 0 else 0.1,
                crown - 0.075,
                who["hat_color"],
            )
        elif fine:
            box(-0.03, crown - 0.13, 0.06, crown - 0.105, shade(who["hat_color"], 0.7))


def band(pen, cam, size, clock):
    """Four players on the stage, lit from above and moving with the song."""
    deep = size[1]
    mid = size[0] / 2 - 12
    beat = sin(clock * BEAT * pi)
    for i, (x, top, pose) in enumerate(
        (
            (8, "#b23a48", "fist"),
            (11, "#e8e2d0", "phone"),
            (13.5, "#3d6fb0", "none"),
            (16, "#7a4fa8", "none"),
        )
    ):
        roam = 0.5 * sin(clock * 0.4 + i * 1.7) if i != 2 else 0
        who = {
            "height": 1.8,
            "build": 0.24,
            "legs": "#15151c",
            "shoes": "#0c0c10",
            "top": top,
            "skin": "#d9a882",
            "hair": "#1d1a18",
            "hat": "none",
            "hat_color": top,
            "style": ("long", "short", "short", "tail")[i],
            "hood": False,
            "pose": pose,
            "swing": beat,
            "bob": 0.03 * abs(beat),
            "lean": 0.05 * sin(clock * 1.1 + i),
            "wash": (0.9, 0.8, 1.0),
        }
        back = 0.8 if i != 2 else 0.35
        spot = (mid + x + roam, deep - back)
        person(pen, cam, spot, who, base=RISE + (0.35 if i == 2 else 0), facing=-1.0)
        if i in (0, 3):  # a guitar slung across the body
            neck = [
                (spot[0] - 0.12, spot[1] - 0.1, RISE + 0.95),
                (spot[0] + 0.55, spot[1] - 0.1, RISE + 1.3),
            ]
            seen = cam.view(neck)
            if (seen[:, 2] > NEAR).all():
                width = max(1, round(0.05 * FOCAL / seen[:, 2].mean()))
                pen.line([screen(*p) for p in seen], fill="#d8b45a", width=width)
            cam.dot(
                pen,
                (spot[0] - 0.1, spot[1] - 0.1, RISE + 0.95),
                0.17,
                ("#f0c060", "#e8e2d0")[i == 3],
            )
        if i == 1:  # the singer's microphone stand
            cam.wall(
                pen,
                (spot[0] - 0.32, spot[1] - 0.15),
                (spot[0] - 0.29, spot[1] - 0.15),
                RISE,
                RISE + 1.5,
                "#8a8894",
            )


def draw(state):
    from worlds import walkthrough

    if walkthrough.enabled:
        from . import walk

        return timer(walk.draw(state), state)
    return original_draw(state)


def original_draw(state):
    """The picture from where you stand."""
    from . import COLORS, HAIR, HATS, SKIN
    from . import HALL as SMALL

    HALL = state.get("hall", SMALL)
    clock = float(state.get("clock", 0.0))
    image = Image.new("RGBA", (WIDTH * SS, HEIGHT * SS))
    pen = ImageDraw.Draw(image)
    cam = Camera(state["spot"], state["heading"])
    hall(pen, cam, HALL, clock)
    band(pen, cam, HALL, clock)
    beams(image, cam, HALL, clock)
    pen = ImageDraw.Draw(image)
    people, colors = state["people"], list(COLORS.values())
    spots, seed = people["spot"], people["sway"]
    # Coloured light falls on whoever stands near where a beam lands.
    wash = np.zeros((len(spots), 3))
    for _, fall, color in lamps(clock, HALL):
        near = np.exp(-(((spots - fall) ** 2).sum(1)) / (2 * 2.4**2))
        wash += near[:, None] * np.array(color) / 255
    wash *= 0.75 + 0.25 * pulse(clock)
    # Everything personal comes from the one number each person was dealt.
    dealt = [(seed * k) % 1 for k in (1.0, 7.31, 13.7, 29.3, 53.9, 97.1, 151.3)]
    near_stage = spots[:, 1] > HALL[1] - 8
    depth = (spots - cam.spot) @ cam.ahead
    for i in np.argsort(-depth):
        if depth[i] < 0.3:
            continue
        a, b, c, d, e, f, g = (float(v[i]) for v in dealt)
        hat = HATS[people["hat"][i]]
        phase = clock * BEAT + 0.12 * b
        keen = 0.1 if (near_stage[i] and c < 0.18) else 0.015 + 0.03 * c
        if people["phone"][i]:
            pose, keen = "phone", min(keen, 0.03)
        else:
            pose = (
                "hands"
                if d < 0.09
                else "fist"
                if d < 0.16
                else "clap"
                if d < 0.2
                else "none"
            )
        long = a % 0.1 < 0.035
        style = (
            "long"
            if long
            else "bun"
            if e < 0.1
            else "tail"
            if e < 0.22
            else "bald"
            if e < 0.27
            else "short"
        )
        who = {
            "height": people["height"][i],
            "build": 0.215 + 0.05 * f,
            "legs": LEGS[int(a * 3)] if g < 0.6 else LEGS[3 + int(g * 10) % 2],
            "shoes": SHOES[int(b * len(SHOES))],
            "top": colors[people["top"][i]],
            "skin": SKIN[people["skin"][i]],
            "hair": HAIR[people["hair"][i]],
            "hat": hat,
            "hat_color": colors[people["hat_color"][i]],
            "style": style,
            "hood": g > 0.72,
            "pose": pose,
            "swing": sin(2 * pi * (phase / 2 if pose == "hands" else phase)),
            "bob": keen * (0.5 - 0.5 * cos(2 * pi * phase)),
            "lean": 0.035 * sin(2 * pi * ((0.3 + 0.25 * e) * clock + a)),
            "wash": tuple(wash[i]),
        }
        person(pen, cam, spots[i], who)
    image = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return timer(image, state)


def timer(image, state):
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
