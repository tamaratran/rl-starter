"""Draw the labyrinth as a wooden board seen from the player's seat, tilted as it is held."""

import math

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 960, 640
COLS, ROWS = 8, 6
BALL, HOLE, TALL = 0.2, 0.3, 0.28
LEAN = 0.16
RISE = math.radians(57)
AWAY, ZOOM = 15.0, 1330.0


def shade(color, k):
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{max(0, min(255, round(c * k))):02x}" for c in (r, g, b))


def lens(tilt, size=(COLS, ROWS)):
    """A function from a point on the board (x, y, height) to the picture.

    A larger board is seen from further back, so it fills the same picture.
    """
    cols, rows = size
    small = min(COLS / cols, ROWS / rows)

    def see(x, y, z=0.0):
        px, py, z = (x - cols / 2) * small, (y - rows / 2) * small, z * small
        pz = z - LEAN * (px * tilt[0] + py * tilt[1])
        deep = AWAY - py * math.cos(RISE) - pz * math.sin(RISE)
        down = py * math.sin(RISE) - pz * math.cos(RISE)
        return (WIDTH / 2 + ZOOM * px / deep, 318 + ZOOM * down / deep)

    return see


def ring(see, x, y, r, z=0.0, n=28):
    turn = 2 * math.pi / n
    return [
        see(x + r * math.cos(k * turn), y + r * math.sin(k * turn), z) for k in range(n)
    ]


def block(d, see, box, color, cols=COLS):
    """A wall: the faces the player can see, far side first."""
    left, top, right, base = box
    if (left + right) / 2 < cols / 2:
        side = [
            see(right, top),
            see(right, base),
            see(right, base, TALL),
            see(right, top, TALL),
        ]
    else:
        side = [
            see(left, top),
            see(left, base),
            see(left, base, TALL),
            see(left, top, TALL),
        ]
    d.polygon(side, fill=shade(color, 0.72))
    front = [
        see(left, base),
        see(right, base),
        see(right, base, TALL),
        see(left, base, TALL),
    ]
    d.polygon(front, fill=shade(color, 0.58))
    lid = [
        see(left, top, TALL),
        see(right, top, TALL),
        see(right, base, TALL),
        see(left, base, TALL),
    ]
    d.polygon(lid, fill=color, outline=shade(color, 0.8))


def marble(image, see, ball, sunk):
    d = ImageDraw.Draw(image)
    z = -0.12 if sunk else BALL
    x, y = see(ball[0], ball[1], z)
    edge = see(ball[0] + BALL, ball[1], z)
    r = (edge[0] - x) * (0.8 if sunk else 1)
    if not sunk:
        d.polygon(
            ring(see, ball[0] + 0.05, ball[1] + 0.07, BALL * 1.05), fill="#7d5a36"
        )
    for k in range(10, 0, -1):
        part = k / 10
        tone = shade("#dfe4ea", (0.45 if sunk else 0.62) + 0.4 * (1 - part))
        ox, oy = -r * 0.3 * (1 - part), -r * 0.35 * (1 - part)
        d.ellipse(
            (
                x + ox - r * part,
                y + oy - r * part,
                x + ox + r * part,
                y + oy + r * part,
            ),
            fill=tone,
        )
    if not sunk:
        d.ellipse(
            (x - r * 0.5, y - r * 0.55, x - r * 0.2, y - r * 0.25), fill="#ffffff"
        )


def draw(state):
    from worlds import walkthrough

    if walkthrough.enabled:
        from . import walk

        return walk.draw(state)
    image = Image.new("RGB", (WIDTH, HEIGHT), "#2f3a40")
    d = ImageDraw.Draw(image)
    for y in range(0, HEIGHT, 4):
        d.rectangle(
            (0, y, WIDTH, y + 4), fill=shade("#3c4a52", 0.75 + 0.35 * y / HEIGHT)
        )
    cols, rows = size = state.get("size", (COLS, ROWS))
    see = lens(state["tilt"], size)
    wood, rim = "#d9b27c", "#8a5a33"
    m = 0.32
    under = [see(-m, rows + m, -0.5), see(cols + m, rows + m, -0.5)]
    d.polygon(
        [see(-m, rows + m), see(cols + m, rows + m), under[1], under[0]],
        fill=shade(rim, 0.6),
    )
    d.polygon(
        [see(-m, -m), see(cols + m, -m), see(cols + m, rows + m), see(-m, rows + m)],
        fill=rim,
    )
    d.polygon([see(0, 0), see(cols, 0), see(cols, rows), see(0, rows)], fill=wood)
    for k in range(1, 24):
        y = rows * k / 24
        d.line(
            [see(0, y), see(cols, y)], fill=shade(wood, 0.96 if k % 3 else 0.9), width=1
        )
    sx, sy = state["start"]
    d.polygon(ring(see, sx + 0.5, sy + 0.5, 0.36), outline="#3f6fb5", width=3)
    for cx, cy in state["holes"]:
        d.polygon(ring(see, cx + 0.5, cy + 0.5, HOLE), fill="#1c1410")
        d.polygon(ring(see, cx + 0.5, cy + 0.56, HOLE * 0.8), fill="#0a0706")
    gx, gy = state["goal"]
    d.polygon(ring(see, gx + 0.5, gy + 0.5, HOLE + 0.1), fill="#2fa84f")
    d.polygon(ring(see, gx + 0.5, gy + 0.5, HOLE), fill="#0e2a16")
    sunk = state["sunk"]
    if sunk:
        marble(image, see, state["ball"], True)
    bars = sorted(state["bars"], key=lambda b: (b[3], b[1]))
    placed = sunk
    row = math.floor(state["ball"][1]) + 1
    for box in bars:
        if not placed and box[3] > row + 0.2:
            marble(image, see, state["ball"], False)
            placed = True
        block(d, see, box, "#a8743f", cols)
    if not placed:
        marble(image, see, state["ball"], False)
    return image
