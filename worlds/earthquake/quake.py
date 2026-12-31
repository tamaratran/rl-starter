"""How every loose thing in the office moves once the floor starts to shake.

Each prop follows one seeded path, so a seed always shakes the same way: chairs roll, drawers
slide open, tall things topple, and things on shelves slide off and drop to whatever is below.
`track` gives a prop's place `t` seconds into the shaking, measured against its own wall
(x right, y down, z towards the wall): how far it has moved, how far it has turned about its
axis through its pivot, and how far it has spun about the upright.
"""

import math
import zlib

import numpy as np

from worlds.hotelroom.scene import FLOOR

from . import office

STEP, SPAN = (
    0.1,
    5.0,
)  # seconds between the places handed to the walk-through, and how long
GRAVITY = 1166.0  # units a second squared: 119 units are one metre


def smooth(v):
    v = min(max(v, 0.0), 1.0)
    return v * v * (3 - 2 * v)


def landing(view, x, y, d, half, clear=None):
    """How far a thing must slide to leave what it stands on, and how far it then drops."""
    tops = office.SUPPORT.get(view, [])
    edge = clear
    if edge is None:
        under = [
            s for s in tops if abs(s[0] - y) < 3 and s[2] <= x <= s[3] and d <= s[1]
        ]
        edge = under[0][1] if under else d - half
    out = max(edge - d, 0) + half + 6
    below = [
        s[0]
        for s in tops
        if s[0] > y + 3 and s[2] <= x <= s[3] and s[1] >= d + out + half
    ]
    return out, min(below, default=FLOOR) - y


def axis(spec):
    kind = spec["kind"]
    if kind == "door":
        return (0.0, 1.0, 0.0)
    if kind in ("swing", "hung") or (kind == "topple" and spec.get("side")):
        return (0.0, 0.0, 1.0)
    return (1.0, 0.0, 0.0)


def pivot(spec):
    """The point a prop turns about, as (x, y, distance from the wall)."""
    x, y, d = spec["pivot"]
    side = spec.get("side", 0) if spec["kind"] == "topple" else 0
    if side:
        return (x + side * spec["half"], y, d - spec["half"])
    return (x, y, d)


def track(seed, name, spec, t):
    """(moved x, y, z), turn about the axis and spin about the upright, at `t` seconds."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    kind = spec["kind"]
    if t <= 0:
        return (0.0, 0.0, 0.0), 0.0, 0.0
    grow = min(1.0, t / 1.2)
    phase, beat = rng.uniform(0, 2 * math.pi), rng.uniform(0.9, 1.5)
    wave = math.sin(2 * math.pi * beat * t + phase)
    if kind in ("roll", "shift", "slide"):
        way = rng.uniform(0, math.pi)
        far = spec["reach"] * rng.uniform(0.55, 1.0) * smooth(t / 3.6)
        wobble = (10 if kind == "roll" else 3) * grow * wave
        spin = rng.uniform(-1, 1) * (
            1.5 if kind == "roll" else 0.35 if kind == "slide" else 0.07
        )
        return (
            (far * math.cos(way) + wobble, 0.0, -far * math.sin(way)),
            0.0,
            spin * smooth(t / 3.6),
        )
    if kind == "drawer":
        wide = rng.uniform(0.35, 1.0)
        return (
            (0.0, 0.0, -spec["out"] * wide * smooth(t / 2.2) * (0.7 + 0.3 * wave)),
            0.0,
            0.0,
        )
    if kind == "door":
        wide = rng.uniform(0.6, 1.7)
        return (
            (0.0, 0.0, 0.0),
            -spec["turn"] * wide * smooth(t / 1.6) * (0.7 + 0.3 * wave),
            0.0,
        )
    if kind == "swing":
        return (0.0, 0.0, 0.0), math.radians(spec["amp"]) * grow * wave, 0.0
    if kind == "topple":
        start = spec.get("after", rng.uniform(0.3, 2.4))
        rock = math.radians(2.5) * grow * wave
        if t < start:
            return (0.0, 0.0, 0.0), rock * (1 if spec.get("side", 0) >= 0 else -1), 0.0
        turn = min(math.pi / 2, 0.5 * 7.0 * (t - start) ** 2)
        return (0.0, 0.0, 0.0), turn * (spec.get("side", 0) or 1), 0.0
    x, y, d = spec["pivot"]
    half = spec["half"]
    if kind == "hung":
        tilt = math.radians(rng.uniform(4, 11)) * grow * wave
        start, falls = rng.uniform(1.0, 3.4), rng.random() < 0.65
        if not falls or t < start:
            return (0.0, 0.0, 0.0), tilt, 0.0
        _, drop = landing(spec["view"], x, y + spec["reach"], d, half, clear=d)
        rest = math.radians(rng.uniform(-14, 14))
        air = math.sqrt(2 * max(drop, 1.0) / GRAVITY)
        after = t - start
        fell = min(drop, 0.5 * GRAVITY * after**2)
        return (
            (0.0, fell, -14.0 * min(1.0, after / air)),
            rest * min(1.0, after / air),
            0.0,
        )
    # everything else slides off what it stands on and drops
    start = spec.get(
        "after", rng.uniform(0.2, 2.8) + (1.0 if spec.get("lazy") else 0.0)
    )
    side, spin = rng.uniform(-40, 40), rng.uniform(-0.9, 0.9)
    if spec.get("loose"):  # a ceiling tile has nothing to slide off
        out, drop = 0.0, FLOOR - y
        rest = 0.0
        turns = rng.choice([-1, 1]) * math.pi
    else:
        out, drop = landing(spec["view"], x, y, d, half, spec.get("clear"))
        out += rng.uniform(0, 30)
        drop -= half
        rest = turns = math.pi / 2
    drop = max(drop, 1.0)
    if t < start:
        return (2.0 * grow * wave, 0.0, 0.0), 0.0, 0.0
    after, slip = t - start, 0.45 if out else 0.0
    if after < slip:
        return (0.0, 0.0, -out * (after / slip) ** 2), 0.0, 0.0
    air = math.sqrt(2 * drop / GRAVITY)
    after -= slip
    share = min(1.0, after / air)
    speed = 2 * out / slip * 0.35 if slip else 0.0
    fell = min(drop, 0.5 * GRAVITY * after**2)
    skid = 18 * (1 - math.exp(-4 * max(0.0, after - air)))
    turn = turns * share if share < 1 else rest
    return (side * share, fell, -(out + speed * air * share + skid)), turn, spin * share


def poses(seed, props, world):
    """Every prop's path for the walk-through. `world(name, point, vector)` turns a point
    or direction measured against the prop's wall into the walk-through's own axes."""
    told = {}
    for name, spec in props.items():
        x, y, d = pivot(spec)
        samples = []
        for step in range(round(SPAN / STEP) + 1):
            moved, turn, spin = track(seed, name, spec, step * STEP)
            samples.append(
                [
                    *(round(v, 1) for v in world(name, moved, True)),
                    round(turn, 3),
                    round(-spin, 3),
                ]
            )
        told[name] = {
            "pivot": world(name, (x, y, office.WALL - d), False),
            "axis": world(name, axis(spec), True),
            "samples": samples,
        }
    return told
