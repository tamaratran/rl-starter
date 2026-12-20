"""Follow the ball while two hands slide cups around a table."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 560, 300
FINE = 2  # drawn this many times larger, then shrunk, for smooth edges
MOST = 7  # cups that fit on the table
GAP = 72  # between the centres of neighbouring places
ROW = 190  # where a resting cup's base sits
REACH = 42  # how far a sliding cup comes toward you or goes away
SHOWN = 3  # opening frames with the cup lifted off the ball
FEINTS = 4  # one feint/fake-out for every this many swaps
WALL, CUP, SHADE, RIM, BALL, SKIN, CUFF = (
    (38, 34, 44),
    (196, 44, 48),
    (150, 28, 34),
    (226, 92, 92),
    (246, 214, 60),
    (224, 172, 138),
    (52, 60, 84),
)
RULES = (
    "The video shows identical cups upside down on a table. One cup is lifted at the start "
    "to show a yellow ball under it, then set down, and hands rapidly slide the cups around. "
    "Moves include standard two-cup swaps, simultaneous double swaps (two pairs swapping at "
    "the same time), three-cup rotations, and fake-outs where cups lunge toward each other "
    "and pull back to their original places without swapping. Places are numbered from 0 at "
    "the left. Submit the number of the place where the cup with the ball ends up."
)


def places(cups):
    return [WIDTH // 2 + round((i - (cups - 1) / 2) * GAP) for i in range(cups)]


def _normalize_beat(beat):
    """Support both legacy 3-tuples (a, b, front) and tagged beat tuples."""
    if isinstance(beat[0], str):
        return beat
    a, b, front = beat
    if a == b:
        return ("feint", a, front)
    return ("swap", a, b, front)


def schedule(rng, cups, swaps, pace=2):
    """Generate a sequence of swaps, double swaps, 3-cup cycles, and fake-outs."""
    beats = []
    for _ in range(swaps):
        roll = float(rng.random())
        if cups >= 4 and roll < 0.28:
            if pace == 1:
                # Non-overlapping pairs so single-frame swaps remain visually unambiguous.
                cut = int(rng.integers(2, cups - 1))
                a, b = sorted(int(v) for v in rng.choice(range(cut), 2, replace=False))
                c, d = sorted(int(v) for v in rng.choice(range(cut, cups), 2, replace=False))
            else:
                picked = [int(v) for v in rng.choice(cups, 4, replace=False)]
                a, b = sorted(picked[:2])
                c, d = sorted(picked[2:])
            beats.append(("double", a, b, c, d, int(rng.integers(2))))
        elif cups >= 3 and pace >= 2 and roll < 0.48:
            triple = [int(v) for v in rng.choice(cups, 3, replace=False)]
            beats.append(("cycle", triple[0], triple[1], triple[2], int(rng.integers(2))))
        else:
            a, b = sorted(int(v) for v in rng.choice(cups, 2, replace=False))
            beats.append(("swap", a, b, int(rng.integers(2))))

    for _ in range(swaps // FEINTS):
        if pace >= 2 and rng.random() < 0.75:
            a, b = sorted(int(v) for v in rng.choice(cups, 2, replace=False))
            beat = ("fakeout", a, b, int(rng.integers(2)))
        else:
            a = int(rng.integers(cups))
            beat = ("feint", a, int(rng.integers(2)))
        beats.insert(int(rng.integers(len(beats) + 1)), beat)
    return beats


def size(depth):
    """How large a cup looks when it is `depth` pixels nearer than the row."""
    return 1 + depth / 150


def cup(draw, x, y, scale):
    wide, narrow, tall = 28 * scale, 19 * scale, 66 * scale
    draw.ellipse(
        (x - wide - 4, y - 7 * scale, x + wide + 8, y + 9 * scale), (86, 56, 34)
    )
    draw.ellipse((x - wide, y - 8 * scale, x + wide, y + 8 * scale), CUP)
    draw.polygon(
        [(x - wide, y), (x - narrow, y - tall), (x + narrow, y - tall), (x + wide, y)],
        CUP,
    )
    draw.polygon(
        [
            (x + wide * 0.35, y + 6 * scale),
            (x + narrow * 0.35, y - tall),
            (x + narrow, y - tall),
            (x + wide, y),
        ],
        SHADE,
    )
    draw.ellipse(
        (x - narrow, y - tall - 5 * scale, x + narrow, y - tall + 5 * scale), RIM
    )


def hand(draw, x, y, scale, side):
    """A hand gripping the top of the cup at (x, y), on an arm from the near edge."""
    top = y - 66 * scale
    middle = WIDTH * FINE / 2
    elbow = (middle + side * 150 * FINE + (x - middle) * 0.5, (HEIGHT + 40) * FINE)
    wrist = (x + side * 14 * scale, top + 6 * scale)
    reach = np.array(wrist) - elbow
    cuff = tuple(elbow + reach * 0.55)
    draw.line([elbow, cuff], CUFF, round(44 * scale))
    draw.line([cuff, wrist], SKIN, round(32 * scale))
    draw.ellipse(
        (x - 28 * scale, top - 15 * scale, x + 28 * scale, top + 24 * scale), SKIN
    )
    for finger in (-17, -6, 6, 17):
        at = x + finger * scale
        draw.rounded_rectangle(
            (at - 4.5 * scale, top + 8 * scale, at + 4.5 * scale, top + 38 * scale),
            4.5 * scale,
            SKIN,
            (186, 136, 106),
        )


def table(spots, held=(), ball=None, lifted=()):
    """One frame. `spots` are (x, depth) per cup, `held` maps a cup to the side of its hand."""
    image = Image.new("RGB", (WIDTH * FINE, HEIGHT * FINE), WALL)
    draw = ImageDraw.Draw(image)
    edge = 96 * FINE
    for y in range(edge, HEIGHT * FINE, FINE):
        tone = (y - edge) / (HEIGHT * FINE - edge)
        colour = tuple(round(c * (0.72 + 0.28 * tone)) for c in (168, 118, 72))
        draw.rectangle((0, y, WIDTH * FINE, y + FINE), colour)
    if ball is not None:
        x, y = ball * FINE, ROW * FINE
        draw.ellipse((x - 22, y - 30, x + 22, y + 14), BALL, (176, 140, 20), 2)
    order = sorted(range(len(spots)), key=lambda c: spots[c][1])
    for c in order:
        x, depth = spots[c]
        rise = 78 if c in lifted else 0
        cup(draw, x * FINE, (ROW + depth - rise) * FINE, size(depth) * FINE)
    for c in order:
        if c in held:
            x, depth = spots[c]
            rise = 78 if c in lifted else 0
            hand(
                draw, x * FINE, (ROW + depth - rise) * FINE, size(depth) * FINE, held[c]
            )
    small = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return np.asarray(small)


def shoot(order, beats, pace, target):
    """Every frame of the trick, and the cup standing at each place when it ends."""
    xs = places(len(order))
    order = list(order)
    still = [(xs[order.index(c)], 0) for c in range(len(order))]
    shown = table(still, {target: 1}, xs[order.index(target)], {target})
    frames = [shown] * SHOWN + [table(still, {target: 1}), table(still)]
    for raw_beat in beats:
        beat = _normalize_beat(raw_beat)
        kind = beat[0]
        for tick in range(pace):
            part = (tick + 0.5) / pace  # a slide is never caught at rest
            swing = REACH * np.sin(np.pi * part)
            spots = {c: (xs[p], 0) for p, c in enumerate(order)}
            held = {}
            if kind == "feint":
                _, a, front = beat
                near = xs[a] + (GAP / 2) * np.sin(np.pi * part) * (1 if front else -1)
                near = min(max(near, xs[0] - GAP / 2), xs[-1] + GAP / 2)
                spots[order[a]] = (near, swing)
                held[order[a]] = 1 if front else -1
            elif kind == "fakeout":
                _, a, b, front = beat
                # Lunge toward the midpoint early, then visibly recoil back home.
                recoil = 0.44 * np.sin(np.pi * (part**0.65)) * (1.0 - 0.55 * part)
                sign = 1 if front else -1
                for start, end, way in ((a, b, 1), (b, a, -1)):
                    x = xs[start] + (xs[end] - xs[start]) * recoil
                    spots[order[start]] = (x, way * sign * swing * 0.85)
                    held[order[start]] = -way
            elif kind == "swap":
                _, a, b, front = beat
                sign = 1 if front else -1
                for start, end, way in ((a, b, 1), (b, a, -1)):
                    x = xs[start] + (xs[end] - xs[start]) * part
                    spots[order[start]] = (x, way * sign * swing)
                    held[order[start]] = -way
            elif kind == "double":
                _, a, b, c, d, front = beat
                sign = 1 if front else -1
                for idx, (p1, p2) in enumerate(((a, b), (c, d))):
                    depth_scale = 1.0 if idx == 0 else 0.72
                    for start, end, way in ((p1, p2, 1), (p2, p1, -1)):
                        x = xs[start] + (xs[end] - xs[start]) * part
                        spots[order[start]] = (x, way * sign * swing * depth_scale)
                        held[order[start]] = -way
            elif kind == "cycle":
                _, a, b, c, front = beat
                sign = 1 if front else -1
                # a -> b, b -> c, c -> a simultaneously.
                legs = ((a, b, 1.0, -1), (b, c, -0.55, 1), (c, a, -1.0, 1))
                for start, end, depth_mul, side in legs:
                    x = xs[start] + (xs[end] - xs[start]) * part
                    spots[order[start]] = (x, depth_mul * sign * swing)
                    held[order[start]] = side
            frames.append(table([spots[c] for c in range(len(order))], held))

        if kind == "swap":
            _, a, b, _ = beat
            order[a], order[b] = order[b], order[a]
        elif kind == "double":
            _, a, b, c, d, _ = beat
            order[a], order[b] = order[b], order[a]
            order[c], order[d] = order[d], order[c]
        elif kind == "cycle":
            _, a, b, c, _ = beat
            order[a], order[b], order[c] = order[c], order[a], order[b]
    frames.append(table([(xs[order.index(c)], 0) for c in range(len(order))]))
    return np.stack(frames), order


class Cups(gym.Env):
    """Watch the whole trick, then name one place."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, cups=MOST, swaps=24, pace=2):
        if not 2 <= cups <= MOST:
            raise ValueError(f"The table holds 2 to {MOST} cups")
        if swaps < 1 or not 1 <= pace <= 6:
            raise ValueError("Use at least one swap and 1 to 6 frames per slide")
        self.render_mode = render_mode
        self.cups, self.swaps, self.pace = cups, swaps, pace
        length = SHOWN + 3 + (swaps + swaps // FEINTS) * pace
        self.observation_space = spaces.Box(
            0, 255, (length, HEIGHT, WIDTH, 3), np.uint8
        )
        self.action_space = spaces.Discrete(cups)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.target = int(self.np_random.integers(self.cups))
        self.beats = schedule(self.np_random, self.cups, self.swaps, self.pace)
        self.video, order = shoot(range(self.cups), self.beats, self.pace, self.target)
        self.place = order.index(self.target)
        self.verdict = None
        info = {
            "statement": RULES,
            "cups": self.cups,
            "frames": len(self.video),
            "fps": self.metadata["render_fps"],
        }
        return self.video, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The place has already been named")
        if isinstance(action, (bool, float)) or not self.action_space.contains(action):
            raise ValueError(f"Name a place from 0 to {self.cups - 1}")
        success = int(action) == self.place
        self.verdict = {
            "success": success,
            "reason": "found the ball" if success else "lifted an empty cup",
            "picked": int(action),
            "place": self.place,
        }
        return self.video, float(success), True, False, dict(self.verdict)

    def render(self):
        """The last frame; once a place is named, that cup and the ball's cup are lifted."""
        if not self.verdict:
            return self.video[-1]
        xs = places(self.cups)
        picked, right = self.verdict["picked"], self.place
        away = -1 if picked < right else 1  # the arms reach in clear of the ball
        held = {right: -away, picked: away}
        return table([(x, 0) for x in xs], held, xs[right], set(held))


def replay(seed, place, **table):
    """Grade a saved answer on a fresh table."""
    env = Cups(**table)
    env.reset(seed=seed)
    return env.step(place)[-1]
