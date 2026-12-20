"""Follow the ball while two hands slide cups around a table."""

import json
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from .scene import BALL as BALL
from .scene import HEIGHT, LIFT, SPACING, WIDTH, render

MOST = 7  # cups that fit on the table
GAP = 72  # between the centres of neighbouring places, in schedule units
REACH = 42  # how far a sliding cup comes toward you or goes away
SHOWN = 3  # opening frames with the cup lifted off the ball
FEINTS = 4  # one feint/fake-out for every this many swaps
SWING = 6.4  # the same reach on the table, in centimetres
RULES = (
    "The video shows identical cups upside down on a table. One cup is lifted at the start "
    "to show a yellow ball under it, then set down, and hands rapidly slide the cups around. "
    "Moves include standard two-cup swaps, simultaneous double swaps (two pairs swapping at "
    "the same time), three-cup rotations, and fake-outs where cups lunge toward each other "
    "and pull back to their original places without swapping. Places are numbered from 0 at "
    "the left. Submit the number of the place where the cup with the ball ends up."
)


REAL_CLIPS = ("cat-r1", "cat-r2", "cat-r3")
REAL_RULES = (
    "The video shows identical metal cups upside down on a floor while a cat watches. "
    "At the start, a cup is lifted to show a small ball underneath, then set down, and "
    "two hands rapidly slide the cups around. Places are numbered from 0 at the left. "
    "Submit the number of the place where the cup with the ball ends up."
)


@lru_cache
def load_real(name):
    """Load a real tabletop shell-game filmstrip, its reveal frame, and metadata."""
    folder = Path(__file__).with_name("real")
    catalog = json.loads((folder / "cat_clips.json").read_text(encoding="utf-8"))
    info = catalog["clips"][name]
    strip = Image.open(folder / f"{name}.jpg").convert("RGB")
    cols, count = info["cols"], info["frames"]

    def tile(idx):
        return np.asarray(
            strip.crop(
                (
                    (idx % cols) * WIDTH,
                    (idx // cols) * HEIGHT,
                    (idx % cols + 1) * WIDTH,
                    (idx // cols + 1) * HEIGHT,
                )
            )
        )

    frames = np.stack([tile(i) for i in range(count)])
    reveal = tile(info["reveal_index"])
    return frames, reveal, info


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
                c, d = sorted(
                    int(v) for v in rng.choice(range(cut, cups), 2, replace=False)
                )
            else:
                picked = [int(v) for v in rng.choice(cups, 4, replace=False)]
                a, b = sorted(picked[:2])
                c, d = sorted(picked[2:])
            beats.append(("double", a, b, c, d, int(rng.integers(2))))
        elif cups >= 3 and pace >= 2 and roll < 0.48:
            triple = [int(v) for v in rng.choice(cups, 3, replace=False)]
            beats.append(
                ("cycle", triple[0], triple[1], triple[2], int(rng.integers(2)))
            )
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


def table(spots, held=(), ball=None, lifted=()):
    """One frame. `spots` are (x, depth) per cup, `held` maps a cup to the side of its hand."""
    cups = [
        (
            (x - WIDTH / 2) / GAP * SPACING,
            -depth / REACH * SWING,
            LIFT if c in lifted else 0.0,
        )
        for c, (x, depth) in enumerate(spots)
    ]
    under = None if ball is None else ((ball - WIDTH / 2) / GAP * SPACING, 0.0)
    return render(cups, list(dict(held).items()), under)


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

    def __init__(self, render_mode=None, cups=MOST, swaps=24, pace=2, clip=None):
        self.render_mode = render_mode
        self.clip = clip
        if clip is not None:
            if clip not in REAL_CLIPS:
                raise ValueError(f"Unknown real clip {clip!r}")
            frames, _, meta = load_real(clip)
            self.cups, self.swaps, self.pace = int(meta["cups"]), 0, 1
            length = len(frames)
        else:
            if not 2 <= cups <= MOST:
                raise ValueError(f"The table holds 2 to {MOST} cups")
            if swaps < 1 or not 1 <= pace <= 6:
                raise ValueError("Use at least one swap and 1 to 6 frames per slide")
            self.cups, self.swaps, self.pace = cups, swaps, pace
            length = SHOWN + 3 + (swaps + swaps // FEINTS) * pace
        self.observation_space = spaces.Box(
            0, 255, (length, HEIGHT, WIDTH, 3), np.uint8
        )
        self.action_space = spaces.Discrete(self.cups)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.clip is not None:
            frames, reveal, meta = load_real(self.clip)
            self.video = frames.copy()
            self._reveal = reveal.copy()
            self.place = int(meta["place"])
            self.verdict = None
            info = {
                "statement": REAL_RULES,
                "cups": self.cups,
                "frames": len(self.video),
                "fps": int(meta["fps"]),
            }
            return self.video, info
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
        if self.clip is not None:
            return self._reveal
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
