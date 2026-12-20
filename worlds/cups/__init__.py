"""Follow the ball while two hands slide cups around a table."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import HEIGHT, LIFT, SPACING, WIDTH, render

MOST = 5  # cups that fit on the table
GAP = 84  # between the centres of neighbouring places, in schedule units
REACH = 34  # how far a sliding cup comes toward you or goes away
SHOWN = 3  # opening frames with the cup lifted off the ball
FEINTS = 4  # one slide that goes nowhere for every this many swaps
SWING = 5.2  # the same reach on the table, in centimetres
RULES = (
    "The video shows cups upside down on a table. One cup is lifted at the start to show a "
    "ball under it, then put back, and two hands slide the cups around. Some slides swap two "
    "cups; some bring a cup back to where it was. Places are numbered from 0 at the left. "
    "Submit the number of the place where the cup with the ball ends up."
)


def places(cups):
    return [WIDTH // 2 + round((i - (cups - 1) / 2) * GAP) for i in range(cups)]


def schedule(rng, cups, swaps):
    """The beats in order: (a, b, front) swaps places a and b; (a, a, front) is a feint."""
    beats = []
    for _ in range(swaps):
        a, b = sorted(int(v) for v in rng.choice(cups, 2, replace=False))
        beats.append((a, b, int(rng.integers(2))))
    for _ in range(swaps // FEINTS):
        a = int(rng.integers(cups))
        beats.insert(int(rng.integers(len(beats) + 1)), (a, a, int(rng.integers(2))))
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
    for a, b, front in beats:
        for tick in range(pace):
            part = (tick + 0.5) / pace  # a slide is never caught at rest
            swing = REACH * np.sin(np.pi * part)
            spots = {c: (xs[p], 0) for p, c in enumerate(order)}
            held = {}
            if a == b:
                near = xs[a] + (GAP / 2) * np.sin(np.pi * part) * (1 if front else -1)
                near = min(max(near, xs[0] - GAP / 2), xs[-1] + GAP / 2)
                spots[order[a]] = (near, swing)
                held[order[a]] = 1 if front else -1
            else:
                for start, end, way in ((a, b, 1), (b, a, -1)):
                    x = xs[start] + (xs[end] - xs[start]) * part
                    spots[order[start]] = (x, way * (1 if front else -1) * swing)
                    held[order[start]] = -way
            frames.append(table([spots[c] for c in range(len(order))], held))
        order[a], order[b] = order[b], order[a]
    frames.append(table([(xs[order.index(c)], 0) for c in range(len(order))]))
    return np.stack(frames), order


class Cups(gym.Env):
    """Watch the whole trick, then name one place."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, cups=MOST, swaps=12, pace=3):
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
        self.beats = schedule(self.np_random, self.cups, self.swaps)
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
