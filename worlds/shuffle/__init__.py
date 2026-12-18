"""Follow one card while the cards on a table swap places quickly."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from ..fonts import sans

WIDTH, HEIGHT = 320, 180
CARD_W, CARD_H = 36, 52
GAP = 56  # between the centres of neighbouring places
MOST = 5  # places that fit on the table
LIFT = CARD_H  # how far a moving card swings above or below the row
SHOWN = 2  # opening frames with the card face up
FELT, BACK, EDGE, FACE, RED = (
    (24, 92, 62),
    (44, 76, 160),
    (236, 236, 228),
    (250, 250, 244),
    (200, 40, 40),
)
RULES = (
    "The video shows cards on a table. One card is face up at the start, then it is turned over "
    "and the cards swap places. Places are numbered from 0 at the left. "
    "Submit the number of the place where that card ends up."
)


def places(cards):
    return [WIDTH // 2 + round((i - (cards - 1) / 2) * GAP) for i in range(cards)]


def schedule(rng, cards, swaps):
    """For each beat, one or two swaps whose stretches of table do not overlap."""
    beats = []
    for _ in range(swaps):
        a, b = sorted(int(v) for v in rng.choice(cards, 2, replace=False))
        pairs = [(a, b)]
        free = [
            (c, d) for c in range(cards) for d in range(c + 1, cards) if d < a or c > b
        ]
        if free and rng.random() < 0.5:
            pairs.append(free[int(rng.integers(len(free)))])
        beats.append(sorted(pairs))
    return beats


def card(face):
    image = Image.new("RGB", (CARD_W, CARD_H), EDGE)
    draw = ImageDraw.Draw(image)
    if face:
        draw.rectangle((2, 2, CARD_W - 3, CARD_H - 3), fill=FACE)
        draw.text((CARD_W // 2, CARD_H // 2), "Q", RED, sans(26, True), anchor="mm")
    else:
        draw.rectangle((3, 3, CARD_W - 4, CARD_H - 4), fill=BACK)
    return np.asarray(image)


def table(spots, face_up=None):
    """One frame with a card centred on each (x, y) spot; later spots are drawn on top."""
    frame = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    frame[:] = FELT
    for index, (x, y) in enumerate(spots):
        left, top = round(x) - CARD_W // 2, round(y) - CARD_H // 2
        frame[top : top + CARD_H, left : left + CARD_W] = card(index == face_up)
    return frame


def film(order, beats, pace, target):
    """Every frame of the shuffle, and the card standing at each place when it ends."""
    xs, row = places(len(order)), HEIGHT // 2
    order = list(order)
    still = [(xs[order.index(c)], row) for c in range(len(order))]
    frames = [table(still, target)] * SHOWN + [table(still)]
    for pairs in beats:
        for tick in range(1, pace + 1):
            part = tick / pace
            swing = LIFT * np.sqrt(np.sin(np.pi * part))
            spots = {c: (xs[p], row) for p, c in enumerate(order)}
            for a, b in pairs:
                for start, end, side in ((a, b, -1), (b, a, 1)):
                    x = xs[start] + (xs[end] - xs[start]) * part
                    spots[order[start]] = (x, row + side * swing)
            resting = [c for c in spots if spots[c][1] == row]
            moving = [c for c in spots if spots[c][1] != row]
            frames.append(table([spots[c] for c in resting + moving]))
        for a, b in pairs:
            order[a], order[b] = order[b], order[a]
    return np.stack(frames), order


class Shuffle(gym.Env):
    """Watch the whole shuffle, then name one place."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 12}

    def __init__(self, render_mode=None, cards=MOST, swaps=20, pace=3):
        if not 2 <= cards <= MOST:
            raise ValueError(f"The table holds 2 to {MOST} cards")
        if swaps < 1 or not 2 <= pace <= 6:
            raise ValueError("Use at least one swap and 2 to 6 frames per swap")
        self.render_mode = render_mode
        self.cards, self.swaps, self.pace = cards, swaps, pace
        length = SHOWN + 1 + swaps * pace
        self.observation_space = spaces.Box(
            0, 255, (length, HEIGHT, WIDTH, 3), np.uint8
        )
        self.action_space = spaces.Discrete(cards)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.target = int(self.np_random.integers(self.cards))
        beats = schedule(self.np_random, self.cards, self.swaps)
        self.video, order = film(range(self.cards), beats, self.pace, self.target)
        self.place = order.index(self.target)
        self.verdict = None
        info = {
            "statement": RULES,
            "cards": self.cards,
            "frames": len(self.video),
            "fps": self.metadata["render_fps"],
        }
        return self.video, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The place has already been named")
        if isinstance(action, (bool, float)) or not self.action_space.contains(action):
            raise ValueError(f"Name a place from 0 to {self.cards - 1}")
        success = int(action) == self.place
        self.verdict = {
            "success": success,
            "reason": "found the card" if success else "picked another card",
            "picked": int(action),
            "place": self.place,
        }
        return self.video, float(success), True, False, dict(self.verdict)

    def render(self):
        """The last frame, with the card turned face up once a place is named."""
        if not self.verdict:
            return self.video[-1]
        row = HEIGHT // 2
        frame = table([(x, row) for x in places(self.cards)], self.place)
        return frame
