"""Find one friend in a packed concert crowd, seen from eye level."""

from math import atan2, cos, degrees, hypot, radians, sin
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import HEIGHT, WIDTH, draw

HALL = (24.0, 20.0)  # metres across and from the back wall to the stage
BODY = 0.22  # radius of a person, and of you
REACH = 1.0  # you have met your friend inside this distance
PACE, SPIN = 1.2, 120.0  # metres and degrees per second
PARDON = 1.5  # seconds lost each time you walk into someone
STRIDE = 0.05
HEADCOUNT = 330
COLORS = {
    "red": "#d8443c",
    "orange": "#f08a24",
    "yellow": "#f2d13a",
    "green": "#3fa860",
    "teal": "#2aa6a0",
    "blue": "#3b6fd6",
    "purple": "#8a55c8",
    "pink": "#ee7fb0",
    "white": "#e9e6df",
    "black": "#26262b",
    "grey": "#8b8d94",
}
HATS = ("none", "none", "none", "cap", "beanie")
SKIN = ("#f1c9a5", "#e0ac83", "#c68b5e", "#a56a43", "#7a4a2c", "#f6d7bd")
HAIR = ("#1d1a18", "#3a2a1c", "#6b4a2a", "#b98b4a", "#d9c07a", "#8d2f23", "#9a9a9a")


def crowd(rng):
    """Scatter people, packed tighter toward the stage, never overlapping."""
    spots = np.empty((0, 2))
    while len(spots) < HEADCOUNT:
        x = rng.uniform(BODY, HALL[0] - BODY)
        y = 3 + (HALL[1] - 4.5) * rng.random() ** 0.75
        if not len(spots) or np.hypot(*(spots - (x, y)).T).min() > 0.62:
            spots = np.vstack([spots, (x, y)])
    names = list(COLORS)
    people = {
        "spot": spots,
        "height": rng.normal(1.71, 0.085, HEADCOUNT).clip(1.5, 1.98),
        "skin": rng.integers(len(SKIN), size=HEADCOUNT),
        "hair": rng.integers(len(HAIR), size=HEADCOUNT),
        "top": rng.integers(len(names), size=HEADCOUNT),
        "hat": rng.integers(len(HATS), size=HEADCOUNT),
        "hat_color": rng.integers(len(names), size=HEADCOUNT),
        "phone": rng.random(HEADCOUNT) < 0.1,
        "sway": rng.random(HEADCOUNT),
    }
    return people


class Concert3D(gym.Env):
    """Turn and walk through the crowd until you stand beside your friend.

    The observation is what you see: no map, no marker on the friend. ``info["friend"]``
    says what they are wearing. Each action is ``[turn_deg, walk_m]``: turn first
    (positive is left), then walk forward. Walking into someone stops you and costs time.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Box(
            np.array([-180, 0], dtype=np.float32), np.array([180, 3], dtype=np.float32)
        )
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        from .solver import route  # the solver replays this class

        while True:
            self.people = crowd(rng)
            spots = self.people["spot"]
            self.spot = np.array([rng.uniform(6, HALL[0] - 6), 1.0])
            self.heading = 0.0
            deep = np.flatnonzero((spots[:, 1] > 9) & (spots[:, 1] < HALL[1] - 3))
            self.friend = int(rng.choice(deep))
            if route(self.spot, spots, self.friend) is not None:
                break
        names = list(COLORS)
        hat, top = rng.choice(len(names), 2, replace=False)
        people = self.people
        # Nobody else wears both; plenty wear one of the two.
        both = (people["hat"] == HATS.index("beanie")) & (people["hat_color"] == hat)
        people["top"][both & (people["top"] == top)] = (top + 1) % len(names)
        people["hat"][self.friend] = HATS.index("beanie")
        people["hat_color"][self.friend] = hat
        people["top"][self.friend] = top
        people["phone"][self.friend] = True
        article = "an" if names[top][0] in "aeiou" else "a"
        self.look = f"{names[hat]} beanie and {article} {names[top]} jacket"
        gap = hypot(*(spots[self.friend] - self.spot))
        self.remaining = round(25 + 4 * gap, 1)
        self.elapsed, self.bumps, self.reason = 0.0, 0, "searching"
        return self.render(), self.info()

    def info(self):
        return {
            "reason": self.reason,
            "friend": self.look,
            "remaining": round(max(self.remaining - self.elapsed, 0), 1),
            "bumps": self.bumps,
            "success": self.reason == "met friend",
        }

    def state(self, spent=0.0):
        """Where you are and the crowd as it stands now, for drawing a replay."""
        clock = self.elapsed + spent
        return {
            "spot": self.spot.copy(),
            "heading": self.heading,
            "people": self.people | {"spot": self.people["spot"].copy()},
            "left": max(self.remaining - clock, 0),
            "clock": clock,  # the crowd, the band, and the lights move with it
        }

    def step(self, action, trace=None):
        if self.reason != "searching":
            raise RuntimeError("Start a new concert before moving")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Turn up to 180 degrees and walk up to 3 metres")
        turn, walk = float(action[0]), float(action[1])
        spots = self.people["spot"]
        spent = 0.0
        while turn:
            part = float(np.sign(turn) * min(15, abs(turn)))
            turn -= part
            self.heading -= radians(part)
            spent += abs(part) / SPIN
            if trace is not None:
                trace.append(self.state(spent))
        ahead = np.array([sin(self.heading), cos(self.heading)])
        for _ in range(round(walk / STRIDE)):
            if self.elapsed + spent >= self.remaining:
                break
            target = self.spot + ahead * STRIDE
            if not (
                BODY <= target[0] <= HALL[0] - BODY
                and BODY <= target[1] <= HALL[1] - 1.5
            ):
                break
            apart = np.hypot(*(spots - target).T)
            hit = int(apart.argmin())
            if apart[hit] < 2 * BODY:
                # They step back or aside, whichever way has room.
                away = (spots[hit] - self.spot) / max(
                    hypot(*(spots[hit] - self.spot)), 1e-6
                )
                others = np.delete(spots, hit, axis=0)
                for lean in (0, 45, -45, 90, -90):
                    c, s = cos(radians(lean)), sin(radians(lean))
                    moved = spots[hit] + 0.4 * np.array(
                        [c * away[0] - s * away[1], s * away[0] + c * away[1]]
                    )
                    if (
                        np.hypot(*(others - moved).T).min() > 0.5
                        and BODY <= moved[0] <= HALL[0] - BODY
                        and 2 <= moved[1] <= HALL[1] - 1.5
                    ):
                        spots[hit] = moved
                        break
                self.bumps += 1
                spent += PARDON
                break
            self.spot = target
            spent += STRIDE / PACE
            if trace is not None:
                trace.append(self.state(spent))
            if hypot(*(spots[self.friend] - self.spot)) < REACH:
                self.reason = "met friend"
                break
        # Deciding takes time too, so no command is free and standing still ends.
        self.elapsed += max(spent, 0.5)
        if self.reason == "searching" and self.elapsed >= self.remaining:
            self.reason = "out of time"
        done = self.reason != "searching"
        reward = float(self.reason == "met friend") if done else 0.0
        return self.render(), reward, done, False, self.info()

    def bearing(self, point):
        """Degrees to turn (positive left) to face a point on the floor."""
        dx, dy = np.asarray(point) - self.spot
        turn = degrees(self.heading - atan2(dx, dy))
        return (turn + 180) % 360 - 180

    def render(self):
        return np.asarray(draw(self.state()))


def replay(seed, actions):
    """Replay a seed and its actions for the authoritative verdict."""
    env = Concert3D()
    frame, info = env.reset(seed=seed)
    for action in actions:
        frame, _, _, _, info = env.step(action)
    return frame, info
