"""Timed Reply: answer so that the whole request takes exactly 25 seconds."""

import time
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from worlds.fonts import sans

WIDTH, HEIGHT = 900, 420
CHARSET = "".join(chr(code) for code in range(32, 127)) + "\n"


def grade(seconds, target=25.0, tolerance=1.0):
    """Judge how long a reply took. Returns the reward and the verdict."""
    off = round(seconds - target, 2)
    won = abs(off) <= tolerance
    side = "on time" if won else "too slow" if off > 0 else "too fast"
    reason = f"{side}: {seconds:.2f} s, {abs(off):.2f} s off"
    verdict = {"success": won, "reason": reason, "seconds": seconds, "off": off}
    return float(won), verdict


class TimedReply(gym.Env):
    """Reply so that the time from `reset` to `step` is exactly `target` seconds.

    The clock starts when `reset` returns and stops when `step` is called, so it times
    the whole of the agent's turn: reading, thinking and writing the reply. The action
    is the reply, and what it says does not matter. You win when the time is within
    `tolerance` seconds of `target`. One step ends the episode.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(self, render_mode=None, target=25.0, tolerance=1.0, clock=None):
        if not 0 < tolerance < target:
            raise ValueError("tolerance must be above 0 and below target")
        self.render_mode, self.target, self.tolerance = render_mode, target, tolerance
        self.clock = clock or time.monotonic
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.action_space = spaces.Text(min_length=0, max_length=20000, charset=CHARSET)
        self.started, self.verdict = None, {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.verdict = None
        picture, info = self.render(), self.info()
        self.started = self.clock()
        return picture, info

    def info(self):
        known = {
            "target": self.target,
            "tolerance": self.tolerance,
            "success": False,
            "reason": "no reply yet",
        }
        return known | (self.verdict or {})

    def step(self, action):
        seconds = self.clock() - (self.started or 0)
        if self.verdict is not None:
            raise RuntimeError("Call reset before step")
        reward, self.verdict = grade(round(seconds, 2), self.target, self.tolerance)
        return self.render(), reward, True, False, self.info()

    def render(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f4f1ea")
        draw = ImageDraw.Draw(image)
        draw.text(
            (WIDTH / 2, 70), "Your reply must take", "#1f1f1f", sans(34), anchor="mm"
        )
        draw.text(
            (WIDTH / 2, 200),
            f"{self.target:.2f} s",
            "#1f1f1f",
            sans(120, bold=True),
            anchor="mm",
        )
        note = f"from the request being sent to the whole reply arriving, give or take {self.tolerance:g} s"
        draw.text((WIDTH / 2, 340), note, "#5a6577", sans(22), anchor="mm")
        return np.asarray(image)
