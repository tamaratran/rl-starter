"""Fix planted CSS layout bugs to match a target UI mockup, graded by pixel diff."""

from __future__ import annotations

import copy
import string
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from worlds.fonts import sans

from .layout import apply_patch, format_css, format_html, render_tree
from .scenes import PANEL_SIZE, sample_scene

WIDTH, HEIGHT = 960, 520
LIMIT = 3
MAX_PATCH = 4000
MATCH_THRESHOLD = 1.0


def pixel_metrics(target: Image.Image, current: Image.Image) -> tuple[float, float]:
    """Return (matching_pixel_fraction, mean_abs_rgb_diff) between two RGB images."""
    a = np.asarray(target, dtype=np.int16)
    b = np.asarray(current, dtype=np.int16)
    diff = np.abs(a - b)
    matched = float(np.mean(np.max(diff, axis=2) == 0))
    mad = float(np.mean(diff))
    return matched, mad


def draw_observation(
    target: Image.Image,
    current: Image.Image,
    title: str,
    match: float,
    step: int,
    limit: int,
) -> Image.Image:
    """Side-by-side Target Mockup (left) and Current Render (right) observation."""
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#141518")
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, WIDTH, 44), fill="#0f1013")
    draw.line((0, 44, WIDTH, 44), fill="#2d3038", width=1)
    draw.text(
        (20, 22),
        f"PIXELDIFF · {title.upper()}",
        font=sans(15, True),
        fill="#f4f3ee",
        anchor="lm",
    )
    pct_color = "#6ee7b7" if match >= MATCH_THRESHOLD else "#f59e0b"
    draw.text(
        (WIDTH - 20, 22),
        f"Match: {match * 100:.1f}%   ·   Try {step}/{limit}",
        font=sans(14, True),
        fill=pct_color,
        anchor="rm",
    )

    pw, ph = PANEL_SIZE
    left_x, right_x, panel_y = 20, WIDTH - 20 - pw, 78
    draw.text(
        (left_x, 60), "TARGET MOCKUP", font=sans(12, True), fill="#989ca6", anchor="lm"
    )
    draw.text(
        (right_x, 60),
        "CURRENT RENDER",
        font=sans(12, True),
        fill="#f59e0b" if match < MATCH_THRESHOLD else "#6ee7b7",
        anchor="lm",
    )

    canvas.paste(target, (left_x, panel_y))
    canvas.paste(current, (right_x, panel_y))
    draw.rectangle(
        (left_x - 1, panel_y - 1, left_x + pw, panel_y + ph), outline="#2d3038", width=1
    )
    draw.rectangle(
        (right_x - 1, panel_y - 1, right_x + pw, panel_y + ph),
        outline="#2d3038",
        width=1,
    )
    return canvas


class PixelDiff(gym.Env):
    """Side-by-side target UI mockup and broken CSS render; actions are CSS patches.

    ``info["stylesheet"]`` holds the current CSS and ``info["html"]`` holds the DOM tree.
    Each step accepts a CSS patch string (e.g. ``.modal { z-index: 20; }``), re-renders
    deterministically, and grades by pixel match against the target mockup.
    """

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, render_mode=None, num_bugs: int = 6):
        super().__init__()
        self.render_mode = render_mode
        self.num_bugs = num_bugs
        self.observation_space = spaces.Box(
            0, 255, shape=(HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        self.action_space = spaces.Text(
            min_length=1, max_length=MAX_PATCH, charset=string.printable
        )
        self.scene = None
        self.styles = None
        self.planted = None
        self.target_img = None
        self.current_img = None
        self.steps = 0
        self.ended = False

    def _bugs_remaining(self) -> int:
        return sum(
            1
            for sel, prop, _, target_val in self.planted
            if self.styles[sel].get(prop) != target_val
        )

    def _obs_and_info(self, reason: str, applied: int = 0):
        match, mad = pixel_metrics(self.target_img, self.current_img)
        img = draw_observation(
            self.target_img,
            self.current_img,
            self.scene.title,
            match,
            self.steps,
            LIMIT,
        )
        won = match >= MATCH_THRESHOLD
        info = {
            "scene": self.scene.name,
            "title": self.scene.title,
            "stylesheet": format_css(self.styles),
            "html": format_html(self.scene.root),
            "pixel_match": round(match, 6),
            "mean_abs_diff": round(mad, 3),
            "applied": applied,
            "steps": self.steps,
            "success": won,
            "reason": "pixel match" if won else reason,
        }
        if self.ended:
            info["bugs_remaining"] = self._bugs_remaining()
        return np.asarray(img, dtype=np.uint8), info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.scene, self.styles, self.planted = sample_scene(
            self.np_random, self.num_bugs
        )
        self.target_img = render_tree(
            self.scene.root, self.scene.target_styles, PANEL_SIZE
        )
        self.current_img = render_tree(self.scene.root, self.styles, PANEL_SIZE)
        self.steps = 0
        self.ended = False
        return self._obs_and_info("patching")

    def step(self, action):
        if self.scene is None or self.ended:
            raise RuntimeError("Episode has not been reset or is already finished")
        if not isinstance(action, str) or len(action) > MAX_PATCH:
            raise ValueError(
                f"Send a CSS patch string of at most {MAX_PATCH} characters"
            )
        self.styles, applied = apply_patch(self.styles, action)
        self.current_img = render_tree(self.scene.root, self.styles, PANEL_SIZE)
        self.steps += 1
        match, _ = pixel_metrics(self.target_img, self.current_img)
        won = match >= MATCH_THRESHOLD
        truncated = (self.steps >= LIMIT) and not won
        self.ended = won or truncated
        reason = "pixel match" if won else ("out of tries" if truncated else "patching")
        obs, info = self._obs_and_info(reason, applied=applied)
        return obs, float(won), won, truncated, info

    def render(self):
        if self.scene is None:
            return None
        match, _ = pixel_metrics(self.target_img, self.current_img)
        return np.asarray(
            draw_observation(
                self.target_img,
                self.current_img,
                self.scene.title,
                match,
                self.steps,
                LIMIT,
            ),
            dtype=np.uint8,
        )


def solve(env: PixelDiff) -> list[str]:
    """Reference solver grouping planted fixes into at most `LIMIT` CSS patches."""
    rules = [
        f"{sel} {{ {prop}: {target_val}; }}" for sel, prop, _, target_val in env.planted
    ]
    if len(rules) <= LIMIT:
        chunks = rules
    else:
        chunk = (len(rules) + LIMIT - 1) // LIMIT
        chunks = ["\n".join(rules[i : i + chunk]) for i in range(0, len(rules), chunk)]

    styles = copy.deepcopy(env.styles)
    patches: list[str] = []
    for patch in chunks:
        styles, _ = apply_patch(styles, patch)
        patches.append(patch)
        current = render_tree(env.scene.root, styles, PANEL_SIZE)
        match, _ = pixel_metrics(env.target_img, current)
        if match >= MATCH_THRESHOLD:
            break
    return patches
