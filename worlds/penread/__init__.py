"""Name the word a hand wrote from a muted clip of the pen moving; the pen leaves no ink."""

import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

CLIPS = Path(__file__).with_name("clips")
WIDTH, HEIGHT, FPS = 270, 480, 12
RULES = (
    "A real camera filmed a hand writing one English word on paper, in lowercase, once, "
    "from its first letter to its last. The pen leaves no ink, so the paper stays blank, "
    "and the clip has no sound. Work out the word from how the pen and hand move."
)


@lru_cache
def listed():
    """Every clip: its file, the word written and the handwriting style."""
    return json.loads((CLIPS / "clips.json").read_text(encoding="utf-8"))


@lru_cache
def frames(clip):
    """The clip's frames, FPS per second, as (T, HEIGHT, WIDTH, 3)."""
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(CLIPS / f"{clip}.mp4"),
            "-vf",
            f"fps={FPS},scale={WIDTH}:{HEIGHT}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def letters(text):
    return "".join(each for each in str(text).lower() if each.isalpha())


class PenRead(gym.Env):
    """Watch the whole clip, then name the word; the seed picks the clip."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = spaces.Sequence(
            spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8), stack=True
        )
        self.action_space = spaces.Text(32)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        clips = listed()
        self.clip = clips[(seed or 0) % len(clips)]
        self.video = frames(self.clip["clip"]).copy()
        self.verdict = None
        info = {
            "statement": RULES,
            "frames": len(self.video),
            "fps": FPS,
            "style": self.clip["style"],
        }
        return self.video, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The word has already been named")
        if not isinstance(action, str):
            raise ValueError("Name the word as text")
        success = letters(action) == self.clip["word"]
        self.verdict = {
            "success": success,
            "reason": "named the word" if success else "named another word",
            "named": action,
            "word": self.clip["word"],
        }
        return self.video, float(success), True, False, self.verdict

    def render(self):
        return self.video[len(self.video) // 2]


def replay(seed, candidate):
    """Grade a saved answer on the clip."""
    env = PenRead()
    env.reset(seed=seed)
    return env.step(candidate)[-1]
