"""Tell which page of a book someone is reading from a webcam clip of their eyes."""

import json
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageOps

from ..fonts import sans, serif

WIDTH, HEIGHT = 640, 360
PAGE_W = 320
PAPER, INK = (250, 247, 238), (40, 38, 36)
VARIANTS = {"real-srijit": {"pages": 6, "clip": "srijit"}}
REAL_CLIPS = ("srijit",)
REAL_RULES = (
    "A real webcam recorded someone reading one page of Quantum Computing Since Democritus "
    "(sped up 4x). You can see their face and the edge of the book but never the page. The "
    "clip is not mirrored, so the reader's left is on the right of the picture. They read "
    "the page once from its first line to its last. The candidate pages are consecutive pages "
    "of that book. Name the one they read."
)


def print_real_page(lines, number, title, chapter):
    """Render a real book page with exact line breaks, paragraph indents, and blank lines."""
    pitch, top, foot, margin, indent = 11, 28, 22, 18, 12
    height = top + 34 * pitch + foot
    image = Image.new("RGB", (PAGE_W, height), PAPER)
    draw = ImageDraw.Draw(image)
    header = f"{number}  {title}" if number % 2 == 0 else f"{chapter}  {number}"
    draw.text((PAGE_W // 2, 13), header, (120, 116, 108), serif(7), anchor="mm")
    face = serif(7)
    for row, entry in enumerate(lines):
        text = entry["text"]
        if not text:
            continue
        x = margin + (indent if entry["indent"] else 0)
        draw.text((x, top + row * pitch), text, INK, face)
    draw.text(
        (PAGE_W // 2, height - foot // 2), str(number), INK, serif(10), anchor="mm"
    )
    return np.asarray(image)


@lru_cache
def load_real(name):
    """Load a real webcam filmstrip and its ground-truth candidate pages."""
    folder = Path(__file__).with_name("real")
    meta = json.loads((folder / f"{name}_pages.json").read_text(encoding="utf-8"))
    strip = Image.open(folder / f"{name}.jpg").convert("RGB")
    cols, count = meta["cols"], meta["frames"]
    frames = np.stack(
        [
            np.asarray(
                strip.crop(
                    (
                        (i % cols) * WIDTH,
                        (i // cols) * HEIGHT,
                        (i % cols + 1) * WIDTH,
                        (i // cols + 1) * HEIGHT,
                    )
                )
            )
            for i in range(count)
        ]
    )
    return frames, meta


class EyeRead(gym.Env):
    """Watch the whole clip, compare it with the candidate pages, then name one page."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(self, render_mode=None, pages=6, clip="srijit"):
        if clip not in REAL_CLIPS:
            raise ValueError(f"Unknown real clip {clip!r}; use one of {REAL_CLIPS}")
        if not 2 <= pages <= 6:
            raise ValueError("Use 2 to 6 candidate pages")
        self.render_mode = render_mode
        self.pages, self.clip = pages, clip
        self.observation_space = spaces.Sequence(
            spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8), stack=True
        )
        self.action_space = spaces.Discrete(pages)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        frames, meta = load_real(self.clip)
        available = sorted(int(k) for k in meta["pages"])
        if self.pages > len(available):
            raise ValueError(
                f"Clip {self.clip!r} only has {len(available)} candidate pages"
            )
        answer = int(meta["answer"])
        ans_pos = available.index(answer)
        lo = max(0, ans_pos - self.pages + 1)
        hi = min(ans_pos, len(available) - self.pages)
        start = int(rng.integers(lo, hi + 1)) if hi > lo else lo
        self.numbers = available[start : start + self.pages]
        self.book = [meta["pages"][str(n)] for n in self.numbers]
        self.sheets = np.stack(
            [
                print_real_page(page, n, meta["title"], meta["chapter"])
                for page, n in zip(self.book, self.numbers)
            ]
        )
        self.read = self.numbers.index(answer)
        self.video = frames.copy()
        self.verdict = None
        info = {
            "statement": REAL_RULES,
            "pages": self.sheets,
            "numbers": self.numbers,
            "frames": len(self.video),
            "fps": int(meta["fps"]),
        }
        return self.video, info

    def step(self, action):
        if self.verdict is not None:
            raise RuntimeError("The page has already been named")
        if isinstance(action, (bool, float)) or not self.action_space.contains(action):
            raise ValueError(f"Name a candidate from 0 to {self.pages - 1}")
        success = int(action) == self.read
        self.verdict = {
            "success": success,
            "reason": "named the page" if success else "named another page",
            "picked": self.numbers[int(action)],
            "page": self.numbers[self.read],
        }
        return self.video, float(success), True, False, self.verdict

    def render(self):
        """The last frame; after the answer, the named page beside the page read."""
        if self.verdict is None:
            return self.video[-1]
        picked = self.numbers.index(self.verdict["picked"])
        board = Image.new("RGB", (WIDTH, HEIGHT), (24, 26, 28))
        draw = ImageDraw.Draw(board)
        for column, index, label in ((0, picked, "Named"), (1, self.read, "Read")):
            left = column * (WIDTH // 2)
            sheet = Image.fromarray(self.sheets[index])
            if sheet.height > HEIGHT - 34:
                sheet = ImageOps.contain(sheet, (PAGE_W, HEIGHT - 34))
            board.paste(sheet, (left + (PAGE_W - sheet.width) // 2, 34))
            good = index == self.read
            draw.text(
                (left + PAGE_W // 2, 17),
                f"{label}: page {self.numbers[index]}",
                (167, 219, 181) if good else (240, 180, 90),
                sans(15, True),
                anchor="mm",
            )
        return np.asarray(board)


def replay(seed, candidate, **settings):
    """Grade a saved answer on the clip."""
    env = EyeRead(**settings)
    env.reset(seed=seed)
    return env.step(candidate)[-1]
