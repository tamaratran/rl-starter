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
from . import camera
from .camera import HEIGHT, WIDTH

PAGE_W, MARGIN, COLUMN = 320, 30, 260  # a candidate page and its text column, pixels
TOP, PITCH, FOOT = 30, 16, 26  # first line, line spacing and room for the page number
INDENT, TYPE = 14, 11
PAPER, INK = (250, 247, 238), (40, 38, 36)
COLUMN_MM, PITCH_MM = 118.0, 7.2  # the printed column as the reader holds it
TITLE, AUTHOR = ("PRIDE AND", "PREJUDICE"), "JANE AUSTEN"
VARIANTS = {
    "4pages": {"pages": 4, "lines": 14, "pace": 0.26, "zoom": 2.1},
    "6pages": {"pages": 6, "lines": 14, "pace": 0.24, "zoom": 1.6},
    "10pages-fast": {"pages": 10, "lines": 16, "pace": 0.2, "zoom": 1.6},
    "real-srijit": {"pages": 6, "clip": "srijit"},
}
REAL_CLIPS = ("srijit",)
RULES = (
    "A webcam recorded someone reading one page of a book. You can see their face and the "
    "book's cover but never the page. The clip is not mirrored, so the reader's left is on "
    "the right of the picture. They glance at the camera, read the page once from its first "
    "line to its last, and look up again. It is ordinary reading: the eyes rest on most words "
    "for about a quarter of a second, skip short ones, sometimes go back, and return to the "
    "left for each new line; the reader blinks, and the head moves. The candidate pages are "
    "consecutive pages of that book. Name the one they read."
)
REAL_RULES = (
    "A real webcam recorded someone reading one page of Quantum Computing Since Democritus "
    "(sped up 4x). You can see their face and the edge of the book but never the page. The "
    "clip is not mirrored, so the reader's left is on the right of the picture. They read "
    "the page once from its first line to its last. The candidate pages are consecutive pages "
    "of that book. Name the one they read."
)


@lru_cache
def book():
    """The whole text set justified in the column: per line, its words as (word, left, right)."""
    face, lines = serif(TYPE), []
    space = face.getlength(" ")
    width = lru_cache(None)(face.getlength)
    for paragraph in (
        Path(__file__).with_name("book.txt").read_text(encoding="utf-8").splitlines()
    ):
        row, left = [], INDENT
        for word in paragraph.split():
            if (
                row
                and left + sum(map(width, row)) + space * len(row) + width(word)
                > COLUMN
            ):
                lines.append(justify(row, left, width, None))
                row, left = [], 0
            row.append(word)
        lines.append(justify(row, left, width, space))
    return lines


def justify(row, left, width, space):
    """Place a line's words; full lines are spread to the right margin."""
    if space is None:
        space = (COLUMN - left - sum(map(width, row))) / max(len(row) - 1, 1)
    placed = []
    for word in row:
        placed.append((word, left, left + width(word)))
        left += width(word) + space
    return placed


def shape(page):
    """What tells pages apart from a distance: each line's indent and where it ends."""
    return [(round(line[0][1]), round(line[-1][2] / 26)) for line in page]


def typeset(rng, pages, lines):
    """Consecutive pages from somewhere in the book, no two with nearly the same outline."""
    text = book()
    for _ in range(200):
        first = int(rng.integers(0, (len(text) - pages * lines) // lines)) * lines
        chosen = [
            text[first + i * lines : first + (i + 1) * lines] for i in range(pages)
        ]
        shapes = [shape(page) for page in chosen]
        apart = min(
            sum(a != b for a, b in zip(one, other))
            for i, one in enumerate(shapes)
            for other in shapes[:i]
        )
        if apart >= 3:
            break
    return chosen, 1 + first // lines


def page_height(lines):
    return TOP + lines * PITCH + FOOT


def print_page(page, number):
    """The page as the reader sees it, with the running head and its number at the foot."""
    image = Image.new("RGB", (PAGE_W, page_height(len(page))), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text(
        (PAGE_W // 2, 13), " ".join(TITLE), (120, 116, 108), serif(8), anchor="mm"
    )
    for row, line in enumerate(page):
        for word, left, _ in line:
            draw.text((MARGIN + left, TOP + row * PITCH), word, INK, serif(TYPE))
    foot = page_height(len(page)) - FOOT // 2
    draw.text((PAGE_W // 2, foot), str(number), INK, serif(11), anchor="mm")
    return np.asarray(image)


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


def spans(page):
    """Each printed line as (down, left, right) in fractions of the page and the column."""
    return [
        ((row + 0.5) / len(page), line[0][1] / COLUMN, line[-1][2] / COLUMN)
        for row, line in enumerate(page)
    ]


def read(rng, page, pace):
    """The fixations of one reading as (seconds, across, down, kind), from reading research.

    Most words get one fixation a little left of their middle; short words are often skipped,
    long ones looked at twice; about one move in nine goes back; a new line is often reached
    short, with a quick correction; the end of a sentence holds the eye longer.
    """
    char = serif(TYPE).getlength("n") / COLUMN
    stops = []

    def rest(word, down, where=None, kind="word", scale=1.0):
        text, left, right = word
        if where is None:
            where = rng.normal(0.42, 0.14)
        across = (left + np.clip(where, 0.05, 0.95) * (right - left)) / COLUMN
        across += rng.normal(0, 0.8 * char)
        hold = pace * rng.lognormal(-0.06, 0.34) * (1 + 0.035 * (len(text) - 5)) * scale
        if text[-1] in ".?!”" or text[-2:-1] in ".?!":
            hold *= 1.3
        stops.append((float(np.clip(hold, 0.08, 0.9)), float(across), down, kind))

    for row, line in enumerate(page):
        down = (row + 0.5) / len(page)
        at = 1 if len(line) > 2 and len(line[0][0]) <= 3 and rng.random() < 0.3 else 0
        if row and rng.random() < 0.45:  # the return sweep falls short
            short = (line[at][1] + rng.uniform(5, 9) * char * COLUMN) / COLUMN
            stops.append((float(rng.uniform(0.11, 0.17)), float(short), down, "short"))
        rest(line[at], down)
        while at < len(line) - 1:
            word = line[at][0]
            if len(word) >= 8 and rng.random() < 0.28:
                rest(line[at], down, rng.normal(0.78, 0.08), "again", 0.75)
            if at >= 2 and rng.random() < 0.11:
                back = at - int(rng.integers(1, 4))
                rest(line[max(back, 0)], down, kind="back", scale=0.85)
            at += 1
            while at < len(line) - 1:
                size = len(line[at][0].strip(",.;:?!“”‘’"))
                if rng.random() < (0.62 if size <= 3 else 0.22 if size <= 5 else 0.05):
                    at += 1
                else:
                    break
            rest(line[at], down)
    return stops


def perform(rng, page, pace, fps):
    """What each frame catches: where the gaze rests (None off the page) and how shut the eyes are."""
    stops = read(rng, page, pace)
    spell, moments, clock = (
        [],
        [],
        float(rng.uniform(0.5, 0.9)),
    )  # first a look at the camera
    wander = rng.random() < 0.3 and int(rng.integers(len(stops) // 5, len(stops) - 5))
    blinks = []
    for count, (hold, across, down, kind) in enumerate(stops):
        jump = 0.03 + 0.05 * (count > 0 and down != stops[count - 1][2])
        if jump > 0.05 and rng.random() < 0.3:  # blinks gather at line ends
            blinks.append(clock + rng.uniform(-0.05, 0.05))
        clock += jump
        if count and count == wander:  # a glance away from the page
            clock += float(rng.uniform(0.5, 1.1))
        spell.append((clock, clock + hold, across, down))
        clock += hold
    done = clock + float(rng.uniform(0.5, 0.9))
    at = float(rng.exponential(6.0))
    while at < done:
        blinks.append(at)
        at += 0.4 + float(rng.exponential(6.0))
    blinks = [(start, float(rng.uniform(0.14, 0.32))) for start in blinks]
    for time in np.arange(0, done, 1 / fps) + float(rng.uniform(0, 1 / fps)):
        # A move between two words is over within a frame: the camera catches where it lands.
        spot = next((s[2:] for s in spell if s[0] - 0.1 <= time < s[1]), None)
        shut = 0.0
        for start, long in blinks:
            phase = (time - start) / long
            if 0 < phase < 1:
                shut = max(shut, min(1.0, 2.6 * min(phase / 0.35, (1 - phase) / 0.65)))
        moments.append((spot, shut))
    return moments, stops


def smooth(rng, count, size, slow):
    """A slow wander: `count` values within about `size`."""
    steps = np.arange(count)
    total = np.zeros(count)
    for wave in range(3):
        period = slow * rng.uniform(0.6, 1.6) / (wave + 1)
        total += np.sin(2 * np.pi * steps / period + rng.uniform(0, 6.28)) / (wave + 1)
    return size * total / 1.8


def shoot(rng, page, pace, zoom, fps):
    """Every frame of one reading, where the gaze truly rested in each, and the fixations."""
    moments, stops = perform(rng, page, pace, fps)
    person = camera.cast(rng, zoom)
    back = camera.backdrop(person)
    jacket = camera.jacket(person, TITLE, AUTHOR)
    count = len(moments)
    away = float(rng.uniform(270, 340))  # millimetres from the eyes to the page
    below = np.radians(rng.uniform(19, 27))  # the page sits under the camera
    aside = np.radians(rng.uniform(-3, 3))
    tall = len(page) * PITCH_MM
    aim = np.zeros((count, 2))  # where the gaze points, right and down from the camera
    for index, (spot, _) in enumerate(moments):
        if spot is not None:
            aim[index] = (
                aside + np.arctan((spot[0] - 0.5) * COLUMN_MM / away),
                below + np.arctan((spot[1] - 0.5) * tall / away),
            )
            aim[index] += rng.normal(0, np.radians(0.15), 2)
        elif 0 < index < count - 1 and moments[index - 1][0] is not None:
            aim[index] = (
                np.radians(rng.uniform(-14, 14)),
                np.radians(rng.uniform(-6, 8)),
            )
    # The head does part of the work, late, and never keeps still.
    share = (float(rng.uniform(0.05, 0.2)), float(rng.uniform(0.3, 0.5)))
    head = np.zeros((count, 2))
    follow = aim[0] * share
    for index in range(count):
        follow = follow + 0.45 * (aim[index] * share - follow)
        head[index] = follow
    head += np.stack(
        [smooth(rng, count, np.radians(1.2), 40) for _ in range(2)], axis=1
    )
    head[:, 1] += 0.25 * below
    slide = np.stack([smooth(rng, count, size, 60) for size in (5.0, 3.0)], axis=1)
    if rng.random() < 0.35:  # the reader shifts in the chair once
        when, far = (
            int(rng.integers(count // 4, 3 * count // 4)),
            rng.uniform(-10, 10, 2),
        )
        slide += far * np.clip((np.arange(count) - when) / 3, 0, 1)[:, None]
    lean = 1 + smooth(rng, count, 0.02, 70)
    roll = smooth(rng, count, np.radians(1.3), 50) + np.radians(rng.uniform(-2, 2))
    hold = np.stack([smooth(rng, count, size, 30) for size in (2.5, 2.0, 0.8)], axis=1)
    gain = 1 + smooth(rng, count, 0.025, 25)
    grain = np.random.default_rng(int(rng.integers(1 << 30)))
    frames = []
    for index, (_, shut) in enumerate(moments):
        centre = np.array(person["centre"]) + slide[index]
        pose = (
            centre,
            person["zoom"] * lean[index],
            roll[index],
            *head[index],
            hold[index],
            gain[index],
        )
        frames.append(
            camera.frame(
                person, back, jacket, pose, aim[index] - head[index], shut, grain
            )
        )
    gaze = np.array(
        [spot if spot is not None else (np.nan, np.nan) for spot, _ in moments]
    )
    return np.stack(frames), gaze, stops


class EyeRead(gym.Env):
    """Watch the whole clip, compare it with the candidate pages, then name one page."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(
        self, render_mode=None, pages=6, lines=14, pace=0.24, zoom=1.6, clip=None
    ):
        if clip is not None and clip not in REAL_CLIPS:
            raise ValueError(f"Unknown real clip {clip!r}; use one of {REAL_CLIPS}")
        if not 2 <= pages <= 12 or not 8 <= lines <= 16:
            raise ValueError("Use 2 to 12 candidate pages of 8 to 16 lines")
        if not 0.18 <= pace <= 0.4 or not 1.2 <= zoom <= 2.4:
            raise ValueError(
                "Use 0.18 to 0.4 seconds a fixation and 1.2 to 2.4 pixels a millimetre"
            )
        self.render_mode = render_mode
        self.pages, self.lines, self.pace, self.zoom = pages, lines, pace, zoom
        self.clip = clip
        self.observation_space = spaces.Sequence(
            spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8), stack=True
        )
        self.action_space = spaces.Discrete(pages)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.clip is not None:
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
            self.gaze = np.empty((0, 2))
            self.stops = []
            self.verdict = None
            info = {
                "statement": REAL_RULES,
                "pages": self.sheets,
                "numbers": self.numbers,
                "frames": len(self.video),
                "fps": int(meta["fps"]),
            }
            return self.video, info
        self.book, first = typeset(rng, self.pages, self.lines)
        self.numbers = list(range(first, first + self.pages))
        self.sheets = np.stack(
            [print_page(page, n) for page, n in zip(self.book, self.numbers)]
        )
        self.read = int(rng.integers(self.pages))
        fps = self.metadata["render_fps"]
        self.video, self.gaze, self.stops = shoot(
            rng, self.book[self.read], self.pace, self.zoom, fps
        )
        self.verdict = None
        info = {
            "statement": RULES,
            "pages": self.sheets,
            "numbers": self.numbers,
            "frames": len(self.video),
            "fps": fps,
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
        """The last frame; after the answer, the named page beside the page read, with the fixations."""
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
        for _, across, down, _ in self.stops:
            x = WIDTH // 2 + MARGIN + across * COLUMN
            y = 34 + TOP + down * self.lines * PITCH
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(214, 60, 60))
        return np.asarray(board)


def replay(seed, candidate, **settings):
    """Grade a saved answer on a fresh reading."""
    env = EyeRead(**settings)
    env.reset(seed=seed)
    return env.step(candidate)[-1]
