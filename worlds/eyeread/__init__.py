"""Tell which page of a book someone is reading from a webcam clip of their eyes."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

from ..fonts import sans

WIDTH, HEIGHT = 480, 300
PAGE_W, MARGIN, COLUMN = 240, 20, 200  # a candidate page and its text column, pixels
TOP, PITCH, FOOT = 22, 15, 26  # first line, line spacing and room for the page number
INDENT, TYPE = 14, 11
SUPER = 3  # frames are drawn this many times larger, then reduced
EYES, EYE_Y, BROW_Y = (
    42,
    112,
    88,
)  # half the distance between the eyes; rows on the face
TRAVEL_X, TRAVEL_Y = (
    13.0,
    5.0,
)  # how far an iris moves from centre to the edge of the page
SWAY = 4.0  # pixels the head drifts
WALL, SKIN, HAIR, BROW, WHITE, IRIS, PUPIL, LID, COVER, TITLE, PAPER, INK = (
    (196, 188, 172),
    (214, 166, 132),
    (38, 30, 28),
    (92, 58, 40),
    (244, 240, 234),
    (96, 62, 36),
    (14, 12, 12),
    (198, 148, 116),
    (36, 52, 84),
    (232, 214, 150),
    (250, 247, 238),
    (40, 38, 36),
)
VOCABULARY = (  # noqa: SIM905
    "a an the of to in on at by and but or so if as it he she we they was were had has "
    "is are be not no all one two each much more most some such than then when where "
    "what which who whom this that these those there here from into over under after "
    "before between through against without within toward little great small early "
    "late house window garden letter morning evening winter summer river harbour "
    "mountain kitchen village station captain doctor mother father brother sister "
    "stranger neighbour question answer silence weather journey distance shoulder "
    "remember consider discover continue imagine believe wondered returned listened "
    "answered followed gathered happened finished promised understood certainly "
    "suddenly quietly already perhaps although because however together nothing "
    "something everything afternoon yesterday tomorrow impossible particular "
    "extraordinary nevertheless circumstances conversation"
).split()
VARIANTS = {
    "4pages": {"pages": 4, "lines": 10, "pace": 0.30, "noise": 0.010, "blink": 0.02},
    "6pages": {"pages": 6, "lines": 12, "pace": 0.27, "noise": 0.018, "blink": 0.04},
    "10pages-fast": {
        "pages": 10,
        "lines": 12,
        "pace": 0.20,
        "noise": 0.026,
        "blink": 0.06,
    },
}
RULES = (
    "A webcam recorded someone reading one page of a book. You can see their face and the "
    "book's cover but never the page. The clip is not mirrored, so the reader's left is on "
    "the right of the picture. They read the page once from its first line to its last, "
    "with the fixations, skipped words, re-reads and blinks of ordinary reading, and their "
    "head moves a little. The candidate pages are consecutive pages of that book. Submit "
    "the printed number of the page they read."
)


def typeset(rng, pages, lines):
    """Running text set ragged-right into pages: per line, its words and (left, right) in pixels."""
    face, book, line, left = sans(TYPE), [], [], INDENT
    while len(book) < pages * lines:
        for count in range(int(rng.integers(10, 46)), 0, -1):  # one paragraph
            word = str(rng.choice(VOCABULARY))
            if not line:
                word = word.capitalize() if left else word
            trial = " ".join([*line, word])
            if line and left + face.getlength(trial) > COLUMN:
                right = left + face.getlength(" ".join(line))
                book.append((" ".join(line), left, right))
                line, left, trial = [], 0, word
            line.append(word)
            if count == 1:
                text = " ".join(line) + "."
                book.append((text, left, left + face.getlength(text)))
                line, left = [], INDENT
        if rng.random() < 0.18:  # a section break
            book.append(("", 0, 0))
    book = book[: pages * lines]
    return [book[i * lines : (i + 1) * lines] for i in range(pages)]


def page_height(lines):
    return TOP + lines * PITCH + FOOT


def print_page(page, number):
    """The page as the reader sees it, with its number at the foot."""
    image = Image.new("RGB", (PAGE_W, page_height(len(page))), PAPER)
    draw = ImageDraw.Draw(image)
    for row, (text, left, _) in enumerate(page):
        draw.text((MARGIN + left, TOP + row * PITCH), text, INK, sans(TYPE))
    foot = page_height(len(page)) - FOOT // 2
    draw.text((PAGE_W // 2, foot), str(number), INK, sans(12, True), anchor="mm")
    return np.asarray(image)


def spans(page):
    """Each printed line as (row, left, right) in fractions of the column and the page."""
    return [
        ((row + 0.5) / len(page), left / COLUMN, right / COLUMN)
        for row, (text, left, right) in enumerate(page)
        if text
    ]


def read(rng, lines, pace, hop=(0.13, 0.21), again=0.1):
    """Fixations of one reading as (seconds, across, down); `rng` None reads evenly."""
    stops = []
    for down, left, right in lines:
        at, last = left + 0.04, max(left + 0.04, right - 0.05)
        while True:
            at = min(at, last)
            hold = pace if rng is None else max(0.1, rng.normal(pace, 0.25 * pace))
            stops.append((hold, at, down))
            if at >= last:
                break
            if rng is None:
                at += sum(hop) / 2
            elif at - left > 0.25 and rng.random() < again:
                at -= rng.uniform(0.08, 0.2)
            else:
                at += rng.uniform(*hop)
    return stops


def sample(stops, fps):
    """Where the eyes rest at each frame."""
    ends = np.cumsum([hold for hold, _, _ in stops])
    times = np.arange(0, ends[-1], 1 / fps)
    index = np.minimum(np.searchsorted(ends, times, side="right"), len(stops) - 1)
    return np.array([stops[i][1:] for i in index])


def webcam(gaze, shift, shut=False):
    """One frame: the reader looking at `gaze` on the page with the head moved by `shift`."""
    s = SUPER
    image = Image.new("RGB", (WIDTH * s, HEIGHT * s), WALL)
    draw = ImageDraw.Draw(image)

    def oval(cx, cy, rx, ry, fill):
        box = ((cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s)
        draw.ellipse(box, fill=fill)

    draw.rectangle((0, 0, 150 * s, HEIGHT * s), fill=(182, 172, 154))
    draw.rectangle((330 * s, 40 * s, 440 * s, 150 * s), fill=(120, 140, 150))
    x, y = WIDTH / 2 + shift[0], 125 + shift[1]
    oval(x, y + 150, 150, 90, (70, 76, 66))  # shoulders
    oval(x, y - 12, 118, 132, HAIR)
    draw.rectangle(((x - 22) * s, (y + 80) * s, (x + 22) * s, (y + 140) * s), fill=LID)
    oval(x, y, 86, 108, SKIN)
    oval(x, y - 78, 80, 34, HAIR)
    across = -TRAVEL_X * (2 * gaze[0] - 1)  # the camera faces the reader
    down = TRAVEL_Y * (2 * gaze[1] - 1) + 2
    for side in (-1, 1):
        ex, ey = x + side * EYES, y - 125 + EYE_Y
        brow = ((ex - 24) * s, (y - 125 + BROW_Y) * s, (ex + 24) * s)
        draw.rectangle((*brow, (y - 125 + BROW_Y + 5) * s), fill=BROW)
        if shut:
            draw.line(
                ((ex - 22) * s, (ey + 3) * s, (ex + 22) * s, (ey + 3) * s),
                fill=BROW,
                width=2 * s,
            )
            continue
        eye = Image.new("RGB", image.size, WHITE)
        pen = ImageDraw.Draw(eye)
        ix, iy = ex + across, ey + down
        pen.ellipse(((ix - 9) * s, (iy - 9) * s, (ix + 9) * s, (iy + 9) * s), fill=IRIS)
        pen.ellipse(
            ((ix - 4) * s, (iy - 4) * s, (ix + 4) * s, (iy + 4) * s), fill=PUPIL
        )
        # The upper lid follows the gaze down and always hides the same slice of the iris.
        pen.rectangle(((ex - 30) * s, 0, (ex + 30) * s, (iy - 5) * s), fill=LID)
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).ellipse(
            ((ex - 24) * s, (ey - 12) * s, (ex + 24) * s, (ey + 12) * s), fill=255
        )
        image.paste(eye, mask=mask)
    draw.polygon(
        [
            ((x - 3) * s, (y + 2) * s),
            ((x - 12) * s, (y + 38) * s),
            ((x + 6) * s, (y + 38) * s),
        ],
        fill=LID,
    )
    draw.arc(
        ((x - 26) * s, (y + 40) * s, (x + 26) * s, (y + 72) * s), 20, 160, BROW, 2 * s
    )
    # The open book, held up with its cover to the camera.
    top = 232 * s
    draw.polygon(
        [
            (96 * s, top + 18 * s),
            (238 * s, top),
            (238 * s, HEIGHT * s),
            (96 * s, HEIGHT * s),
        ],
        fill=COVER,
    )
    draw.polygon(
        [
            (242 * s, top),
            (384 * s, top + 18 * s),
            (384 * s, HEIGHT * s),
            (242 * s, HEIGHT * s),
        ],
        fill=COVER,
    )
    draw.rectangle((238 * s, top, 242 * s, HEIGHT * s), fill=PUPIL)
    draw.text((312 * s, 268 * s), "WHIMSICAL", TITLE, sans(15 * s, True), anchor="mm")
    draw.text((312 * s, 286 * s), "TALES", TITLE, sans(15 * s, True), anchor="mm")
    for hx in (104, 376):
        oval(hx, 278, 17, 26, SKIN)
    return np.asarray(image.resize((WIDTH, HEIGHT), Image.Resampling.BOX))


def shoot(rng, page, pace, noise, blink, fps):
    """Every frame of one reading, and where the eyes truly rested in each."""
    gaze = sample(read(rng, spans(page), pace), fps)
    gaze = gaze + rng.normal(0, noise, gaze.shape) * (1, 0.5)
    phase, drift = rng.uniform(0, 2 * np.pi, 2), rng.uniform(-1, 1, 2)
    frames = []
    for count, spot in enumerate(gaze):
        part = count / max(len(gaze) - 1, 1)
        shift = SWAY * np.sin(phase + (3.1, 2.3) * np.array(part) * np.pi)
        shift = shift * (1, 0.6) + drift * part * 3
        shut = 0 < count < len(gaze) - 1 and rng.random() < blink
        frames.append(webcam(spot, shift, shut))
    return np.stack(frames), gaze


class EyeRead(gym.Env):
    """Watch the whole clip, compare it with the candidate pages, then name one page."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(
        self, render_mode=None, pages=6, lines=12, pace=0.27, noise=0.018, blink=0.04
    ):
        if not 2 <= pages <= 12 or not 6 <= lines <= 16:
            raise ValueError("Use 2 to 12 candidate pages of 6 to 16 lines")
        if not 0.15 <= pace <= 0.5 or not 0 <= noise <= 0.05 or not 0 <= blink <= 0.2:
            raise ValueError(
                "Use 0.15 to 0.5 seconds a fixation, noise up to 0.05, blinks up to 0.2"
            )
        self.render_mode = render_mode
        self.pages, self.lines = pages, lines
        self.pace, self.noise, self.blink = pace, noise, blink
        self.observation_space = spaces.Sequence(
            spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8), stack=True
        )
        self.action_space = spaces.Discrete(pages)
        self.verdict = {}  # closed until reset

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.book = typeset(rng, self.pages, self.lines)
        first = int(rng.integers(2, 240))
        self.numbers = list(range(first, first + self.pages))
        self.sheets = np.stack(
            [print_page(page, n) for page, n in zip(self.book, self.numbers)]
        )
        self.read = int(rng.integers(self.pages))
        fps = self.metadata["render_fps"]
        self.video, self.gaze = shoot(
            rng, self.book[self.read], self.pace, self.noise, self.blink, fps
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
        """The last frame; after the answer, the named page beside the page read, with the gaze."""
        if self.verdict is None:
            return self.video[-1]
        picked = self.numbers.index(self.verdict["picked"])
        height = page_height(self.lines)
        board = Image.new("RGB", (WIDTH, max(HEIGHT, height + 40)), (24, 26, 28))
        draw = ImageDraw.Draw(board)
        for column, index, label in ((0, picked, "Named"), (1, self.read, "Read")):
            sheet = Image.fromarray(self.sheets[index])
            left = column * (WIDTH // 2)
            board.paste(sheet, (left, 34))
            good = index == self.read
            draw.text(
                (left + PAGE_W // 2, 17),
                f"{label}: page {self.numbers[index]}",
                (167, 219, 181) if good else (240, 180, 90),
                sans(15, True),
                anchor="mm",
            )
        for across, down in self.gaze:
            x = WIDTH // 2 + MARGIN + across * COLUMN
            y = 34 + TOP + down * self.lines * PITCH
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(214, 60, 60))
        return np.asarray(board)


def replay(seed, candidate, **settings):
    """Grade a saved answer on a fresh reading."""
    env = EyeRead(**settings)
    env.reset(seed=seed)
    return env.step(candidate)[-1]
