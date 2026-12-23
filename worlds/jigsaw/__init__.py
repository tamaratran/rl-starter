"""A jigsaw on a screen: scattered interlocking pieces, a mouse that drags, and no picture on the box.

The agent sees a screenshot of the table and answers with one drag in pixels. A piece dropped
close to where it belongs beside a neighbour clicks onto it, and joined pieces then move as one.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageChops, ImageDraw, ImageFilter

WIDTH, HEIGHT = 1280, 800
# Columns, rows and the side of one piece in pixels, for each size of puzzle.
SIZES = {24: (6, 4, 108), 60: (10, 6, 72), 144: (16, 9, 48)}
PICTURES = ("harbor", "market", "garden")
# Pictures whose pieces look alike. A seed never draws one; ask for it with `picture=`.
HARD = ("sky", "sea", "tiles")
DRAGS = 5  # drags allowed for every piece in the puzzle
REACH = 0.3  # of a piece's side: how near its place a dropped piece must be to click on
PAD = 0.4  # of a piece's side: room around a piece's square for its tabs
TAB, WOBBLE = 0.1, 0.035
TABLE = (38, 43, 51)
SMOOTH = 4  # pieces are cut this many times larger, then shrunk, for soft edges
NEAR = ((0, 1), (1, 0), (0, -1), (-1, 0))


@lru_cache
def picture(name, cols, rows, side):
    image = Image.open(Path(__file__).with_name("pictures") / f"{name}.jpg")
    image = image.convert("RGB")
    wide, high = cols * side, rows * side
    scale = max(wide / image.width, high / image.height)
    image = image.resize(
        (round(image.width * scale + 0.5), round(image.height * scale + 0.5)),
        Image.Resampling.LANCZOS,
    )
    left, top = (image.width - wide) // 2, (image.height - high) // 2
    return image.crop((left, top, left + wide, top + high))


def cubic(a, b, c, d, steps=10):
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d  # fmt: skip


def seam(rng):
    """One cut between two pieces, from (0, 0) to (1, 0), with a tab to a random side."""
    flip = 1 if rng.random() < 0.5 else -1
    a, b, c, d, e = rng.uniform(-WOBBLE, WOBBLE, 5)
    t = TAB
    points = np.array(
        [(0, 0), (0.2, a), (0.5 + b + d, -t + c), (0.5 - t + b, t + c),
         (0.5 - 2 * t + b - d, 3 * t + c), (0.5 + 2 * t + b - d, 3 * t + c),
         (0.5 + t + b, t + c), (0.5 + b + d, -t + c), (0.8, e), (1, 0)]
    )  # fmt: skip
    curve = np.vstack([cubic(*points[i : i + 4]) for i in (0, 3, 6)] + [points[9:]])
    return curve * (1, flip)


def cut(rng, cols, rows):
    """The outline of every piece, in units of one side, around its own square."""
    flat = np.array([(0.0, 0.0), (1.0, 0.0)])
    across = [[seam(rng) if 0 < r < rows else flat for _ in range(cols)] for r in range(rows + 1)]  # fmt: skip
    down = [[seam(rng) if 0 < c < cols else flat for c in range(cols + 1)] for _ in range(rows)]  # fmt: skip
    turned = lambda line: line[:, ::-1]  # a seam running down instead of across
    outlines = []
    for r in range(rows):
        for c in range(cols):
            top = across[r][c]
            right = turned(down[r][c + 1]) + (1, 0)
            bottom = (across[r + 1][c] + (0, 1))[::-1]
            left = turned(down[r][c])[::-1]
            outlines.append(np.vstack([top, right, bottom, left]))
    return outlines


def sprite(image, outline, col, row, side):
    """One piece as a picture with a see-through surround, and its shadow."""
    pad = round(PAD * side)
    box = side + 2 * pad
    big = box * SMOOTH
    shape = Image.new("L", (big, big), 0)
    points = [tuple(p) for p in (outline * side + pad) * SMOOTH]
    ImageDraw.Draw(shape).polygon(points, fill=255)
    shape = shape.resize((box, box), Image.Resampling.LANCZOS)
    rim = ImageChops.subtract(shape, shape.filter(ImageFilter.MinFilter(3)))
    left, top = col * side - pad, row * side - pad
    piece = Image.new("RGB", (box, box))
    piece.paste(image.crop((left, top, left + box, top + box)))
    piece = Image.composite(Image.new("RGB", (box, box), (16, 18, 22)), piece, rim.point(lambda v: v * 0.55))  # fmt: skip
    piece.putalpha(shape)
    shadow = Image.new("RGBA", (box, box), (0, 0, 0, 0))
    shadow.putalpha(shape.filter(ImageFilter.GaussianBlur(max(2, side // 24))).point(lambda v: v * 0.6))  # fmt: skip
    return piece, shadow, np.asarray(shape) > 127


class Jigsaw(gym.Env):
    """Each action is a drag `[from_x, from_y, to_x, to_y]`; each observation is the table."""

    metadata: ClassVar = {"render_modes": ["rgb_array"]}

    def __init__(self, pieces=24, picture=None, render_mode=None):
        if pieces not in SIZES:
            raise ValueError(f"A puzzle has {', '.join(map(str, SIZES))} pieces")
        if picture is not None and picture not in PICTURES + HARD:
            raise ValueError(f"The pictures are {', '.join(PICTURES + HARD)}")
        self.pieces, self.chosen, self.render_mode = pieces, picture, render_mode
        self.cols, self.rows, self.side = SIZES[pieces]
        self.pad = round(PAD * self.side)
        self.limit = DRAGS * pieces
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        self.action_space = spaces.MultiDiscrete([WIDTH, HEIGHT, WIDTH, HEIGHT])
        self.spots = None  # closed until reset

    def home(self, piece):
        """Where a piece sits in the finished picture, in pixels from its corner."""
        return np.array([piece % self.cols, piece // self.cols]) * self.side

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        drawn = PICTURES[int(rng.integers(len(PICTURES)))]
        self.name = self.chosen or drawn  # naming the picture leaves the cut and scatter alone
        image = picture(self.name, self.cols, self.rows, self.side)
        outlines = cut(rng, self.cols, self.rows)
        self.sprites = [
            sprite(image, outlines[i], i % self.cols, i // self.cols, self.side)
            for i in range(self.pieces)
        ]
        edge = self.pad
        room = (WIDTH - self.side - 2 * edge, HEIGHT - self.side - 2 * edge)
        while True:  # a scatter where nothing already lies in place beside a neighbour
            self.spots = edge + (rng.random((self.pieces, 2)) * room).astype(int)
            if not any(self.fits(a, b) for a, b in self.seams()):
                break
        self.group = list(range(self.pieces))
        self.order = [int(i) for i in rng.permutation(self.pieces)]  # bottom to top
        self.drags, self.event = 0, "start"
        statement = (
            f"A {self.pieces}-piece jigsaw lies scattered on a {WIDTH} by {HEIGHT} pixel "
            "screen. Drag pieces with the mouse to put the picture together. A piece dropped "
            "beside a piece it belongs next to clicks onto it, and joined pieces move "
            f"together. Pieces are never turned. You have {self.limit} drags."
        )
        return self.render(), {"statement": statement, **self.verdict()}

    def seams(self):
        for a in range(self.pieces):
            if a % self.cols < self.cols - 1:
                yield a, a + 1
            if a + self.cols < self.pieces:
                yield a, a + self.cols

    def gap(self, a, b):
        """How far piece `a` is from where it belongs relative to piece `b`."""
        return (self.spots[b] - self.home(b)) - (self.spots[a] - self.home(a))

    def fits(self, a, b):
        return bool(np.abs(self.gap(a, b)).max() <= REACH * self.side)

    def under(self, x, y):
        """The topmost piece whose shape covers a point."""
        for piece in reversed(self.order):
            px, py = np.array([x, y]) - self.spots[piece] + self.pad
            mask = self.sprites[piece][2]
            if 0 <= px < mask.shape[1] and 0 <= py < mask.shape[0] and mask[py, px]:
                return piece
        return None

    def members(self, piece):
        return [i for i in range(self.pieces) if self.group[i] == self.group[piece]]

    def keep(self, part):
        """Slide a joined part back until every piece of it is wholly on the table."""
        spots = self.spots[part]
        low = self.pad - spots.min(0)
        high = np.array([WIDTH, HEIGHT]) - self.pad - self.side - spots.max(0)
        self.spots[part] += np.clip(0, low, high)

    def drag(self, x0, y0, x1, y1):
        held = self.under(x0, y0)
        if held is None:
            return "missed"
        moved = self.members(held)
        self.spots[moved] += np.array([x1 - x0, y1 - y0])
        self.keep(moved)
        self.order = [i for i in self.order if i not in moved] + [i for i in self.order if i in moved]  # fmt: skip
        joined = False
        while True:  # one drop can close several seams, each bringing more pieces along
            inside = set(self.members(held))
            pairs = [
                (a, b) if a in inside else (b, a)
                for a, b in self.seams()
                if (a in inside) != (b in inside) and self.fits(a, b)
            ]
            if not pairs:
                break
            a, b = pairs[0]
            if not joined:  # the held pieces move onto the ones lying still
                self.spots[sorted(inside)] += self.gap(a, b)
            else:
                self.spots[self.members(b)] -= self.gap(a, b)
            keep, gone = self.group[a], self.group[b]
            self.group = [keep if g == gone else g for g in self.group]
            joined = True
        self.keep(self.members(held))  # clicking on can pull a piece past the edge
        # Larger joined parts lie lower, so a loose piece is never lost under the picture.
        size = Counter(self.group)
        self.order.sort(key=lambda i: -size[self.group[i]])
        return "joined" if joined else "moved"

    def verdict(self):
        """The score is the share of the joins made: every click takes one loose part away."""
        largest = max(Counter(self.group).values())
        parts = len(set(self.group))
        return {
            "success": parts == 1,
            "score": round((self.pieces - parts) / (self.pieces - 1), 4),
            "largest": largest,
            "parts": parts,
            "drags": self.drags,
            "event": self.event,
            "picture": self.name,
        }

    def step(self, action):
        if self.spots is None or self.drags >= self.limit or self.verdict()["success"]:
            raise RuntimeError("The puzzle is over")
        if not self.action_space.contains(np.asarray(action, dtype=np.int64)):
            raise ValueError("A drag is [from_x, from_y, to_x, to_y] in pixels on the screen")  # fmt: skip
        self.drags += 1
        self.event = self.drag(*(int(v) for v in action))
        facts = self.verdict()
        spent = self.drags >= self.limit and not facts["success"]
        reward = facts["score"] if facts["success"] or spent else 0.0
        return self.render(), reward, facts["success"], spent, facts

    def render(self):
        table = Image.new("RGB", (WIDTH, HEIGHT), TABLE)
        drop = max(2, self.side // 30)
        for piece in self.order:
            image, shadow, _ = self.sprites[piece]
            x, y = (int(v) - self.pad for v in self.spots[piece])
            table.paste(shadow, (x + drop, y + drop), shadow)
        for piece in self.order:
            image, _, _ = self.sprites[piece]
            x, y = (int(v) - self.pad for v in self.spots[piece])
            table.paste(image, (x, y), image)
        return np.asarray(table)


def replay(seed, actions, pieces=24, picture=None):
    """Regrade a saved episode from its drags."""
    env = Jigsaw(pieces, picture)
    facts = env.reset(seed=seed)[1]
    for action in actions:
        if facts["success"] or env.drags >= env.limit:
            break
        facts = env.step(action)[4]
    return {k: v for k, v in facts.items() if k != "statement"}
