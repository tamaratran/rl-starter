"""Pack your own things from a cluttered hotel room and leave the hotel's behind."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import COLORS, HEIGHT, KINDS, ROOM, SLOTS, VIEWS, WIDTH, bounds, cell, draw

MOVES = ("look left", "look right", "take", "check out")
LIMIT = 60
SPACE = 14  # things the suitcase holds
OWN, TWINS, FITTINGS = 10, 12, 11
HOTEL = ("mug", "notepad", "remote", "kettle", "hair dryer", "slippers", "bathrobe")
BROUGHT = tuple(kind for kind in KINDS if kind not in HOTEL)


def name(item):
    """How a guest would describe a thing: 'a striped red towel'."""
    weave = ""
    if KINDS[item["kind"]][3]:
        weave = "striped " if item["striped"] else "plain "
    pair = "pair of " if item["kind"] in ("shoes", "sunglasses", "headphones") else ""
    words = f"{pair}{weave}{item['color']} {item['kind']}"
    return f"{'an' if words[0] in 'aeiou' else 'a'} {words}"


def furnish(rng):
    """What is in the room: the guest's things, look-alikes that are not theirs, fittings."""
    colors = list(COLORS)

    def make(kind, own, color=None, striped=None):
        if color is None:
            color = str(rng.choice(colors))
        if striped is None:
            striped = bool(KINDS[kind][3] and rng.random() < 0.5)
        return {"kind": kind, "color": color, "striped": striped, "own": own}

    items = [make(str(kind), True) for kind in rng.choice(BROUGHT, OWN, replace=False)]
    for mine in [items[i] for i in rng.choice(OWN, TWINS, replace=True)]:
        # A twin differs from the guest's thing in colour alone, or in stripes alone.
        if KINDS[mine["kind"]][3] and rng.random() < 0.5:
            twin = make(mine["kind"], False, mine["color"], not mine["striped"])
        else:
            other = str(rng.choice([c for c in colors if c != mine["color"]]))
            twin = make(mine["kind"], False, other, mine["striped"])
        items.append(twin)
    items += [make(str(kind), False) for kind in rng.choice(HOTEL, FITTINGS)]
    return items


def place(rng, items):
    """Give every thing its own spot on some wall, or None when they do not fit."""
    free = [(view, *slot) for view in VIEWS for slot in SLOTS[view]]
    for item in items:
        fits = [s for s in free if s[3] == KINDS[item["kind"]][2]]
        if not fits:
            return None
        view, x, y, _ = fits[int(rng.integers(len(fits)))]
        free.remove((view, x, y, KINDS[item["kind"]][2]))
        item.update(view=view, x=x, y=y, packed=0)
        if bounds(item)[1] < 4:
            return None
    return items


class HotelRoom(gym.Env):
    """Look round the four walls of a hotel room and click what to pack.

    The observation is a 960x640 picture: the wall you face, and your open suitcase along
    the bottom. An action is (move, x, y): look left, look right, take the thing at (x, y)
    or put it back if it is in the suitcase, or check out. You win by checking out with
    every thing you brought and nothing else.
    """

    MOVES = MOVES
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.MultiDiscrete([len(MOVES), WIDTH, HEIGHT])
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        while True:
            items = furnish(rng)
            looks = [name(item) for item in items]
            # Nothing else in the room may look exactly like something the guest brought.
            if all(looks.count(name(item)) == 1 for item in items if item["own"]):
                order = [items[i] for i in rng.permutation(len(items))]
                if place(rng, order):
                    break
        self.items = order
        self.view = int(rng.integers(len(VIEWS)))
        self.moves, self.reason = 0, "packing"
        return self.render(), self.info()

    def brief(self):
        own = sorted(name(item) for item in self.items if item["own"])
        return (
            f"You brought: {', '.join(own)}. Everything else in the room is not yours."
        )

    def info(self):
        return {
            "reason": self.reason,
            "brief": self.brief(),
            "wall": VIEWS[self.view],
            "moves_left": LIMIT - self.moves,
            "success": self.reason == "packed everything",
        }

    def state(self):
        return {"view": VIEWS[self.view], "items": self.items}

    def click(self, x, y):
        """Take the thing under the click, or put a packed thing back in its place."""
        packed = [item for item in self.items if item["packed"]]
        if y >= ROOM:
            near = [i for i in packed if abs(cell(i["packed"]) - x) < 30]
            if near and ROOM + 26 <= y <= ROOM + 98:
                min(near, key=lambda i: abs(cell(i["packed"]) - x))["packed"] = 0
            return
        thing = self.under(x, y)
        spots = set(range(1, SPACE + 1)) - {item["packed"] for item in packed}
        if thing and spots:
            thing["packed"] = min(spots)

    def under(self, x, y, wall=None):
        """The thing drawn on top at a point of the wall, else the nearest within 8."""
        near, on = [], []
        wall = wall or VIEWS[self.view]
        here = [i for i in self.items if i["view"] == wall and not i["packed"]]
        for item in sorted(here, key=lambda i: (KINDS[i["kind"]][2] != "h", i["y"])):
            left, top, right, base = bounds(item)
            if left <= x <= right and top <= y <= base:
                on.append(item)
            if left - 8 <= x <= right + 8 and top - 8 <= y <= base + 8:
                near.append(
                    (abs((left + right) / 2 - x) + abs((top + base) / 2 - y), item)
                )
        if on:
            return on[-1]
        return min(near, key=lambda pair: pair[0])[1] if near else None

    def step(self, action):
        if self.reason != "packing":
            raise RuntimeError("Reset the room before acting again")
        if not self.action_space.contains(np.asarray(action, dtype=np.int64)):
            raise ValueError(f"Send (move, x, y) with move 0 to {len(MOVES) - 1}")
        move, x, y = (int(part) for part in action)
        self.moves += 1
        if MOVES[move] == "take":
            self.click(x, y)
        elif MOVES[move] == "check out":
            self.reason = self.grade()
        else:
            turn = -1 if MOVES[move] == "look left" else 1
            self.view = (self.view + turn) % len(VIEWS)
        if self.reason == "packing" and self.moves >= LIMIT:
            self.reason = "never checked out"
        done = self.reason != "packing"
        info = self.info()
        return self.render(), float(info["success"]), done, False, info

    def grade(self):
        if any(item["packed"] and not item["own"] for item in self.items):
            return "took something that is not yours"
        if any(item["own"] and not item["packed"] for item in self.items):
            return "left something behind"
        return "packed everything"

    def render(self):
        return np.asarray(draw(self.state()))


def solve(env):
    """The reference guest, who knows what is theirs: walk the walls once and pack it."""
    actions = []
    for turn in range(len(VIEWS)):
        wall = VIEWS[(env.view + turn) % len(VIEWS)]
        for item in env.items:
            if item["own"] and item["view"] == wall:
                left, top, right, base = bounds(item)
                order = (4, 3, 5, 2, 6, 1, 7)
                points = (
                    (
                        round(left + (right - left) * i / 8),
                        round(top + (base - top) * j / 8),
                    )
                    for j in order
                    for i in order
                )
                actions.append(
                    (2, *next(p for p in points if env.under(*p, wall) is item))
                )
        actions.append((1, 0, 0))
    return [*actions[:-1], (3, 0, 0)]


def replay(seed, actions):
    """Regrade a saved stay from its seed and moves (numbers or names) alone."""
    env = HotelRoom()
    frame, info = env.reset(seed=seed)
    for move, x, y in actions:
        if env.reason != "packing":
            break
        if isinstance(move, str):
            move = MOVES.index(move)
        frame, _, _, _, info = env.step((move, x, y))
    return frame, info
