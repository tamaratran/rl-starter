"""Pack your own things from a cluttered hotel room and leave the hotel's behind."""

import copy
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import (
    COLORS,
    HEIGHT,
    KINDS,
    ROOM,
    SLOTS,
    VIEWS,
    WIDTH,
    base,
    bounds,
    cell,
    depth,
    draw,
    pitch,
    seen,
)

MOVES = ("look left", "look right", "take", "check out")
LIMIT = 60
SPACE = 14  # things the suitcase holds
OWN, TWINS, FITTINGS = 10, 12, 11
# A suite of two rooms: twice the walls, the things, the suitcase and the moves.
LARGE = {"rooms": 2, "own": 20, "twins": 24, "fittings": 22, "space": 24, "limit": 120}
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


def furnish(
    rng, own=OWN, twins=TWINS, fittings=FITTINGS, brought=BROUGHT, fixtures=HOTEL
):
    """What is in the room: the guest's things, look-alikes that are not theirs, fittings."""
    colors = list(COLORS)

    def make(kind, own, color=None, striped=None):
        if color is None:
            color = str(rng.choice(colors))
        if striped is None:
            striped = bool(KINDS[kind][3] and rng.random() < 0.5)
        return {"kind": kind, "color": color, "striped": striped, "own": own}

    if own <= len(brought):
        kinds = rng.choice(brought, own, replace=False)
    else:  # more things than kinds: every kind once, then some again in another colour
        kinds = [*rng.permutation(brought), *rng.choice(brought, own - len(brought))]
    items = [make(str(kind), True) for kind in kinds]
    for mine in [items[i] for i in rng.choice(own, twins, replace=True)]:
        # A twin differs from the guest's thing in colour alone, or in stripes alone.
        if KINDS[mine["kind"]][3] and rng.random() < 0.5:
            twin = make(mine["kind"], False, mine["color"], not mine["striped"])
        else:
            other = str(rng.choice([c for c in colors if c != mine["color"]]))
            twin = make(mine["kind"], False, other, mine["striped"])
        items.append(twin)
    items += [make(str(kind), False) for kind in rng.choice(fixtures, fittings)]
    return items


def place(rng, items, views=VIEWS):
    """Give every thing its own spot on some wall, or None when they do not fit."""
    free = [(view, *slot) for view in views for slot in SLOTS[base(view)]]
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

    The observation is a 960x640 picture: the 3D room seen facing one wall, and your open suitcase along
    the bottom. An action is (move, x, y): look left, look right, take the thing at (x, y)
    or put it back if it is in the suitcase, or check out. You win by checking out with
    every thing you brought and nothing else.
    """

    MOVES = MOVES
    WALLS, BROUGHT, FIXTURES = VIEWS, BROUGHT, HOTEL
    WORLD, BAG = "hotelroom", "Suitcase"  # the walk-through scene, and what you pack into
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(
        self,
        render_mode=None,
        rooms=1,
        own=OWN,
        twins=TWINS,
        fittings=FITTINGS,
        space=SPACE,
        limit=LIMIT,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.views = self.WALLS + tuple(
            f"{v} {n}" for n in range(2, rooms + 1) for v in self.WALLS
        )
        self.stock, self.space, self.limit = (own, twins, fittings), space, limit
        self.action_space = spaces.MultiDiscrete([len(MOVES), WIDTH, HEIGHT])
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        while True:
            items = furnish(rng, *self.stock, self.BROUGHT, self.FIXTURES)
            looks = [name(item) for item in items]
            # Nothing else in the room may look exactly like something the guest brought.
            if all(looks.count(name(item)) == 1 for item in items if item["own"]):
                order = [items[i] for i in rng.permutation(len(items))]
                if place(rng, order, self.views):
                    break
        self.items = order
        self.view = int(rng.integers(len(self.views)))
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
            "wall": self.views[self.view],
            "moves_left": self.limit - self.moves,
            "success": self.reason == "packed everything",
        }

    def state(self):
        return {
            "view": self.views[self.view],
            "items": self.items,
            "views": self.views,
            "space": self.space,
            "world": self.WORLD,
            "bag": self.BAG,
        }

    def click(self, x, y):
        """Take the thing under the click, or put a packed thing back in its place."""
        packed = [item for item in self.items if item["packed"]]
        if y >= ROOM:

            def gap(item):
                return abs(cell(item["packed"], self.space) - x)

            near = [i for i in packed if gap(i) < pitch(self.space) / 2]
            if near and ROOM + 26 <= y <= ROOM + 98:
                min(near, key=gap)["packed"] = 0
            return
        thing = self.under(x, y)
        spots = set(range(1, self.space + 1)) - {item["packed"] for item in packed}
        if thing and spots:
            thing["packed"] = min(spots)

    def under(self, x, y, wall=None):
        """The thing that shows at a point of the wall, else the nearest one whose outline
        covers the point, else the one showing closest within 8."""
        wall = wall or self.views[self.view]
        shown = seen(self.state(), wall)[:ROOM]
        if 0 <= y < ROOM and shown[y, x] >= 0:
            return self.items[shown[y, x]]
        here = [i for i in self.items if i["view"] == wall and not i["packed"]]
        on = [
            item
            for item in here
            if bounds(item)[0] <= x <= bounds(item)[2]
            and bounds(item)[1] <= y <= bounds(item)[3]
        ]
        if on:
            return min(on, key=depth)
        rows, columns = np.nonzero(shown >= 0)
        if not len(rows):
            return None
        gap = np.hypot(rows - y, columns - x)
        best = int(gap.argmin())
        return self.items[shown[rows[best], columns[best]]] if gap[best] <= 8 else None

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
            self.view = (self.view + turn) % len(self.views)
        if self.reason == "packing" and self.moves >= self.limit:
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
    """The reference guest, who knows what is theirs: walk the walls once and pack it.

    A thing hidden behind the hotel's is reached by lifting what covers it into the
    suitcase and putting that back afterwards.
    """
    room = copy.deepcopy(env)
    actions = []

    def take(x, y):
        actions.append((2, int(x), int(y)))
        room.click(int(x), int(y))

    def point(item, wall):
        """The pixel of a thing deepest inside what shows of it, or None if it is hidden."""
        mine = seen(room.state(), wall)[:ROOM] == room.items.index(item)
        if not mine.any():
            return None
        inside = mine.copy()
        while True:
            core = inside[1:-1, 1:-1] & inside[:-2, 1:-1] & inside[2:, 1:-1]
            core = core & inside[1:-1, :-2] & inside[1:-1, 2:]
            if not core.any():
                break
            inside = np.pad(core, 1)
        rows, columns = np.nonzero(inside)
        return columns[len(rows) // 2], rows[len(rows) // 2]

    def cover(item, wall):
        """Something that hides part of a thing's outline."""
        left, top, right, base = (round(v) for v in bounds(item))
        patch = seen(room.state(), wall)[
            max(top, 0) : min(base, ROOM), max(left, 0) : right
        ]
        return room.items[int(patch[patch >= 0][0])]

    views = env.views
    for turn in range(len(views)):
        wall = views[(env.view + turn) % len(views)]
        for item in room.items:
            if not (item["own"] and item["view"] == wall) or item["packed"]:
                continue
            lifted = []
            while (spot := point(item, wall)) is None:
                lifted.append(cover(item, wall))
                take(*point(lifted[-1], wall))
            take(*spot)
            for thing in reversed(lifted):
                if not thing["own"]:
                    take(cell(thing["packed"], room.space), ROOM + 64)
        actions.append((1, 0, 0))
        room.view = (room.view + 1) % len(views)
    return [*actions[:-1], (3, 0, 0)]


def replay(seed, actions, **size):
    """Regrade a saved stay from its seed and moves (numbers or names) alone."""
    env = HotelRoom(**size)
    frame, info = env.reset(seed=seed)
    for move, x, y in actions:
        if env.reason != "packing":
            break
        if isinstance(move, str):
            move = MOVES.index(move)
        frame, _, _, _, info = env.step((move, x, y))
    return frame, info
