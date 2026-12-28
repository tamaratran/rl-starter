"""Cook two hot-and-cold cottage cheese bowls in a 3D kitchen you walk round and act in."""

import copy
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import (
    HEIGHT,
    PACE,
    ROOM,
    SCALDING,
    THINGS,
    VIEWS,
    WALL_OF,
    WARM,
    WIDTH,
    area,
    draw,
    fixed,
    stage,
    turned,
)

MOVES = (
    "turn left",
    "turn right",
    "step forward",
    "step back",
    "step left",
    "step right",
    "use",
    "wait",
)
STEPS = {
    "step forward": (0, 1),
    "step back": (0, -1),
    "step left": (-1, 0),
    "step right": (1, 0),
}
LIMIT = 200
# A kitchen five steps across with a second pan and knob, and a ticket of four bowls.
LARGE = {"floor": 5, "bowls": 4, "pans": 2, "limit": 400}
COLD = 22
TARGET = (
    COLD,
    70,
    100,
    140,
)  # where the pan settles with the knob off, low, medium, high
HEATING, COOLING, IN_HAND = 25, 15, 5  # degrees gained or lost per move
WANTED = {"golden": (4, 5), "brown": (6, 8)}
RECIPES = (
    ("creamy cottage cheese", "egg", "golden", "avocado", "chili crisp"),
    ("lean cottage cheese", "peaches", "golden", "blueberries", "hot honey"),
    (
        "creamy cottage cheese",
        "cherry tomatoes",
        "brown",
        "chives",
        "everything seasoning",
    ),
    ("lean cottage cheese", "bacon", "brown", "cucumber", "toasted walnuts"),
    ("creamy cottage cheese", "mushrooms", "brown", "avocado", "toasted walnuts"),
)


def some(kind):
    """A portion of something, as it comes off the shelf."""
    return {"kind": kind, "done": 0, "chopped": False, "temp": COLD}


class CottageBowl3D(gym.Env):
    """Stand in a kitchen, look round its four walls and click what to pick up or use.

    The observation is a 960x640 picture: the 3D kitchen seen facing one wall, and what
    is in your hand along the bottom. An action is (move, x, y): look left, look right,
    use the thing at (x, y), or wait. Every move takes the same time, and the pan keeps
    heating or cooling while you do something else. You win by ringing the bell with
    both bowls on their mats made as the ticket asks.
    """

    MOVES = MOVES
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(
        self, render_mode=None, floor=3, bowls=2, pans=1, limit=LIMIT, walkthrough=False
    ):
        super().__init__()
        self.render_mode = render_mode
        if walkthrough and (floor, bowls, pans) != (3, 2, 1):
            raise ValueError(
                "The walk-through uses the three-step kitchen with two bowls and one pan"
            )
        self.walkthrough = walkthrough
        self.floor, self.bowls, self.limit = floor, bowls, limit
        self.far = (floor - 1) // 2  # steps from the middle of the floor to a wall
        self.spots = fixed(floor)
        self.foods, self.heats, self.temps = [None] * pans, [0] * pans, [COLD] * pans
        self.won = "both bowls right" if bowls == 2 else "all bowls right"
        self.action_space = spaces.MultiDiscrete([len(MOVES), WIDTH, HEIGHT])
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.recipes = [
            RECIPES[int(i)] for i in rng.choice(len(RECIPES), self.bowls, replace=False)
        ]
        bases = sorted({recipe[0] for recipe in self.recipes})
        self.watery = {
            kind: bool(rng.integers(2)) for kind in THINGS if THINGS[kind][0] == "base"
        }
        if not any(self.watery[kind] for kind in bases):
            self.watery[bases[int(rng.integers(len(bases)))]] = True
        order = rng.permutation(len(THINGS))
        self.slots = {
            kind: (int(k) % 5, int(k) // 5)
            for kind, k in zip(THINGS, order, strict=True)
        }
        self.mats = [{"layers": [], "whey": False} for _ in range(self.bowls)]
        self.board, self.hand = None, None
        pans = len(self.foods)
        self.foods, self.heats, self.temps = [None] * pans, [0] * pans, [COLD] * pans
        self.view = int(rng.integers(len(VIEWS)))
        # where the cook stands on the floor, as the stove wall would count it:
        # steps right of the middle and steps towards that wall
        far = self.far
        self.place = [
            int(rng.integers(-far, far + 1)),
            int(rng.integers(-far, far + 1)),
        ]
        self.moves, self.reason = 0, "cooking"
        return self.render(), self.info()

    @property
    def pan(self):
        return self.foods[0]

    @pan.setter
    def pan(self, food):
        self.foods[0] = food

    @property
    def heat(self):
        return self.heats[0]

    @heat.setter
    def heat(self, level):
        self.heats[0] = level

    @property
    def pan_temp(self):
        return self.temps[0]

    @pan_temp.setter
    def pan_temp(self, temp):
        self.temps[0] = temp

    def brief(self):
        lines = []
        for k, (base, cooked, look, fresh, finish) in enumerate(self.recipes):
            lines.append(
                f"Bowl {k + 1}: {base}, then {cooked} cooked {look}, then chopped "
                f"{fresh}, then {finish}."
            )
        return " ".join(lines)

    def info(self):
        return {
            "reason": self.reason,
            "brief": self.brief(),
            "wall": VIEWS[self.view],
            "within_reach": self.stood()[1] == self.far,
            "moves_left": self.limit - self.moves,
            "success": self.reason == self.won,
        }

    def stood(self):
        """Steps right of the middle of the wall faced, and steps towards it."""
        return turned(*self.place, -self.view)

    def state(self):
        right, forward = self.stood()
        size = {}
        if self.floor != 3 or len(self.foods) > 1:
            size = {
                "floor": self.floor,
                "pans": [
                    {"food": food, "heat": heat, "temp": temp}
                    for food, heat, temp in zip(
                        self.foods, self.heats, self.temps, strict=True
                    )
                ],
            }
        return size | {
            "view": VIEWS[self.view],
            "eye": (right * PACE, (self.far - forward) * PACE),
            "slots": self.slots,
            "mats": self.mats,
            "board": self.board,
            "hand": self.hand,
            "pan": self.pan,
            "heat": self.heat,
            "pan_temp": self.pan_temp,
        }

    def under(self, x, y):
        """What a click on the wall you face lands on, the smallest thing first."""
        wall = VIEWS[self.view]
        right, forward = self.stood()
        if forward < self.far:  # too far from the wall to touch anything on it
            return None
        names = (
            list(self.slots)
            if wall == "shelves"
            else [n for n in self.spots if WALL_OF[n] == wall]
        )
        hits = []
        for name in names:
            x0, y0, x1, y1 = area(name, self.slots, right * PACE)
            if x0 <= x <= x1 and y0 <= y <= y1 and y < ROOM:
                hits.append(((x1 - x0) * (y1 - y0), name))
        return min(hits)[1] if hits else None

    def use(self, x, y):
        name = self.under(x, y)
        hand = self.hand
        bowl = hand is not None and "layers" in hand
        if name is None:
            return
        if name in self.slots:
            if hand is None:
                self.hand = some(name)
        elif name.startswith("knob"):
            k = int(name[5:] or 1) - 1
            x0, _, x1, _ = area(name, right=self.stood()[0] * PACE)
            turn = -1 if x < (x0 + x1) / 2 else 1
            self.heats[k] = min(max(self.heats[k] + turn, 0), 3)
        elif name.startswith("pan"):
            k = int(name[4:] or 1) - 1
            if hand is None and self.foods[k]:
                self.hand, self.foods[k] = self.foods[k], None
            elif hand and not bowl and self.foods[k] is None:
                self.foods[k], self.hand = hand, None
        elif name == "sink":
            if bowl:
                hand["whey"] = False
        elif name == "bin":
            if bowl:
                hand["layers"], hand["whey"] = [], False
            else:
                self.hand = None
        elif name == "board":
            if hand is None and self.board:
                if self.board["chopped"]:
                    self.hand, self.board = self.board, None
                else:
                    self.board["chopped"] = True
            elif hand and not bowl and self.board is None:
                self.board, self.hand = hand, None
        elif name.startswith("mat"):
            k = int(name[-1]) - 1
            on = self.mats[k]
            if hand is None:
                self.hand, self.mats[k] = on, None
            elif bowl:
                if on is None:
                    self.mats[k], self.hand = hand, None
            elif on is not None and len(on["layers"]) < 6:
                on["layers"].append(hand)
                if THINGS[hand["kind"]][0] == "base" and self.watery[hand["kind"]]:
                    on["whey"] = True
                self.hand = None
        elif name == "bell":
            self.reason = self.grade()

    def tick(self):
        """Time passes: the pan moves toward its flame, food in it cooks, food off it cools."""
        for k, food in enumerate(self.foods):
            goal = TARGET[self.heats[k]]
            if self.temps[k] < goal:
                self.temps[k] = min(goal, self.temps[k] + HEATING)
            else:
                self.temps[k] = max(goal, self.temps[k] - COOLING)
            if food:
                food["temp"] = self.temps[k]
                food["done"] += 2 if self.temps[k] >= 120 else int(self.temps[k] >= 60)
        for loose in (self.hand, self.board):
            if loose and "layers" not in loose:
                loose["temp"] = max(COLD, loose["temp"] - IN_HAND)

    def step(self, action):
        if self.reason != "cooking":
            raise RuntimeError("Reset the kitchen before acting again")
        if not self.action_space.contains(np.asarray(action, dtype=np.int64)):
            raise ValueError(f"Send (move, x, y) with move 0 to {len(MOVES) - 1}")
        move, x, y = (int(part) for part in action)
        self.moves += 1
        if MOVES[move] == "use":
            self.use(x, y)
        elif MOVES[move] in STEPS:
            right, forward = turned(*STEPS[MOVES[move]], self.view)
            self.place = [
                min(max(self.place[0] + right, -self.far), self.far),
                min(max(self.place[1] + forward, -self.far), self.far),
            ]
        elif MOVES[move] != "wait":
            turn = -1 if MOVES[move] == "turn left" else 1
            self.view = (self.view + turn) % len(VIEWS)
        if self.reason == "cooking":
            self.tick()
            if self.moves >= self.limit:
                self.reason = "never rang the bell"
        done = self.reason != "cooking"
        info = self.info()
        return self.render(), float(info["success"]), done, False, info

    def fault(self, k):
        """What is wrong with the bowl on a mat, or None."""
        base, cooked, look, fresh, finish = self.recipes[k]
        on = self.mats[k]
        if on is None:
            return "is not on its mat"
        layers = on["layers"]
        if [layer["kind"] for layer in layers] != [base, cooked, fresh, finish]:
            return "has the wrong things or the wrong order"
        if on["whey"]:
            return "was not drained"
        low, high = WANTED[look]
        if not low <= layers[1]["done"] <= high:
            return f"has {cooked} cooked {stage(layers[1]['done'])}, not {look}"
        if layers[1]["temp"] >= SCALDING:
            return "curdled under a scalding topping"
        if layers[1]["temp"] < WARM:
            return f"got its {cooked} cold"
        if not layers[2]["chopped"] or layers[1]["chopped"]:
            return "was chopped wrongly"
        if any(layer["done"] for k, layer in enumerate(layers) if k != 1):
            return "has something cooked that should be raw"
        return None

    def grade(self):
        faults = [
            f"bowl {k + 1} {self.fault(k)}" for k in range(self.bowls) if self.fault(k)
        ]
        return "; ".join(faults) or self.won

    def render(self):
        if self.walkthrough:
            from . import walk

            return np.asarray(walk.draw(self.state()))
        return np.asarray(draw(self.state()).convert("RGB"))


def solve(env):
    """The reference cook, who knows the ticket and which tub is watery."""
    room = copy.deepcopy(env)
    room.render = lambda: None  # the reference cook needs no pictures
    actions = []
    far = room.far > 1  # a long walk to the mats: carry the food off a hotter flame

    def act(move, x=0, y=0):
        actions.append((MOVES.index(move), int(x), int(y)))
        room.step(actions[-1])

    def face(wall, along=0):
        """Walk to a place along a wall: back off, turn, and step up to it."""
        if VIEWS[room.view] != wall:
            while room.stood()[1] > 0:
                act("step back")
        gap = (VIEWS.index(wall) - room.view) % len(VIEWS)
        for _ in range(min(gap, 4 - gap)):
            act("turn right" if gap <= 2 else "turn left")
        while room.stood()[0] != along:
            act("step left" if room.stood()[0] > along else "step right")
        while room.stood()[1] < room.far:
            act("step forward")

    def use(name, side=0):
        along = 0
        if name in room.slots:
            face("shelves")
        else:  # stand in front of a thing that is far along a longer wall
            x = room.spots[name][0]
            along = min(round(x / PACE), room.far) if abs(x) > 300 else 0
            face(WALL_OF[name], along)
        x0, y0, x1, y1 = area(name, room.slots, along * PACE)
        act("use", (x0 + x1) / 2 + side * 12, (y0 + y1) / 2)

    for k, (base, cooked, look, fresh, finish) in enumerate(room.recipes):
        mat = f"mat {k + 1}"
        use(base)
        use(mat)
        if room.watery[base]:
            use(mat)
            use("sink")
            use(mat)
        use(cooked)
        use("pan")
        level = 2 if far or look == "brown" else 1
        for _ in range(level):
            use("knob", 1)
        while room.pan["done"] < WANTED[look][0] - (0 if far else level - 1):
            act("wait")
        for _ in range(
            0 if far else level - 1
        ):  # off the scalding flame before lifting
            use("knob", -1)
        use("pan")
        if not far:
            use("knob", -1)
        use(mat)
        for _ in range(level if far else 0):  # it cooled to warm on the way over
            use("knob", -1)
        use(fresh)
        use("board")
        use("board")
        use("board")
        use(mat)
        use(finish)
        use(mat)
    use("bell")
    return actions


def replay(seed, actions, **size):
    """Regrade a saved shift from its seed and moves (numbers or names) alone."""
    env = CottageBowl3D(**size)
    frame, info = env.reset(seed=seed)
    for move, x, y in actions:
        if env.reason != "cooking":
            break
        if isinstance(move, str):
            move = MOVES.index(move)
        frame, _, _, _, info = env.step((move, x, y))
    return frame, info
