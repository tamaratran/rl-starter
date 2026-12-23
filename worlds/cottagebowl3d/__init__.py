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
    SPOTS,
    THINGS,
    VIEWS,
    WALL_OF,
    WARM,
    WIDTH,
    area,
    draw,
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

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.MultiDiscrete([len(MOVES), WIDTH, HEIGHT])
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.recipes = [
            RECIPES[int(i)] for i in rng.choice(len(RECIPES), 2, replace=False)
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
        self.mats = [{"layers": [], "whey": False}, {"layers": [], "whey": False}]
        self.board, self.hand, self.pan = None, None, None
        self.heat, self.pan_temp = 0, COLD
        self.view = int(rng.integers(len(VIEWS)))
        # where the cook stands on the 3x3 floor, as the stove wall would count it:
        # steps right of the middle and steps towards that wall
        self.place = [int(rng.integers(-1, 2)), int(rng.integers(-1, 2))]
        self.moves, self.reason = 0, "cooking"
        return self.render(), self.info()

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
            "within_reach": self.stood()[1] == 1,
            "moves_left": LIMIT - self.moves,
            "success": self.reason == "both bowls right",
        }

    def stood(self):
        """Steps right of the middle of the wall faced, and steps towards it."""
        return turned(*self.place, -self.view)

    def state(self):
        right, forward = self.stood()
        return {
            "view": VIEWS[self.view],
            "eye": (right * PACE, (1 - forward) * PACE),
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
        if forward < 1:  # too far from the wall to touch anything on it
            return None
        names = (
            list(self.slots)
            if wall == "shelves"
            else [n for n in SPOTS if WALL_OF[n] == wall]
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
        elif name == "knob":
            x0, _, x1, _ = area("knob", right=self.stood()[0] * PACE)
            turn = -1 if x < (x0 + x1) / 2 else 1
            self.heat = min(max(self.heat + turn, 0), 3)
        elif name == "pan":
            if hand is None and self.pan:
                self.hand, self.pan = self.pan, None
            elif hand and not bowl and self.pan is None:
                self.pan, self.hand = hand, None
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
        goal = TARGET[self.heat]
        if self.pan_temp < goal:
            self.pan_temp = min(goal, self.pan_temp + HEATING)
        else:
            self.pan_temp = max(goal, self.pan_temp - COOLING)
        if self.pan:
            self.pan["temp"] = self.pan_temp
            self.pan["done"] += 2 if self.pan_temp >= 120 else int(self.pan_temp >= 60)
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
                min(max(self.place[0] + right, -1), 1),
                min(max(self.place[1] + forward, -1), 1),
            ]
        elif MOVES[move] != "wait":
            turn = -1 if MOVES[move] == "turn left" else 1
            self.view = (self.view + turn) % len(VIEWS)
        if self.reason == "cooking":
            self.tick()
            if self.moves >= LIMIT:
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
        faults = [f"bowl {k + 1} {self.fault(k)}" for k in (0, 1) if self.fault(k)]
        return "; ".join(faults) or "both bowls right"

    def render(self):
        return np.asarray(draw(self.state()).convert("RGB"))


def solve(env):
    """The reference cook, who knows the ticket and which tub is watery."""
    room = copy.deepcopy(env)
    actions = []

    def act(move, x=0, y=0):
        actions.append((MOVES.index(move), int(x), int(y)))
        room.step(actions[-1])

    def face(wall):
        """Walk to the middle of a wall: back off, turn, and step up to it."""
        if VIEWS[room.view] != wall:
            while room.stood()[1] > 0:
                act("step back")
        gap = (VIEWS.index(wall) - room.view) % len(VIEWS)
        for _ in range(min(gap, 4 - gap)):
            act("turn right" if gap <= 2 else "turn left")
        while room.stood()[0]:
            act("step left" if room.stood()[0] > 0 else "step right")
        while room.stood()[1] < 1:
            act("step forward")

    def use(name, side=0):
        if name in room.slots:
            face("shelves")
        else:
            face(WALL_OF[name])
        x0, y0, x1, y1 = area(name, room.slots)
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
        level = 1 if look == "golden" else 2
        for _ in range(level):
            use("knob", 1)
        while room.pan["done"] < WANTED[look][0] - (level - 1):
            act("wait")
        for _ in range(level - 1):  # off the scalding flame before it is lifted
            use("knob", -1)
        use("pan")
        use("knob", -1)
        use(mat)
        use(fresh)
        use("board")
        use("board")
        use("board")
        use(mat)
        use(finish)
        use(mat)
    use("bell")
    return actions


def replay(seed, actions):
    """Regrade a saved shift from its seed and moves (numbers or names) alone."""
    env = CottageBowl3D()
    frame, info = env.reset(seed=seed)
    for move, x, y in actions:
        if env.reason != "cooking":
            break
        if isinstance(move, str):
            move = MOVES.index(move)
        frame, _, _, _, info = env.step((move, x, y))
    return frame, info
