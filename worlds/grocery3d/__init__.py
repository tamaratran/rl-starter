"""Pick a checkout lane from the shop floor: read the signs, size up the queues."""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import HEIGHT, WIDTH, draw

LANES = 8
LIMIT = 24  # sidesteps before the lane you are in is the lane you get
MOVES = ("left", "right", "join")
# Seconds a cashier needs for what one shopper has brought.
LOADS = {"basket": 45, "half trolley": 100, "full trolley": 200}
TILLS = 4  # self-checkout machines fed by its one queue
ITEMS = (6, 14, 30)
SIGNS = {
    "cashier": ("CASHIER", ""),
    "express": ("EXPRESS", "10 ITEMS OR FEWER"),
    "card": ("CASHIER", "CARD ONLY"),
    "cash": ("CASHIER", "CASH ONLY"),
    "self": ("SELF CHECKOUT", "CARD ONLY"),
    "closed": ("CLOSED", ""),
}
KINDS = ("cashier", "cashier", "cashier", "express", "card", "cash", "self", "closed")
SKIN = ("#f1c9a5", "#e0ac83", "#c68b5e", "#a56a43", "#7a4a2c", "#f6d7bd")
HAIR = ("#1d1a18", "#3a2a1c", "#6b4a2a", "#b98b4a", "#d9c07a", "#8d2f23", "#9a9a9a")
TOPS = (
    "#d8443c",
    "#f08a24",
    "#3fa860",
    "#2aa6a0",
    "#3b6fd6",
    "#8a55c8",
    "#e9e6df",
    "#34343c",
    "#8b8d94",
    "#c9a227",
)


def takes(kind, items, payment):
    """Whether a lane with that sign serves this shopper."""
    return {
        "cashier": True,
        "express": items <= 10,
        "card": payment == "card",
        "cash": payment == "cash",
        "self": payment == "card",
        "closed": False,
    }[kind]


def wait(kind, queue):
    """Seconds until the till is free for you."""
    total = sum(LOADS[shopper["load"]] for shopper in queue)
    return total / TILLS if kind == "self" else float(total)


def shoppers(rng, kind):
    if kind == "closed":
        return []
    count = int(rng.integers(2, 6) if kind == "self" else rng.integers(1, 6))
    odds = (1, 0, 0) if kind == "express" else (0.25, 0.4, 0.35)
    if kind == "self":
        odds = (0.5, 0.4, 0.1)
    return [
        {
            "load": str(rng.choice(list(LOADS), p=odds)),
            "height": float(np.clip(rng.normal(1.7, 0.08), 1.5, 1.95)),
            "skin": SKIN[rng.integers(len(SKIN))],
            "hair": HAIR[rng.integers(len(HAIR))],
            "top": TOPS[rng.integers(len(TOPS))],
            "legs": ("#23242e", "#2f3a55", "#4a4038")[rng.integers(3)],
            "goods": int(rng.integers(1 << 30)),
        }
        for _ in range(count)
    ]


class Grocery3D(gym.Env):
    """Stand behind the checkouts, sidestep along them, and join one lane.

    The observation is what you see from where you stand: eight lanes, each with a hanging
    sign and a queue of shoppers with baskets and trolleys. ``info["shopper"]`` says what
    you are buying and how you pay. Actions: 0 steps one lane left, 1 one lane right,
    2 joins the lane in front of you. You win by joining the lane that serves you soonest.
    """

    MOVES = MOVES
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        while True:
            self.items = int(rng.choice(ITEMS))
            self.payment = str(rng.choice(["cash", "card"]))
            kinds = [KINDS[i] for i in rng.permutation(LANES)]
            self.lanes = [
                {"kind": kind, "queue": shoppers(rng, kind)} for kind in kinds
            ]
            waits = self.waits()
            mine = sorted(w for w in waits if w is not None)
            others = [
                wait(lane["kind"], lane["queue"])
                for lane, w in zip(self.lanes, waits)
                if w is None and lane["kind"] != "closed"
            ]
            # One clear answer, and a quicker lane that will not take you.
            if mine[0] <= 0.8 * mine[1] and others and min(others) < mine[0]:
                break
        self.at = int(rng.integers(LANES))
        self.moves, self.joined, self.reason = 0, None, "choosing"
        return self.render(), self.info()

    def waits(self):
        """Seconds to wait in each lane, or None where you cannot be served."""
        return [
            wait(lane["kind"], lane["queue"])
            if takes(lane["kind"], self.items, self.payment)
            else None
            for lane in self.lanes
        ]

    def info(self):
        coins = "cash" if self.payment == "cash" else "a card"
        return {
            "reason": self.reason,
            "shopper": f"{self.items} items, paying with {coins}",
            "moves_left": LIMIT - self.moves,
            "joined": self.joined,
            "success": self.reason == "fastest lane",
        }

    def state(self):
        return {
            "x": float(self.at),
            "lanes": self.lanes,
            "note": f"You: {self.info()['shopper']}",
        }

    def step(self, action):
        if self.reason != "choosing":
            raise RuntimeError("Start a new shop before moving")
        if not self.action_space.contains(action):
            raise ValueError("Use 0 (left), 1 (right) or 2 (join)")
        move = MOVES[int(action)]
        self.moves += 1
        if move == "left":
            self.at = max(self.at - 1, 0)
        elif move == "right":
            self.at = min(self.at + 1, LANES - 1)
        if move == "join" or self.moves >= LIMIT:
            waits = self.waits()
            self.joined = self.at + 1
            if self.lanes[self.at]["kind"] == "closed":
                self.reason = "lane closed"
            elif waits[self.at] is None:
                self.reason = "lane will not serve you"
            elif waits[self.at] > min(w for w in waits if w is not None):
                self.reason = "slower lane"
            else:
                self.reason = "fastest lane"
        done = self.reason != "choosing"
        return self.render(), float(self.info()["success"]), done, False, self.info()

    def render(self):
        return np.asarray(draw(self.state()))


def solve(env):
    """The reference shopper, who knows every wait: walk to the best lane and join."""
    waits = env.waits()
    best = min((w, i) for i, w in enumerate(waits) if w is not None)[1]
    side = 1 if best > env.at else 0
    return [side] * abs(best - env.at) + [2]


def replay(seed, actions):
    """Regrade a saved shop from its seed and moves (numbers or names) alone."""
    env = Grocery3D()
    frame, info = env.reset(seed=seed)
    for action in actions:
        if isinstance(action, str):
            action = MOVES.index(action)
        frame, _, _, _, info = env.step(action)
    return frame, info
