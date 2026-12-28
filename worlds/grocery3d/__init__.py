"""Pick a checkout lane from the shop floor: read the signs, size up the queues."""

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from .people import LOADS, TILLS, arrange, lane_wait
from .people import wait as wait
from .scene import HEIGHT, WIDTH, draw

REAL_CLIPS = ("peak",)
REAL_RULES = (
    "The clip shows real checkout lines at a busy store from behind the queues. "
    "Two checkout lanes are visible side by side, separated by the white display rack "
    "in the middle: lane 1 is on the left and lane 2 is on the right. "
    "Watch the clip and pick the lane number (1 for left, 2 for right) whose initial "
    "queue of shoppers finishes checking out first."
)


@lru_cache
def load_real(name):
    if name not in REAL_CLIPS:
        raise ValueError(f"Unknown real grocery clip: {name!r}")
    folder = Path(__file__).with_name("real")
    catalog = json.loads((folder / "clips.json").read_text(encoding="utf-8"))
    info = catalog["clips"][name]
    strip = Image.open(folder / f"{name}.jpg").convert("RGB")
    w, h, cols = info["width"], info["height"], info["cols"]

    def tile(idx):
        return np.asarray(
            strip.crop(
                (
                    (idx % cols) * w,
                    (idx // cols) * h,
                    (idx % cols + 1) * w,
                    (idx // cols + 1) * h,
                )
            )
        )

    n_obs, n_rev = info["obs_frames"], info["reveal_frames"]
    obs = np.stack([tile(i) for i in range(n_obs)])
    reveal = np.stack([tile(n_obs + i) for i in range(n_rev)])
    return obs, reveal, info


LANES = 8
LIMIT = 24  # sidesteps before the lane you are in is the lane you get
MOVES = ("left", "right", "join")
LARGE = {"lanes": 16, "limit": 48}  # twice the row: two of every kind of lane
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

    The observation is what you see from where you stand: one lane at a time, with a
    sign and a queue of shoppers with baskets and trolleys. ``info["shopper"]`` says what
    you are buying and how you pay. Actions: 0 steps one lane left, 1 one lane right,
    2 joins the lane in front of you. You win by joining the lane that serves you soonest.
    """

    MOVES = MOVES
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(
        self, render_mode=None, clip=None, lanes=LANES, limit=LIMIT, classic=False
    ):
        super().__init__()
        if lanes < 1 or lanes % len(KINDS):
            raise ValueError(f"Use a multiple of {len(KINDS)} lanes")
        self.render_mode = render_mode
        self.count, self.limit = lanes, limit
        self.classic = classic
        self.clip = clip
        if clip is not None:
            obs, _, meta = load_real(clip)
            self.action_space = spaces.Discrete(int(meta["lanes"]))
            self.observation_space = spaces.Box(0, 255, obs.shape, dtype=np.uint8)
        else:
            self.action_space = spaces.Discrete(len(MOVES))
            self.observation_space = spaces.Box(
                0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8
            )
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.clip is not None:
            obs, reveal, meta = load_real(self.clip)
            self.video = obs.copy()
            self._reveal = reveal.copy()
            self._meta = meta
            self.winner = int(meta["winner"])
            self.moves, self.joined, self.reason = 0, None, "choosing"
            return self.video, self.info()
        rng = self.np_random
        showcase = seed == 0 and self.count == LANES and not self.classic
        if not self.classic:
            # Each six-seed block covers all three loads with both payment methods.
            ticket = seed if seed is not None else int(rng.integers(6))
            self.items = ITEMS[(ticket + 1) % len(ITEMS)]
            self.payment = ("card", "cash")[ticket % 2]
        # Custom rows beyond the benchmark sizes reuse non-winning scenes.
        count = self.count if self.classic else min(self.count, LARGE["lanes"])
        for _ in range(5000):
            if self.classic:
                self.items = int(rng.choice(ITEMS))
                self.payment = str(rng.choice(["cash", "card"]))
            kinds = [KINDS[i % len(KINDS)] for i in rng.permutation(count)]
            if self.classic:
                self.lanes = [
                    {"kind": kind, "queue": shoppers(rng, kind)} for kind in kinds
                ]
            else:
                self.lanes = arrange(rng, kinds, showcase, busy=bool(rng.integers(2)))
            waits = self.waits()
            mine = sorted(w for w in waits if w is not None)
            others = [
                lane_wait(lane)
                for lane, w in zip(self.lanes, waits)
                if w is None and lane["kind"] != "closed"
            ]
            # One clear answer, and a quicker lane that will not take you.
            if mine[0] <= 0.8 * mine[1] and others and min(others) < mine[0]:
                if not self.classic:
                    # A shopper who looks only at loads must miss the best lane.
                    plain = [
                        sum(LOADS[p["load"]] for p in lane["queue"])
                        / (TILLS if lane["kind"] == "self" else 1)
                        if w is not None
                        else float("inf")
                        for lane, w in zip(self.lanes, waits)
                    ]
                    if plain[waits.index(mine[0])] <= min(plain):
                        continue
                if count < self.count:
                    # Sixteen lanes give at least two of each kind. Reusing the
                    # slower one preserves the gap and avoids duplicating the winner.
                    slower = {
                        lane["kind"]: lane
                        for lane, seconds in zip(self.lanes, waits)
                        if seconds != mine[0]
                    }
                    self.lanes.extend(
                        slower[KINDS[i % len(KINDS)]] for i in range(count, self.count)
                    )
                    rng.shuffle(self.lanes)
                self.lanes = [deepcopy(lane) for lane in self.lanes]
                break
        else:
            raise RuntimeError("Could not deal a shop with a clear fastest lane")
        self.at = 4 if showcase else int(rng.integers(self.count))
        self.moves, self.joined, self.reason = 0, None, "choosing"
        return self.render(), self.info()

    def waits(self):
        """Seconds to wait in each lane, or None where you cannot be served."""
        return [
            lane_wait(lane) if takes(lane["kind"], self.items, self.payment) else None
            for lane in self.lanes
        ]

    def info(self):
        if self.clip is not None:
            return {
                "statement": REAL_RULES,
                "lanes": int(self._meta["lanes"]),
                "frames": len(self.video),
                "fps": int(self._meta["obs_fps"]),
                "reason": self.reason,
                "moves_left": 0 if self.moves else 1,
                "joined": self.joined,
                "success": self.reason == "fastest lane",
            }
        coins = "cash" if self.payment == "cash" else "a card"
        return {
            "reason": self.reason,
            "shopper": f"{self.items} items, paying with {coins}",
            "moves_left": self.limit - self.moves,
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
        if self.clip is not None:
            if not self.action_space.contains(action):
                raise ValueError(f"Use 0..{self.action_space.n - 1}")
            self.moves = 1
            self.joined = int(action) + 1
            self.reason = (
                "fastest lane" if int(action) == self.winner else "slower lane"
            )
            info = self.info()
            return self.video.copy(), float(info["success"]), True, False, info
        if not self.action_space.contains(action):
            raise ValueError("Use 0 (left), 1 (right) or 2 (join)")
        move = MOVES[int(action)]
        self.moves += 1
        if move == "left":
            self.at = max(self.at - 1, 0)
        elif move == "right":
            self.at = min(self.at + 1, self.count - 1)
        if move == "join" or self.moves >= self.limit:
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
        if self.clip is not None:
            if self.reason == "choosing":
                return self.video[-1].copy()
            return self._reveal[-1].copy()
        return np.asarray(draw(self.state()))


def solve(env):
    """The reference shopper, who knows every wait: walk to the best lane and join."""
    waits = env.waits()
    best = min((w, i) for i, w in enumerate(waits) if w is not None)[1]
    side = 1 if best > env.at else 0
    return [side] * abs(best - env.at) + [2]


def replay(seed, actions, **size):
    """Regrade a saved shop from its seed and moves (numbers or names) alone."""
    env = Grocery3D(**size)
    frame, info = env.reset(seed=seed)
    for action in actions:
        if isinstance(action, str):
            action = MOVES.index(action)
        frame, _, _, _, info = env.step(action)
    return frame, info
