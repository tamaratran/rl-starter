"""A tethered spacewalk seen through the helmet: repair a panel and get back to the airlock."""

import math
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import AIRLOCK, HEIGHT, STATIONS, WIDTH, axes, draw, hidden

MOVES = (
    "coast",
    "turn left",
    "turn right",
    "look up",
    "look down",
    "thrust forward",
    "thrust back",
    "thrust left",
    "thrust right",
    "thrust up",
    "thrust down",
    "repair",
    "latch",
)
PUSHES = {
    5: (1, 0, 0),
    6: (-1, 0, 0),
    7: (0, -1, 0),
    8: (0, 1, 0),
    9: (0, 0, 1),
    10: (0, 0, -1),
}
OXYGEN = 200
BEAT, SLICES = 2.0, 20
PULSE = 0.2
YAW, PITCH, NOD = math.radians(30), math.radians(15), 5
BODY, REACH, GENTLE, CRASH = 0.5, 2.2, 0.3, 0.6
TETHER = 30.0
# Sixteen panels on twice the truss, three of them failed, and the air and tether to reach them.
LARGE = {"station": "large", "faults": 3, "oxygen": 500, "tether": 45.0}


class Spacewalk3D(gym.Env):
    MOVES = MOVES
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(
        self, render_mode=None, station="small", faults=1, oxygen=OXYGEN, tether=TETHER
    ):
        super().__init__()
        self.render_mode = render_mode
        self.station, self.faults, self.air, self.tether = (
            station,
            faults,
            oxygen,
            tether,
        )
        self.boxes, self.sites = STATIONS[station]
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.repaired = False
        if self.faults == 1:
            self.broken = [int(rng.integers(len(self.sites)))]
        else:
            self.broken = sorted(
                int(k) for k in rng.choice(len(self.sites), self.faults, replace=False)
            )
        self.site = self.broken[0]
        point, out = AIRLOCK
        self.at = np.array(point, dtype=float) + 1.5 * np.array(out)
        self.turn = int(rng.integers(-2, 3))
        self.nod = 0
        side = rng.uniform(0.04, 0.1) * rng.choice((-1, 1))
        self.speed = np.array((side, 0.0, rng.uniform(-0.05, 0.05)))
        self.oxygen = self.air
        self.repaired = False
        self.reason = "on the walk"
        return self.render(), self.info()

    @property
    def yaw(self):
        return math.pi / 2 + self.turn * YAW

    @property
    def pitch(self):
        return self.nod * PITCH

    @property
    def broken(self):
        """The failed panels still to repair; with one fault, it is `site` until repaired."""
        if self.faults == 1:
            return [] if getattr(self, "repaired", False) else [self.site]
        return self._broken

    @broken.setter
    def broken(self, sites):
        if self.faults > 1:
            self._broken = list(sites)
        elif sites:
            self.site = sites[0]

    def info(self):
        return {
            "reason": self.reason,
            "oxygen": self.oxygen,
            "repaired": self.repaired,
            "success": self.reason == "back inside",
        }

    def state(self):
        return {
            "at": self.at,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "site": self.site,
            "repaired": self.repaired,
            "oxygen": self.oxygen / self.air,
            "speed": float(np.hypot.reduce(self.speed)),
            "tether": (
                float(np.hypot.reduce(self.at - np.array(AIRLOCK[0]))),
                self.tether,
            ),
        } | (
            {
                "station": self.station,
                "faults": tuple(self.broken),
                "notice": f"{len(self.broken)} FAULTS LEFT"
                if self.broken
                else "ALL REPAIRED",
            }
            if (self.station, self.faults) != ("small", 1)
            else {}
        )

    def render(self):
        return np.asarray(draw(self.state()))

    def near(self, place):
        """Close to a panel or the hatch with nothing between, and slow."""
        point, out = (np.array(v, dtype=float) for v in place)
        gap = self.at - point
        close = np.hypot.reduce(gap) < REACH and not hidden(
            self.at, point + 0.1 * out, self.boxes
        )
        return bool(close and np.hypot.reduce(self.speed) < GENTLE)

    def drift(self):
        """Coast for one beat: bump or crash into the station, stop at the tether's end."""
        anchor = np.array(AIRLOCK[0], dtype=float)
        for _ in range(SLICES):
            self.at = self.at + self.speed * BEAT / SLICES
            for low, high, _ in self.boxes:
                gap = self.at - np.clip(self.at, low, high)
                reach = float(np.hypot.reduce(gap))
                if reach >= BODY:
                    continue
                if reach < 1e-9:
                    return "hit the station"
                out = gap / reach
                into = float(self.speed @ out)
                if into < 0 and np.hypot.reduce(self.speed) > CRASH:
                    return "hit the station"
                self.at = self.at + out * (BODY - reach)
                if into < 0:
                    self.speed = self.speed - into * out
            line = self.at - anchor
            taut = float(np.hypot.reduce(line))
            if taut > self.tether:
                out = line / taut
                self.at = anchor + out * self.tether
                self.speed = self.speed - max(0.0, float(self.speed @ out)) * out
        return "on the walk"

    def step(self, action):
        if self.reason != "on the walk":
            raise RuntimeError("Reset before moving again")
        if not self.action_space.contains(action):
            raise ValueError(f"Send a move from 0 to {len(MOVES) - 1}")
        move = MOVES[int(action)]
        if move == "turn left":
            self.turn += 1
        elif move == "turn right":
            self.turn -= 1
        elif move == "look up":
            self.nod = min(NOD, self.nod + 1)
        elif move == "look down":
            self.nod = max(-NOD, self.nod - 1)
        elif int(action) in PUSHES:
            ahead, right, up = axes(self.yaw, self.pitch)
            a, b, c = PUSHES[int(action)]
            self.speed = self.speed + PULSE * (a * ahead + b * right + c * up)
        elif move == "repair":
            left = [k for k in self.broken if not self.near(self.sites[k])]
            self.broken, self.repaired = left, not left
        if move == "latch" and self.repaired and self.near(AIRLOCK):
            self.reason = "back inside"
        else:
            self.reason = self.drift()
            self.oxygen -= 1
            if self.reason == "on the walk" and self.oxygen == 0:
                self.reason = "ran out of oxygen"
        done = self.reason != "on the walk"
        return (
            self.render(),
            float(self.reason == "back inside"),
            done,
            False,
            self.info(),
        )


def solve(env):
    """The reference astronaut, who knows where the panel is: up, across, down, and back."""
    sim = Spacewalk3D(
        station=env.station, faults=env.faults, oxygen=env.air, tether=env.tether
    )
    sim.reset()
    for key in ("site", "turn", "nod", "oxygen", "repaired"):
        setattr(sim, key, getattr(env, key))
    sim.broken = list(env.broken)
    sim.at, sim.speed = env.at.copy(), env.speed.copy()
    sim.render = lambda: None
    actions = []

    def act(name):
        if sim.reason != "on the walk":
            return
        actions.append(MOVES.index(name))
        sim.step(actions[-1])

    def face(point):
        want = math.atan2(point[1] - sim.at[1], point[0] - sim.at[0])
        turns = round((want - sim.yaw + math.pi) % (2 * math.pi) / YAW - math.pi / YAW)
        for _ in range(abs(turns)):
            act("turn left" if turns > 0 else "turn right")
        flat = math.hypot(point[0] - sim.at[0], point[1] - sim.at[1])
        nods = round(math.atan2(point[2] - sim.at[2], flat) / PITCH) - sim.nod
        nods = max(-NOD, min(NOD, sim.nod + nods)) - sim.nod
        for _ in range(abs(nods)):
            act("look up" if nods > 0 else "look down")

    def fly(point, slack):
        point = np.array(point, dtype=float)
        while sim.reason == "on the walk":
            off = point - sim.at
            far = float(np.hypot.reduce(off))
            if far < slack and np.hypot.reduce(sim.speed) < GENTLE - 0.08:
                return
            want = off * min(0.2, 0.5 / max(far, 1e-9)) - sim.speed
            pulls = [float(want @ axis) for axis in axes(sim.yaw, sim.pitch)]
            k = int(np.argmax(np.abs(pulls)))
            names = (("thrust forward", "thrust back"), ("thrust right", "thrust left"))
            names = (*names, ("thrust up", "thrust down"))
            act(names[k][pulls[k] < 0] if abs(pulls[k]) > PULSE / 2 else "coast")

    def trip(start, end, job):
        (a, an), (b, bn) = start, end
        a, an, b, bn = (np.array(v, dtype=float) for v in (a, an, b, bn))
        high = 7.0
        stops = [
            a + 3 * an,
            (*(a + 3 * an)[:2], high),
            (*(b + 3 * bn)[:2], high),
            b + 3 * bn,
        ]
        for stop in stops:
            face(b)
            fly(stop, 1.0)
        face(b)
        fly(b + 1.0 * bn, 1.0)
        if sim.reason == "on the walk":
            act(job)

    here = AIRLOCK
    while sim.broken and sim.reason == "on the walk":  # the nearest failed panel next
        nearest = min(
            sim.broken, key=lambda k: math.dist(sim.sites[k][0], np.asarray(sim.at))
        )
        trip(here, sim.sites[nearest], "repair")
        here = sim.sites[nearest]
    trip(here, AIRLOCK, "latch")
    return actions


def replay(seed, actions, **size):
    """Regrade a saved walk from its seed and moves (numbers or names) alone."""
    env = Spacewalk3D(**size)
    frame, info = env.reset(seed=seed)
    for move in actions:
        if env.reason != "on the walk":
            break
        frame, _, _, _, info = env.step(
            MOVES.index(move) if isinstance(move, str) else move
        )
    return frame, info
