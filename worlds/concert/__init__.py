"""Reach a friend on a seeded concert floor before time runs out."""

import heapq
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import COLS, HEIGHT, ROWS, WIDTH, outfits, render

DIRECTIONS = {"up": (0, -1), "right": (1, 0), "down": (0, 1), "left": (-1, 0)}
PACES = ("walk", "hurry")
MOVES = [(direction, pace) for direction in DIRECTIONS for pace in PACES]


def _shortest_time(start, goal, crowd):
    """Minimum seconds to reach goal if the crowd stood still (hurry=1s, squeeze=3s)."""
    heap = [(0, start)]
    best = {start: 0}
    while heap:
        cost, pos = heapq.heappop(heap)
        if pos == goal:
            return cost
        if cost > best.get(pos, 10**9):
            continue
        x, y = pos
        for dx, dy in DIRECTIONS.values():
            nx, ny = x + dx, y + dy
            if 0 <= nx < COLS and 0 <= ny < ROWS:
                step_cost = 3 if (nx, ny) in crowd else 1
                nc = cost + step_cost
                if nc < best.get((nx, ny), 10**9):
                    best[(nx, ny)] = nc
                    heapq.heappush(heap, (nc, (nx, ny)))
    return abs(goal[0] - start[0]) + abs(goal[1] - start[1]) + 4


class Concert(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.reason = "unstarted"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.player = (int(rng.integers(COLS)), ROWS - 1)
        self.friend = (int(rng.integers(1, COLS - 1)), int(rng.integers(1, 5)))
        # Realistic concert floor: denser near the stage, no guaranteed clear highway.
        reserved = {self.player, self.friend}
        self.crowd = set()
        for r in range(ROWS):
            density = 0.66 - 0.30 * (r / max(ROWS - 1, 1))
            for c in range(COLS):
                if (c, r) not in reserved and rng.random() < density:
                    self.crowd.add((c, r))
        self.looks, self.brief = outfits(self.player, self.friend, self.crowd)
        min_time = _shortest_time(self.player, self.friend, self.crowd)
        self.remaining = min(22, min_time + 4)
        self.reason = "walking"
        self.fallen = None
        return self.render(), self.info()

    def _shift_crowd(self, anchored):
        """Sway a subset of guests one tile into open gaps each step."""
        rng = self.np_random
        candidates = sorted(self.crowd - anchored)
        if not candidates:
            return
        n_shift = max(1, len(candidates) // 5)
        picks = rng.choice(
            len(candidates), size=min(n_shift, len(candidates)), replace=False
        )
        dirs = list(DIRECTIONS.values())
        for idx in sorted(picks):
            gx, gy = candidates[int(idx)]
            if (gx, gy) not in self.crowd:
                continue
            order = rng.permutation(len(dirs))
            for d in order:
                dx, dy = dirs[int(d)]
                nx, ny = gx + dx, gy + dy
                nxt = (nx, ny)
                if (
                    0 <= nx < COLS
                    and 0 <= ny < ROWS
                    and nxt != self.player
                    and nxt != self.friend
                    and nxt not in self.crowd
                ):
                    self.crowd.remove((gx, gy))
                    self.crowd.add(nxt)
                    self._carry((gx, gy), nxt)
                    break

    def _carry(self, old, new):
        """People keep their clothes when they move."""
        if old in self.looks:
            self.looks[new] = self.looks.pop(old)

    def info(self):
        return {
            "reason": self.reason,
            "remaining": self.remaining,
            "score": int(self.reason == "met friend"),
        }

    def step(self, action):
        if self.reason != "walking":
            raise RuntimeError("Start a new concert before moving")
        if not self.action_space.contains(action):
            raise ValueError("Unknown concert move")
        direction, pace = MOVES[action]
        dx, dy = DIRECTIONS[direction]
        target = self.player[0] + dx, self.player[1] + dy
        occupied = target in self.crowd
        cost = 1 if pace == "hurry" else 2 + int(occupied)
        swapped = set()
        if cost > self.remaining:
            self.reason = "out of time"
            self.remaining = 0
        else:
            self.remaining -= cost
            if 0 <= target[0] < COLS and 0 <= target[1] < ROWS:
                if occupied and pace == "hurry":
                    self.reason = "knockdown"
                    self.fallen = target
                elif occupied:
                    self.crowd.remove(target)
                    self.crowd.add(self.player)
                    swapped.add(self.player)
                    self._carry(target, self.player)
                if self.reason == "walking":
                    self.player = target
            if self.player == self.friend:
                self.reason = "met friend"
            elif self.reason == "walking" and not self.remaining:
                self.reason = "out of time"
            elif self.reason == "walking":
                self._shift_crowd(swapped)
        terminated = self.reason != "walking"
        reward = float(self.reason == "met friend") if terminated else -0.02 * cost
        if terminated and self.reason != "met friend":
            reward = -1.0
        return self.render(), reward, terminated, False, self.info()

    def render(self):
        return render(
            self.player,
            self.friend,
            self.crowd,
            self.remaining,
            self.reason,
            self.looks,
            self.brief,
            self.fallen,
        )


def replay(seed, actions):
    """Replay just the starting seed and actions to obtain the authoritative verdict."""
    env = Concert()
    draw, env.render = env.render, lambda: None  # only the last frame is shown
    _, info = env.reset(seed=seed)
    for action in actions:
        *_, info = env.step(action)
    return draw(), info
