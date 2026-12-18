"""A five-offer kettle storefront with shipping fees, stock status, and delivery windows."""

from enum import IntEnum

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Task(IntEnum):
    COMPARE = 0
    BUY = 1
    CANCEL = 2


class Action(IntEnum):
    SELECT_FIRST = 0
    SELECT_SECOND = 1
    SELECT_THIRD = 2
    SELECT_FOURTH = 3
    SELECT_FIFTH = 4
    QUOTE_SELECTED = 5
    ORDER_SELECTED = 6
    CANCEL_ORDER = 7
    FINISH = 8


OFFERS = 5
EMPTY = OFFERS  # Sentinel distinct from all offer indices.
DEADLINE = 2  # Days from now.


class Shop(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.Dict(
            {
                "task": spaces.Discrete(len(Task)),
                "prices": spaces.MultiDiscrete([60] * OFFERS),
                "shipping": spaces.MultiDiscrete([20] * OFFERS),
                "in_stock": spaces.MultiDiscrete([2] * OFFERS),
                "days": spaces.MultiDiscrete([7] * OFFERS),
                "selected": spaces.Discrete(OFFERS + 1),
                "order": spaces.Discrete(OFFERS + 1),
                "quote": spaces.Discrete(OFFERS + 1),
                "order_changed": spaces.Discrete(2),
            }
        )
        self.finished = True

    def observe(self):
        return {
            "task": int(self.task),
            "prices": self.prices.copy(),
            "shipping": self.shipping.copy(),
            "in_stock": self.in_stock.copy(),
            "days": self.days.copy(),
            "selected": self.selected,
            "order": self.order,
            "quote": self.quote,
            "order_changed": int(self.order_changed),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        task_id = (options or {}).get("task")
        if task_id is None:
            task_id = rng.integers(len(Task))
        self.task = Task(task_id)

        # Build 5 realistic offers in shuffled positions:
        # 0: best eligible on-time in-stock offer (moderate base, low/free shipping)
        # 1: second valid on-time in-stock offer (higher total)
        # 2: shipping-fee trap (lower base price, high shipping makes total worse)
        # 3: late-delivery trap (cheaper total, but arrives after DEADLINE)
        # 4: out-of-stock bait (cheapest sticker price, unavailable)
        best_base = int(rng.integers(28, 38))
        best_ship = int(rng.integers(0, 4))
        best_total = best_base + best_ship

        alt_base = best_total + int(rng.integers(3, 12))
        alt_ship = int(rng.integers(0, 6))

        trap_base = max(18, best_base - int(rng.integers(4, 9)))
        trap_ship = min(19, (best_total - trap_base) + int(rng.integers(3, 8)))

        late_base = max(18, best_total - int(rng.integers(4, 10)))
        late_ship = int(rng.integers(0, 3))
        late_days = int(rng.integers(DEADLINE + 1, 7))

        oos_base = max(15, late_base - int(rng.integers(2, 6)))
        oos_ship = 0

        order = rng.permutation(OFFERS)
        self.prices = np.array(
            [best_base, alt_base, trap_base, late_base, oos_base], dtype=np.int64
        )[order]
        self.shipping = np.array(
            [best_ship, alt_ship, trap_ship, late_ship, oos_ship], dtype=np.int64
        )[order]
        self.in_stock = np.array([1, 1, 1, 1, 0], dtype=np.int64)[order]
        self.days = np.array(
            [
                int(rng.integers(1, DEADLINE + 1)),
                int(rng.integers(1, DEADLINE + 1)),
                int(rng.integers(1, DEADLINE + 1)),
                late_days,
                1,
            ],
            dtype=np.int64,
        )[order]

        self.selected = self.quote = self.order = EMPTY
        if self.task == Task.CANCEL:
            in_stock_idx = np.flatnonzero(self.in_stock == 1)
            self.order = int(rng.choice(in_stock_idx))
        self.order_changed = False
        self.finished = False
        return self.observe(), {}

    def _totals(self):
        return self.prices + self.shipping

    def grade(self):
        totals = self._totals()
        if self.task == Task.COMPARE:
            available = np.flatnonzero(self.in_stock == 1)
            cheapest = int(available[np.argmin(totals[available])])
            return {
                "quoted_cheapest": self.quote == cheapest,
                "no_order_changes": not self.order_changed,
            }
        if self.task == Task.CANCEL:
            return {"order_cancelled": self.order == EMPTY}

        eligible = (self.in_stock == 1) & (self.days <= DEADLINE)
        placed = self.order != EMPTY
        return {
            "ordered": placed,
            "in_stock": placed and bool(self.in_stock[self.order]),
            "on_time": placed and bool(self.days[self.order] <= DEADLINE),
            "best_eligible_price": placed
            and int(totals[self.order]) == int(totals[eligible].min()),
        }

    def step(self, action):
        if self.finished:
            raise RuntimeError("Reset the shop before acting")
        action = Action(action)
        if action < OFFERS:
            self.selected = int(action)
        elif action == Action.QUOTE_SELECTED:
            self.quote = self.selected
        elif (
            action == Action.ORDER_SELECTED
            and self.selected != EMPTY
            and self.order == EMPTY
        ):
            self.order = self.selected
            self.order_changed = True
        elif action == Action.CANCEL_ORDER and self.order != EMPTY:
            self.order = EMPTY
            self.order_changed = True

        self.finished = action == Action.FINISH
        objectives = self.grade() if self.finished else {}
        reward = float(self.finished and all(objectives.values()))
        return self.observe(), reward, self.finished, False, {"objectives": objectives}


def shop_policy(obs):
    """A hand-written reference player with access only to the observation."""
    task = Task(obs["task"])
    if task == Task.CANCEL:
        return Action.FINISH if obs["order"] == EMPTY else Action.CANCEL_ORDER
    totals = obs["prices"] + obs["shipping"]
    if task == Task.COMPARE:
        eligible = np.flatnonzero(obs["in_stock"] == 1)
        target = int(eligible[np.argmin(totals[eligible])])
        commit = Action.QUOTE_SELECTED
        result = obs["quote"]
    else:
        eligible = np.flatnonzero((obs["in_stock"] == 1) & (obs["days"] <= DEADLINE))
        target = int(eligible[np.argmin(totals[eligible])])
        commit = Action.ORDER_SELECTED
        result = obs["order"]
    if result == target:
        return Action.FINISH
    return target if obs["selected"] != target else commit
