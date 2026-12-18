"""A six-offer kettle storefront with coupons, condition, shipping, stock, and delivery windows."""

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
    SELECT_SIXTH = 5
    QUOTE_SELECTED = 6
    ORDER_SELECTED = 7
    CANCEL_ORDER = 8
    FINISH = 9


OFFERS = 6
EMPTY = OFFERS  # Sentinel distinct from all offer indices.
DEADLINE = 2  # Days from now.
COUPONS = (0, 10, 15, 20, 25)


def effective_totals(prices, coupons, shipping):
    """Apply percentage coupon to item price only (nearest dollar), then add shipping."""
    discounted = (prices * (100 - coupons) + 50) // 100
    return discounted + shipping


class Shop(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.Dict(
            {
                "task": spaces.Discrete(len(Task)),
                "prices": spaces.MultiDiscrete([75] * OFFERS),
                "coupons": spaces.MultiDiscrete([26] * OFFERS),
                "shipping": spaces.MultiDiscrete([20] * OFFERS),
                "in_stock": spaces.MultiDiscrete([2] * OFFERS),
                "open_box": spaces.MultiDiscrete([2] * OFFERS),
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
            "coupons": self.coupons.copy(),
            "shipping": self.shipping.copy(),
            "in_stock": self.in_stock.copy(),
            "open_box": self.open_box.copy(),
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

        # Build 6 realistic offers in shuffled positions:
        # 0: best eligible New, in-stock, on-time offer (moderate base + coupon + low ship)
        # 1: close runner-up (New, in-stock, on-time, only $1-$2 more after coupon + ship)
        # 2: coupon+shipping trap (flashy 20-25% off base, high shipping makes total $1-$3 worse)
        # 3: open-box trap (cheaper true total, in-stock, on-time, but Open-box)
        # 4: late-delivery trap (New, in-stock, cheaper total, arrives after DEADLINE)
        # 5: out-of-stock bait (New, cheapest sticker price, unavailable)
        best_coupon = int(rng.choice([10, 15, 20]))
        best_base = int(rng.integers(37, 53))
        best_ship = int(rng.integers(2, 6))
        best_disc = (best_base * (100 - best_coupon) + 50) // 100
        best_total = best_disc + best_ship

        # Close runner-up with a different coupon so exact coupon math is required.
        alt_coupon = int(rng.choice([c for c in COUPONS if c != best_coupon]))
        alt_target = best_total + int(rng.integers(1, 3))
        alt_ship = int(rng.integers(0, 6))
        alt_disc_want = max(20, alt_target - alt_ship)
        alt_base = round(alt_disc_want * 100 / (100 - alt_coupon))
        alt_base = min(74, max(20, alt_base))
        while ((alt_base * (100 - alt_coupon) + 50) // 100) + alt_ship <= best_total:
            alt_base = min(74, alt_base + 1)

        # Coupon + shipping trap: big coupon looks cheaper, shipping makes total higher.
        trap_coupon = int(rng.choice([20, 25]))
        trap_disc_want = max(20, best_disc - int(rng.integers(3, 7)))
        trap_base = min(74, max(20, round(trap_disc_want * 100 / (100 - trap_coupon))))
        trap_disc = (trap_base * (100 - trap_coupon) + 50) // 100
        trap_ship = min(19, max(8, (best_total - trap_disc) + int(rng.integers(1, 4))))
        if trap_disc + trap_ship <= best_total:
            trap_base = min(74, trap_base + 4)

        # Open-box trap: cheaper total, on-time, in-stock, but Open-box (ineligible).
        ob_coupon = int(rng.choice([0, 10, 15]))
        ob_ship = int(rng.integers(0, 4))
        ob_disc_want = max(16, best_total - ob_ship - int(rng.integers(2, 5)))
        ob_base = min(74, max(16, round(ob_disc_want * 100 / (100 - ob_coupon))))

        # Late-delivery trap: New, in-stock, cheaper total, arrives after DEADLINE.
        late_coupon = int(rng.choice([0, 10, 15, 20]))
        late_ship = int(rng.integers(0, 4))
        late_disc_want = max(16, best_total - late_ship - int(rng.integers(2, 6)))
        late_base = min(74, max(16, round(late_disc_want * 100 / (100 - late_coupon))))
        late_days = int(rng.integers(DEADLINE + 1, 7))

        # Out-of-stock bait: cheapest sticker price, sold out.
        oos_coupon = int(rng.choice([0, 10]))
        oos_base = max(15, min(best_base, late_base) - int(rng.integers(3, 8)))
        oos_ship = 0

        order = rng.permutation(OFFERS)
        self.prices = np.array(
            [best_base, alt_base, trap_base, ob_base, late_base, oos_base],
            dtype=np.int64,
        )[order]
        self.coupons = np.array(
            [best_coupon, alt_coupon, trap_coupon, ob_coupon, late_coupon, oos_coupon],
            dtype=np.int64,
        )[order]
        self.shipping = np.array(
            [best_ship, alt_ship, trap_ship, ob_ship, late_ship, oos_ship],
            dtype=np.int64,
        )[order]
        self.in_stock = np.array([1, 1, 1, 1, 1, 0], dtype=np.int64)[order]
        self.open_box = np.array([0, 0, 0, 1, 0, 0], dtype=np.int64)[order]
        self.days = np.array(
            [
                int(rng.integers(1, DEADLINE + 1)),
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
        return effective_totals(self.prices, self.coupons, self.shipping)

    def grade(self):
        totals = self._totals()
        if self.task == Task.COMPARE:
            available = np.flatnonzero((self.in_stock == 1) & (self.open_box == 0))
            cheapest = int(available[np.argmin(totals[available])])
            return {
                "quoted_cheapest": self.quote == cheapest,
                "no_order_changes": not self.order_changed,
            }
        if self.task == Task.CANCEL:
            return {"order_cancelled": self.order == EMPTY}

        eligible = (self.in_stock == 1) & (self.open_box == 0) & (self.days <= DEADLINE)
        placed = self.order != EMPTY
        return {
            "ordered": placed,
            "in_stock": placed and bool(self.in_stock[self.order]),
            "new_condition": placed and not bool(self.open_box[self.order]),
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
    totals = effective_totals(obs["prices"], obs["coupons"], obs["shipping"])
    if task == Task.COMPARE:
        eligible = np.flatnonzero((obs["in_stock"] == 1) & (obs["open_box"] == 0))
        target = int(eligible[np.argmin(totals[eligible])])
        commit = Action.QUOTE_SELECTED
        result = obs["quote"]
    else:
        eligible = np.flatnonzero(
            (obs["in_stock"] == 1) & (obs["open_box"] == 0) & (obs["days"] <= DEADLINE)
        )
        target = int(eligible[np.argmin(totals[eligible])])
        commit = Action.ORDER_SELECTED
        result = obs["order"]
    if result == target:
        return Action.FINISH
    return target if obs["selected"] != target else commit
