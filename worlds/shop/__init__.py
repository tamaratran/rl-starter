"""A two-offer kettle shop. Task and offer indices are part of the observation."""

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
    QUOTE_SELECTED = 2
    ORDER_SELECTED = 3
    CANCEL_ORDER = 4
    FINISH = 5


EMPTY = 2  # Sentinel distinct from both offer indices.
DEADLINE = 2  # Days from now.


class Shop(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.Dict({
            "task": spaces.Discrete(len(Task)),
            "prices": spaces.MultiDiscrete([51, 51]),
            "days": spaces.MultiDiscrete([5, 5]),
            "selected": spaces.Discrete(3),
            "order": spaces.Discrete(3),
            "quote": spaces.Discrete(3),
            "order_changed": spaces.Discrete(2),
        })
        self.finished = True

    def observe(self):
        return {
            "task": int(self.task),
            "prices": self.prices.copy(),
            "days": self.days.copy(),
            "selected": self.selected,
            "order": self.order,
            "quote": self.quote,
            "order_changed": int(self.order_changed),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        task_id = (options or {}).get("task")
        if task_id is None:
            task_id = self.np_random.integers(len(Task))
        self.task = Task(task_id)
        # Sometimes both meet the deadline. The cheaper offer can be on either side.
        order = self.np_random.permutation(2)
        self.prices = np.array([self.np_random.integers(20, 31),
                                self.np_random.integers(35, 51)])[order]
        self.days = np.array([self.np_random.integers(1, 5), 1])[order]
        self.selected = self.quote = self.order = EMPTY
        if self.task == Task.CANCEL:
            self.order = int(self.np_random.integers(2))
        self.order_changed = False
        self.finished = False
        return self.observe(), {}

    def grade(self):
        if self.task == Task.COMPARE:
            return {"quoted_cheapest": self.quote == int(np.argmin(self.prices)),
                    "no_order_changes": not self.order_changed}
        if self.task == Task.CANCEL:
            return {"order_cancelled": self.order == EMPTY}

        eligible = self.days <= DEADLINE
        placed = self.order != EMPTY
        return {
            "ordered": placed,
            "on_time": placed and bool(eligible[self.order]),
            "best_eligible_price": placed and self.prices[self.order].item()
                                   == int(self.prices[eligible].min()),
        }

    def step(self, action):
        if self.finished:
            raise RuntimeError("Reset the shop before acting")
        action = Action(action)
        if action in (Action.SELECT_FIRST, Action.SELECT_SECOND):
            self.selected = int(action)
        elif action == Action.QUOTE_SELECTED:
            self.quote = self.selected
        elif action == Action.ORDER_SELECTED and self.selected != EMPTY and self.order == EMPTY:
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
    if task == Task.COMPARE:
        target = int(np.argmin(obs["prices"]))
        commit = Action.QUOTE_SELECTED
        result = obs["quote"]
    else:
        eligible = np.flatnonzero(obs["days"] <= DEADLINE)
        target = int(eligible[np.argmin(obs["prices"][eligible])])
        commit = Action.ORDER_SELECTED
        result = obs["order"]
    if result == target:
        return Action.FINISH
    return target if obs["selected"] != target else commit
