"""A contextual bandit learns a joint lane-list and wait-rank action from checkout reward."""

import numpy as np

from . import GroceryCheckout, selection
from .policy import read_signs

ID = "Whim/GroceryCheckout-v0"
OPTIONS = [{"case": c} for c in ("cash-cart", "card-basket")]
# Four visible sign types (cashier, express, card-only and closed).
# Each nonempty subset permits up to five wait ranks. Identical signs share eligibility.
MASKS = 15
RANKS = 5
EPISODES = 1200


def initial():
    return np.zeros((2, 2, MASKS * RANKS))


def board(frame):
    items, card, lanes = read_signs(frame)
    classes = [
        3 if wait is None else 2 if card_only else int(limited)
        for wait, limited, card_only in lanes
    ]
    waits = [0 if wait is None else wait for wait, _, _ in lanes]
    return (int(items > 10), int(card)), classes, waits


def decision(action, classes, waits):
    mask, rank = divmod(action, RANKS)
    selected = [
        i + 1 for i, category in enumerate(classes) if (mask + 1) & (1 << category)
    ]
    selected.sort(key=lambda lane: waits[lane - 1])
    return selection(selected, selected[min(rank, len(selected) - 1)])


def choose(q, frame, options, rng):
    key, classes, waits = board(frame)
    values = q[key]
    action = int(rng.choice(np.flatnonzero(values == values.max())))
    return decision(action, classes, waits)


def train(rng):
    q = initial()
    with GroceryCheckout() as env:
        for seed in range(EPISODES):
            frame, _ = env.reset(seed=seed, options=OPTIONS[seed % 2])
            key, classes, waits = board(frame)
            if rng.random() < 0.55:
                action = int(rng.integers(MASKS * RANKS))
            else:
                action = int(rng.choice(np.flatnonzero(q[key] == q[key].max())))
            _, reward, _, _, _ = env.step(decision(action, classes, waits))
            q[key][action] += 0.25 * (reward - q[key][action])
    return q, EPISODES
