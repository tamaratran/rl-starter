"""Learn pack/leave values from visible item illustrations, rate pill, and simulator rewards."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import HotelCheckout
from .scene import ITEMS, RATE_COLORS, illustration

RATE_PALETTE = list(RATE_COLORS.values())
ITEM_NAMES = list(ITEMS)


@lru_cache
def _item_signatures():
    return {
        np.asarray(illustration(name)).tobytes(): idx
        for idx, name in enumerate(ITEM_NAMES)
    }


def state(frame):
    # Read the rate pill color and match the rendered item illustration directly.
    rate_idx = RATE_PALETTE.index(tuple(frame[133, 383]))
    crop = frame[77 : 77 + 176, 22 : 22 + 302]
    item_idx = _item_signatures()[crop.tobytes()]
    return rate_idx, item_idx


def greedy(values, rng):
    return int(rng.choice(np.flatnonzero(values == values.max())))


@lru_cache
def checkpoint():
    return np.array(json.loads(Path(__file__).with_name("policy.json").read_text()))


def episode(q, seed, rng, *, learn=False):
    with HotelCheckout() as env:
        frame, _ = env.reset(seed=seed)
        key = state(frame)
        while True:
            if learn and rng.random() < 0.35:
                action = int(rng.integers(2))
            else:
                action = greedy(q[key], rng)
            frame, reward, done, _, info = env.step(action)
            next_key = None if done else state(frame)
            if learn:
                target = reward if done else reward + 0.8 * q[next_key].max()
                q[key][action] += 0.2 * (target - q[key][action])
            if done:
                return info["score"]
            key = next_key


def evaluate(q):
    seeds = range(200000, 200100)
    return sum(episode(q, seed, np.random.default_rng(seed)) for seed in seeds)


def train(output):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    q = np.zeros((len(RATE_PALETTE), len(ITEM_NAMES), 2))
    before = evaluate(q)
    for seed in range(250):
        episode(q, seed, rng, learn=True)
    report = {
        "training_episodes": 250,
        "training_rng_seed": 7,
        "first_test_seed": 200000,
        "test_episodes": 100,
        "wins_before": before,
        "wins_after": evaluate(q),
    }
    (output / "policy.json").write_text(json.dumps(q.tolist(), indent=2) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args().output)
