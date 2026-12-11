"""Learn pack/leave values from two visible label swatches and simulator rewards."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import HotelCheckout
from .scene import RATE_COLORS, TAG_COLORS

RATE_PALETTE = list(RATE_COLORS.values())
TAG_PALETTE = list(TAG_COLORS.values())


def state(frame):
    # Sample the left margins of the rate and item labels, clear of the text.
    return RATE_PALETTE.index(tuple(frame[133, 383])), TAG_PALETTE.index(
        tuple(frame[325, 27])
    )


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
    q = np.zeros((len(RATE_PALETTE), len(TAG_PALETTE), 2))
    before = evaluate(q)
    for seed in range(96):
        episode(q, seed, rng, learn=True)
    report = {
        "training_episodes": 96,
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
