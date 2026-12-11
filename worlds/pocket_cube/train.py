"""Tabular Q-learning driven by sticker pixels and simulator rewards."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import PocketCube, replay
from .geometry import MOVES
from .scene import observation_key


def episode(table, seed, depth, rng, *, learn=False, epsilon=0):
    env = PocketCube()
    frame, _ = env.reset(seed=seed, options={"depth": depth})
    actions = []
    zero = np.zeros(len(MOVES))
    while True:
        key = observation_key(frame)
        values = table.get(key, zero)
        if learn and rng.random() < epsilon:
            action = int(rng.integers(len(MOVES)))
        else:
            action = int(rng.choice(np.flatnonzero(values == np.max(values))))
        actions.append(action)
        frame, reward, solved, timeout, info = env.step(action)
        if learn:
            next_values = table.get(observation_key(frame), zero)
            target = reward if solved or timeout else reward + 0.95 * max(next_values)
            if key not in table:
                table[key] = zero.copy()
            table[key][action] += 0.4 * (target - table[key][action])
        if solved or timeout:
            return actions, info


def evaluate(table, seeds):
    scores = Counter()
    for seed in seeds:
        actions, info = episode(table, seed, 3, np.random.default_rng(seed))
        assert replay(seed, 3, actions)[1] == info
        scores[info["reason"]] += 1
    return scores


@lru_cache
def checkpoint():
    data = json.loads(Path(__file__).with_name("policy.json").read_text())
    return {key: np.array(vals) for key, vals in data.items()}


def train(episodes, output):
    if not 1 <= episodes <= 100000:
        raise ValueError("Use 1 to 100000 episodes.")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    table = {}
    for i in range(episodes):
        depth = 1 + i % 3
        epsilon = max(0.12, 0.9 - i / episodes)
        episode(table, i, depth, rng, learn=True, epsilon=epsilon)
    # Unknown images tie across all actions. Only save entries actually updated.
    saved = {k: v.tolist() for k, v in table.items() if np.any(v)}
    (output / "policy.json").write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    seeds = range(200000, 200200)
    report = {
        "episodes": episodes,
        "before": evaluate({}, seeds),
        "after": evaluate(table, seeds),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", default=4500, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train(args.episodes, args.output)
