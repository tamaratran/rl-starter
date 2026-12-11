"""Q-learning with action values shared across twists having the same two error counts."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import Pyraminx, replay
from .geometry import HOME, TIPS, TURNS
from .scene import read_stickers

SHAPE = (13, 25)  # 12 tip stickers, 24 layer stickers
TEST_SEEDS = range(200000, 200200)


def features(stickers):
    # Apply the known physical permutations to the observed colors, one twist ahead.
    wrong = stickers[TURNS] != HOME
    return wrong[:, TIPS].sum(axis=1), wrong[:, ~TIPS].sum(axis=1)


@lru_cache
def checkpoint():
    return np.load(Path(__file__).with_name("q.npy"), allow_pickle=False)


def episode(q, seed, depth, rng, *, learn=False, epsilon=0, seen=None):
    actions = []
    with Pyraminx() as env:
        frame, _ = env.reset(seed=seed, options={"depth": depth})
        stickers = read_stickers(frame)
        keys = features(stickers)
        while True:
            if seen is not None:
                seen.add(stickers.tobytes())
            values = q[keys]
            if learn and rng.random() < epsilon:
                action = int(rng.integers(len(TURNS)))
            else:
                action = int(rng.choice(np.flatnonzero(values == values.max())))
            actions.append(action)
            frame, reward, solved, timeout, info = env.step(action)
            stickers = read_stickers(frame)
            next_keys = features(stickers)
            if learn:
                target = (
                    reward if solved or timeout else reward + 0.95 * q[next_keys].max()
                )
                k = keys[0][action], keys[1][action]
                q[k] += 0.15 * (target - q[k])
            if solved or timeout:
                if seen is not None:
                    seen.add(stickers.tobytes())
                return actions, info
            keys = next_keys


def evaluate(q, seeds):
    wins = 0
    for seed in seeds:
        actions, info = episode(q, seed, 3, np.random.default_rng(seed))
        assert replay(seed, 3, actions)[1] == info
        wins += info["score"]
    return wins


def train(episodes, output):
    if episodes < 1:
        raise ValueError("Use at least one episode")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    q = np.zeros(SHAPE)
    before = evaluate(q, TEST_SEEDS)
    seen = set()
    with Pyraminx() as env:

        def start(seed, depth):
            frame, _ = env.reset(seed=seed, options={"depth": depth})
            return read_stickers(frame).tobytes()

        tests = {s: start(s, 3) for s in TEST_SEEDS}
        reserved = set(tests.values())
        seed = 0
        for i in range(episodes):
            depth = i % 3 + 1
            while start(seed, depth) in reserved:
                seed += 1
            episode(
                q,
                seed,
                depth,
                rng,
                learn=True,
                epsilon=max(0.12, 0.85 - i / episodes),
                seen=seen,
            )
            seed += 1
    unseen = [s for s, board in tests.items() if board not in seen]
    report = {
        "training_episodes": episodes,
        "training_rng_seed": 7,
        "test_episodes": len(tests),
        "distinct_reserved_starts": len(reserved),
        "wins_before": before,
        "wins_after": evaluate(q, TEST_SEEDS),
        "test_episodes_with_never_observed_starts": len(unseen),
        "wins_on_never_observed_starts": evaluate(q, unseen),
    }
    np.save(output / "q.npy", q, allow_pickle=False)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.episodes, args.output)
