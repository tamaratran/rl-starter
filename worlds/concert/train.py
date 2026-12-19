"""Train tabular Q-learning from the floor's state and rewards.

The walker is told where its friend is. Picking the friend out of the picture by their clothes is
the part left to whoever looks at the frames.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import DIRECTIONS, MOVES, Concert, replay
from .scene import COLS, ROWS

# Values are shared by actions with the same visual features across venue layouts.
SHAPE = (ROWS + COLS, 5, 2, 3, 2)  # distance, slack, towards/away, terrain, pace


def features(env):
    """What the walker knows: where it and the friend stand, the clock, who is beside it."""
    x, y = env.player
    fx, fy = env.friend
    distance = abs(x - fx) + abs(y - fy)
    slack = int(np.clip(env.remaining - distance + 1, 0, 4))
    keys = []
    for dx, dy in DIRECTIONS.values():
        col, row = x + dx, y + dy
        towards = int(abs(col - fx) + abs(row - fy) < distance)
        terrain = (
            2
            if not (0 <= col < COLS and 0 <= row < ROWS)
            else int((col, row) in env.crowd)
        )
        keys.extend((distance, slack, towards, terrain, pace) for pace in (0, 1))
    return keys


def greedy(q, keys, rng):
    values = np.array([q[k] for k in keys])
    return int(rng.choice(np.flatnonzero(values == values.max())))


def episode(q, seed, rng, *, learn=False, epsilon=0.0):
    env = Concert()
    env.render = lambda: None  # the policy reads state, so skip drawing
    env.reset(seed=seed)
    keys = features(env)
    actions = []
    while True:
        if learn and rng.random() < epsilon:
            action = int(rng.integers(len(MOVES)))
        else:
            action = greedy(q, keys, rng)
        actions.append(action)
        _, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        next_keys = None if done else features(env)
        if learn:
            target = reward if done else reward + 0.95 * max(q[k] for k in next_keys)
            q[keys[action]] += 0.12 * (target - q[keys[action]])
        if done:
            return actions, info
        keys = next_keys


def evaluate(q, first_seed, count, *, trace_seed=None):
    counts = Counter()
    trace = None
    for seed in range(first_seed, first_seed + count):
        actions, info = episode(q, seed, np.random.default_rng(seed))
        _, verdict = replay(seed, actions)
        assert verdict == info
        counts[verdict["reason"]] += 1
        if seed == trace_seed:
            trace = {"seed": seed, "actions": actions, "verdict": verdict}
    return dict(counts), trace


def train(directory, episodes=5000, test_count=200, seed=7):
    if not 1 <= episodes <= 90000 or test_count < 1:
        raise ValueError("Use 1–90000 training episodes and at least one test episode")
    directory.mkdir(parents=True, exist_ok=False)
    q = np.zeros(SHAPE)
    rng = np.random.default_rng(seed)
    first_test = 200000
    before, _ = evaluate(q, first_test, test_count)
    curve = []
    wins = 0
    for i in range(episodes):
        epsilon = max(0.08, 1.0 - i / (0.75 * episodes))
        _, info = episode(q, i, rng, learn=True, epsilon=epsilon)
        wins += info["score"]
        if (i + 1) % 100 == 0 or i + 1 == episodes:
            batch = i % 100 + 1
            curve.append(
                {"episodes": i + 1, "exploratory_wins": wins, "batch_size": batch}
            )
            wins = 0
    after, trace = evaluate(q, first_test, test_count, trace_seed=first_test)
    np.save(directory / "q.npy", q, allow_pickle=False)
    report = {
        "training_seed": seed,
        "training_episodes": episodes,
        "test_first_seed": first_test,
        "test_episodes": test_count,
        "before": before,
        "after": after,
        "curve": curve,
    }
    for name, data in [("report", report), ("attempt", trace)]:
        (directory / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    result = train(args.output, args.episodes, args.test_count, args.seed)
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
