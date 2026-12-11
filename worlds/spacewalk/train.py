"""Tabular Q-learning from suit, target and drift-indicator pixels."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ACTIONS, Spacewalk
from .scene import CELL, COLS, LEFT, ROWS, SUIT, TARGET, TOP, VECTOR

SHAPE = (5, 5, 3, 3, len(ACTIONS))
CX = LEFT + CELL * np.arange(COLS)
CY = TOP + CELL * np.arange(ROWS)
TRAIN_SEED = 17
TEST_START = 200000


def state(frame):
    suit = frame[CY[:, None], CX]
    target = frame[CY[:, None] - 4, CX - 4]
    sy, sx = divmod(int(np.argmax(suit[:, :, 0] == SUIT[0])), COLS)
    ty, tx = divmod(int(np.argmax(target[:, :, 0] == TARGET[0])), COLS)
    compass = frame[4:15:5, 116:127:5, 0]
    vy, vx = divmod(int(np.argmax(compass == VECTOR[0])), 3)
    return max(0, min(4, tx - sx + 2)), max(0, min(4, ty - sy + 2)), vx, vy


def choose(q, key, rng):
    values = q[key]
    return int(rng.choice(np.flatnonzero(values == values.max())))


@lru_cache
def checkpoint():
    return np.load(Path(__file__).with_name("q.npy"), allow_pickle=False)


def fly(env, frame, q, rng, *, learn=False, epsilon=0.0):
    key = state(frame)
    while True:
        action = (
            int(rng.integers(len(ACTIONS)))
            if learn and rng.random() < epsilon
            else choose(q, key, rng)
        )
        frame, reward, done, _, info = env.step(action)
        next_key = None if done else state(frame)
        if learn:
            target = reward if done else reward + 0.94 * q[next_key].max()
            q[key][action] += 0.18 * (target - q[key][action])
        if done:
            return info["score"]
        key = next_key


def evaluate(q):
    with Spacewalk() as env:
        return sum(
            fly(env, env.reset(seed=seed)[0], q, np.random.default_rng(seed))
            for seed in range(TEST_START, TEST_START + 100)
        )


def train(episodes, output):
    if episodes < 1:
        raise ValueError("Use at least one training episode")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(TRAIN_SEED)
    q = np.zeros(SHAPE)
    before = evaluate(q)
    with Spacewalk() as env:
        reserved = set()
        for seed in range(TEST_START, TEST_START + 100):
            env.reset(seed=seed)
            reserved.add((env.airlock, env.panel))
        seed = 0
        for i in range(episodes):
            while True:
                frame, _ = env.reset(seed=seed)
                seed += 1
                if (env.airlock, env.panel) not in reserved:
                    break
            fly(
                env,
                frame,
                q,
                rng,
                learn=True,
                epsilon=max(0.12, 0.95 * (1 - i / episodes)),
            )
    report = {
        "training_episodes": episodes,
        "training_rng_seed": TRAIN_SEED,
        "first_test_seed": TEST_START,
        "test_episodes": 100,
        "distinct_reserved_layouts": len(reserved),
        "wins_before": int(before),
        "wins_after": int(evaluate(q)),
    }
    np.save(output / "q.npy", q, allow_pickle=False)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.episodes, args.output), indent=2))
