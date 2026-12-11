"""Fit a camera-based speed and braking policy on straight Dockyard approaches."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .env import DockyardEnv
from .grade import grade
from .render import WIDTH

# Fixed steering isolates speed control. Each row is steer, speed, duration.
CONTROLS = ((0, -2, 2), (0, -0.6, 1), (0, 0, 2))
HOLD = 2
BIN = 5
LIMIT = 36


def state(frame, previous):
    sampled = frame[::3, ::2]
    # The two amber hinges are painted on the rear of the trailer in the camera.
    mask = (
        (sampled[:, :, 0] == 230) & (sampled[:, :, 1] == 162) & (sampled[:, :, 2] == 73)
    )
    _, xs = np.nonzero(mask)
    return (int(xs.max()) * 2 // BIN if xs.size else WIDTH // BIN + 1), previous


def episode(q, seed, *, case="straight", rng, learn=False, epsilon=0.0):
    env = DockyardEnv()
    frame, _ = env.reset(seed=seed, options={"case": case})
    key = state(frame, HOLD)
    trajectory = []
    commands = []
    for _ in range(LIMIT):
        if learn and rng.random() < epsilon:
            action = int(rng.integers(len(CONTROLS)))
        else:
            values = q[key]
            action = int(rng.choice(np.flatnonzero(values == values.max())))
        control = CONTROLS[action]
        frame, reward, terminated, truncated, info = env.step(control)
        commands.append(dict(zip(("steer_deg", "speed_mps", "seconds"), control)))
        next_key = state(frame, action)
        done = terminated or truncated or len(commands) == LIMIT
        trajectory.append((key, action, reward, next_key, done))
        if done:
            break
        key = next_key
    if learn:
        # One reverse-order Q-learning sweep over transitions from this episode.
        # Earlier brake/speed decisions can receive credit for a later terminal reward.
        for key, action, reward, next_key, done in reversed(trajectory):
            target = reward if done else reward + 0.98 * q[next_key].max()
            q[key][action] += 0.35 * (target - q[key][action])
    return {
        "case": case,
        "seed": seed,
        "actions": commands,
        "task": {"max_drives": LIMIT},
    }, info


def evaluate(q, count, case):
    counts = Counter()
    sample = None
    for seed in range(200000, 200000 + count):
        trace, info = episode(q, seed, case=case, rng=np.random.default_rng(seed))
        verdict = grade(trace)
        assert verdict["score"] == int(info["success"])
        counts[verdict["reason"]] += 1
        if sample is None:
            sample = {**trace, "verdict": verdict}
    return dict(counts), sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=350)
    parser.add_argument("--test-count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 200000 or args.test_count < 1:
        parser.error("Use 1–200000 training episodes and a positive evaluation count")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    q = np.zeros((WIDTH // BIN + 2, len(CONTROLS), len(CONTROLS)))
    before, _ = evaluate(q, args.test_count, "straight")
    curve = []
    wins = 0
    for i in range(args.episodes):
        epsilon = max(0.08, 1 - i / (0.75 * args.episodes))
        _, info = episode(q, i, rng=rng, epsilon=epsilon, learn=True)
        wins += int(info["success"])
        if (i + 1) % 50 == 0 or i + 1 == args.episodes:
            curve.append(
                {"episodes": i + 1, "exploratory_wins": wins, "batch_size": i % 50 + 1}
            )
            wins = 0
    after, sample = evaluate(q, args.test_count, "straight")
    angle, _ = evaluate(q, args.test_count, "angle")
    result = {
        "training_episodes": args.episodes,
        "training_seed": args.seed,
        "test_first_seed": 200000,
        "test_episodes_per_case": args.test_count,
        "straight_before": before,
        "straight_after": after,
        "angle_after": angle,
        "curve": curve,
    }
    np.save(args.output / "q.npy", q, allow_pickle=False)
    for name, data in [("report", result), ("attempt", sample)]:
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
