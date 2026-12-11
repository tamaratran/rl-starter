"""Train, freeze and independently replay the four replacement policies."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np

from worlds.cameraman import train as camera
from worlds.grocery import train as grocery
from worlds.marble import train as marble
from worlds.runner import collect_actions
from worlds.shop import train as shop

TRAINERS = {"shop": shop, "marble": marble, "grocery": grocery, "cameraman": camera}
TEST_START = 700000
RNG_SEED = 7


@lru_cache
def checkpoint(name):
    weights = np.load(
        Path(TRAINERS[name].__file__).with_name("weights.npy"), allow_pickle=False
    )
    weights.setflags(write=False)
    return weights


def rollout(name, weights, seed, options):
    model = TRAINERS[name]
    rng = np.random.default_rng(seed)

    def policy(frame):
        return model.choose(weights, frame, options, rng)

    make_env = {"shop": shop.image_env, "marble": marble.image_env}.get(name)
    with make_env() if make_env else gym.make(model.ID) as env:
        return collect_actions(env, policy, seed=seed, options=options)


def evaluate(name, weights, count, label):
    from worlds.headless import replay

    cases = {}
    for options in TRAINERS[name].OPTIONS:
        scores = []
        for seed in range(TEST_START, TEST_START + count):
            actions = rollout(name, weights, seed, options)
            trace = {
                "environment": name,
                "policy": label,
                "seed": seed,
                "options": options,
                "actions": actions,
            }
            scores.append(replay(trace)["score"])
        cases[str(next(iter(options.values()), "track"))] = sum(scores)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=TRAINERS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--test-count", type=int, default=50, help="seeds per task variant"
    )
    args = parser.parse_args()
    if args.test_count < 1:
        parser.error("--test-count must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in [args.env] if args.env else TRAINERS:
        model = TRAINERS[name]
        before = evaluate(name, model.initial(), args.test_count, "Before training")
        weights, episodes = model.train(np.random.default_rng(RNG_SEED))
        after = evaluate(name, weights, args.test_count, "After training")
        path = args.output / name
        path.mkdir()
        np.save(path / "weights.npy", weights, allow_pickle=False)
        report = {
            "training_episodes": episodes,
            "training_rng_seed": RNG_SEED,
            "first_test_seed": TEST_START,
            "test_seeds_per_case": args.test_count,
            "before": before,
            "after": after,
        }
        (path / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, report, flush=True)


if __name__ == "__main__":
    main()
