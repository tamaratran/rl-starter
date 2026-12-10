import argparse
from dataclasses import asdict
import json

import gymnasium as gym

from .marble import marble_policy
from .runner import run_episode
from .shop import Task, shop_policy

BASELINES = {"Whim/Shop-v0": shop_policy, "Whim/Marble-v0": marble_policy}


def main():
    parser = argparse.ArgumentParser(description="Run an example RL environment")
    parser.add_argument("env", choices=BASELINES)
    parser.add_argument("--policy", choices=["baseline", "random"], default="baseline")
    parser.add_argument("--task", choices=[t.name.lower() for t in Task])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.task and args.env != "Whim/Shop-v0":
        parser.error("--task selects a shop task")
    options = {"task": Task[args.task.upper()]} if args.task else None
    env = gym.make(args.env)
    try:
        env.action_space.seed(args.seed)
        policy = BASELINES[args.env]
        if args.policy == "random":
            policy = lambda observation: env.action_space.sample()
        episode = run_episode(env, policy, seed=args.seed, options=options)
        print(json.dumps(asdict(episode), indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
