"""Run a policy against any Gymnasium environment with a finite episode."""

from dataclasses import dataclass
from typing import Callable

import gymnasium as gym


@dataclass(frozen=True)
class Episode:
    steps: int
    total_reward: float
    terminated: bool
    truncated: bool
    objectives: dict


def run_episode(env: gym.Env, policy: Callable, *, seed=None, options=None) -> Episode:
    observation, _ = env.reset(seed=seed, options=options)
    total = 0.0
    steps = 0
    while True:
        action = policy(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        steps += 1
        if terminated or truncated:
            return Episode(steps, total, terminated, truncated, info.get("objectives", {}))
