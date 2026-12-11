"""Run a policy against any Gymnasium environment with a finite episode."""

from dataclasses import dataclass
from typing import Callable

import gymnasium as gym
import numpy as np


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
            return Episode(
                steps, total, terminated, truncated, info.get("objectives", {})
            )


def native(value):
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def collect_actions(env, policy, *, seed, options):
    actions = []

    def record(obs):
        action = policy(obs)
        actions.append(native(action))
        return action

    run_episode(env, record, seed=seed, options=options)
    return actions
