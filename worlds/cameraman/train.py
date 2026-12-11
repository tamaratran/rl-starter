"""Train a Gaussian camera policy with antithetic policy-gradient estimates."""

from functools import lru_cache

import gymnasium as gym
import numpy as np

from . import HIGH, LOW, Cameraman
from .scene import CUTS, SHOTS, WIDTH, original

ID = "Whim/Cameraman-v0"
CASES = ("studio", "reverse-marks")
OPTIONS = [{"case": c} for c in CASES]
UPDATES = 180
SPAN = np.subtract(HIGH, LOW)


@lru_cache
def reference_keys():
    # Only reference images, never stage marks, tracked poses or camera settings.
    return {
        np.asarray(original(t))[::32, ::32].tobytes(): i
        for i, t in enumerate(CUTS[:-1])
    }


def shot(frame):
    return reference_keys()[frame[::32, :WIDTH:32].tobytes()]


def initial():
    return np.full((len(CASES), SHOTS, 3), 0.5)


def choose(weights, frame, options, rng):
    mean = weights[CASES.index(options["case"]), shot(frame)]
    return LOW + SPAN * np.clip(mean, 0, 1)


class FrameReward(gym.Wrapper):
    """Give each practice cut its own framing penalty, preserving the terminal bonus."""

    def reset(self, **kwargs):
        self.cut = 0
        self.total_error = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        frame, reward, done, truncated, info = self.env.step(action)
        start, end = CUTS[self.cut : self.cut + 2]
        total = end * info["mean_frame_error"]
        cut_error = (total - self.total_error) / (end - start)
        self.total_error = total
        self.cut += 1
        return frame, reward - cut_error, done, truncated, info


def practice(env, seed, options, means):
    frame, _ = env.reset(seed=seed, options=options)
    framing_returns = np.zeros(SHOTS)
    for _ in range(SHOTS):
        key = shot(frame)
        settings = LOW + SPAN * np.clip(means[key], 0, 1)
        frame, reward, _, _, info = env.step(settings)
        framing_returns[key] = reward - info["score"]
    # Each cut influences the terminal bonus as well as its own framing reward.
    return framing_returns + info["score"], info["score"]


def train(rng):
    weights = initial()
    episodes = 0
    with FrameReward(Cameraman()) as env:
        for stage, options in enumerate(OPTIONS):
            first = np.zeros((SHOTS, 3))
            second = np.zeros_like(first)
            for update in range(1, UPDATES + 1):
                sigma = 0.10 * (0.06 ** ((update - 1) / UPDATES))
                gradient = np.zeros_like(first)
                # Sample each control separately so a large pan error does not drown out zoom and tilt.
                for axis in range(3):
                    noise = np.zeros_like(first)
                    noise[:, axis] = rng.normal(size=SHOTS)
                    plus, _ = practice(
                        env, update, options, weights[stage] + sigma * noise
                    )
                    minus, _ = practice(
                        env, update, options, weights[stage] - sigma * noise
                    )
                    gradient[:, axis] = noise[:, axis] * (plus - minus) / (2 * sigma)
                episodes += 6
                first = 0.9 * first + 0.1 * gradient
                second = 0.999 * second + 0.001 * gradient**2
                step = (first / (1 - 0.9**update)) / (
                    np.sqrt(second / (1 - 0.999**update)) + 1e-8
                )
                rate = 0.04 * (0.05 ** ((update - 1) / UPDATES))
                weights[stage] = np.clip(weights[stage] + rate * step, 0, 1)
                _, solved = practice(env, update, options, weights[stage])
                episodes += 1
                if solved:
                    break
    return weights, episodes
