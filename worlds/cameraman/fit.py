"""Fit a six-shot take using only error feedback returned by Gymnasium steps."""

import numpy as np

from . import Cameraman
from .scene import CUTS, SHOTS


def measure(env, seed, settings):
    env.reset(seed=seed)
    # The environment reports a cumulative mean over recorded frames. Recover
    # each shot's mean so its camera can be improved independently of the rest.
    errors = []
    previous_total = 0.0
    for start, end, action in zip(CUTS, CUTS[1:], settings):
        _, _, _, _, info = env.step(action)
        total = end * info["mean_frame_error"]
        errors.append((total - previous_total) / (end - start))
        previous_total = total
    return np.array(errors), info["score"]


def fit_take(seed):
    """Coordinate search over camera controls; never read poses or matched settings."""
    with Cameraman() as env:
        low, high = env.action_space.low, env.action_space.high
        best = np.tile((low + high) / 2, (SHOTS, 1))
        errors, _ = measure(env, seed, best)
        radius = (high - low) / 2
        for _ in range(6):
            for _sweep in range(5):
                before = errors.copy()
                for axis in range(3):
                    center = best.copy()
                    for sign in (-1, 1):
                        candidate = center.copy()
                        candidate[:, axis] = np.clip(
                            center[:, axis] + sign * radius[axis], low[axis], high[axis]
                        )
                        trial, score = measure(env, seed, candidate)
                        if score:
                            return candidate
                        improved = trial < errors - 1e-10
                        best[improved] = candidate[improved]
                        errors[improved] = trial[improved]
                if np.array_equal(before, errors):
                    break
            radius /= 2
        return best
