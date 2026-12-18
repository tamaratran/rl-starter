"""Fit a linear tilt policy by episodic cross-entropy policy search."""

import gymnasium as gym
import numpy as np

ID = "Whim/Marble-v0"
OPTIONS = [{}]
WIDTH = 201
GENERATIONS = 30
CANDIDATES = 48
STARTS = 6


def visual(obs):
    # Position, target and signed speed are three markers on visible horizontal scales.
    position, speed, target, _ = obs
    frame = np.zeros((3, WIDTH, 3), dtype=np.uint8)
    columns = np.rint(
        (np.array([position, target, speed / 2]) + 1) * ((WIDTH - 1) / 2)
    ).astype(int)
    frame[np.arange(3), np.clip(columns, 0, WIDTH - 1)] = 255
    return frame


def image_env():
    space = gym.spaces.Box(0, 255, shape=(3, WIDTH, 3), dtype=np.uint8)
    return gym.wrappers.TransformObservation(gym.make(ID), visual, space)


def initial():
    return np.zeros(3)


def choose(weights, frame, options, rng):
    position, target, speed = frame[:, :, 0].argmax(axis=1)
    drive = weights[0] * (target - position) / 100 + weights[1] * (speed - 100) / 50
    # Reflection symmetry shares weights between left and right. The third weight learns when to level.
    scores = np.array([-drive, abs(weights[2]), drive])
    best = np.flatnonzero(scores == scores.max())
    return int(best[0] if len(best) == 1 else rng.choice(best))


def train(rng):
    mean, spread = initial(), np.array([2.5, 2.5, 0.5])
    with image_env() as env:
        for generation in range(GENERATIONS):
            population = rng.normal(mean, spread, size=(CANDIDATES, 3))
            returns = np.zeros(CANDIDATES)
            for i, weights in enumerate(population):
                for start in range(STARTS):
                    obs, _ = env.reset(seed=generation * STARTS + start)
                    discount = 1.0
                    while True:
                        action = choose(weights, obs, {}, rng)
                        obs, reward, done, truncated, _ = env.step(action)
                        returns[i] += discount * reward
                        discount *= 0.99
                        if done or truncated:
                            break
            # Randomize ties so that equal returns never favor a fixed candidate.
            order = np.lexsort((rng.random(CANDIDATES), returns))
            elites = population[order[-(CANDIDATES // 5) :]]
            mean = elites.mean(axis=0)
            spread = np.maximum(elites.std(axis=0), 0.08)
    return mean, GENERATIONS * CANDIDATES * STARTS
