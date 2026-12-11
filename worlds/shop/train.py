"""Learn the six shop actions from the terminal checkout reward."""

from functools import lru_cache

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

from . import DEADLINE, Action, Task

ID = "Whim/Shop-v0"
OPTIONS = [{"task": int(t)} for t in Task]
EPISODES = 12000


@lru_cache(maxsize=128)
def label(text):
    tile = Image.new("L", (58, 15))
    ImageDraw.Draw(tile).text((0, 0), text, fill=255)
    return np.asarray(tile)


def visual(obs):
    # A miniature receipt with one row per offer and five status fields below.
    frame = np.zeros((45, 290), dtype=np.uint8)
    for i in (0, 1):
        y = i * 15
        frame[y : y + 15, :58] = label(f"${obs['prices'][i]}")
        frame[y : y + 15, 58:116] = label(f"{obs['days'][i]} days")
    fields = (
        Task(obs["task"]).name,
        *[
            f"{k[:3]} {obs[k] + 1}" if obs[k] < 2 else f"{k[:3]} -"
            for k in ("selected", "quote", "order")
        ],
    )
    for i, value in enumerate(fields):
        frame[30:, i * 58 : (i + 1) * 58] = label(value)
    frame[30:, 232:] = label("changed" if obs["order_changed"] else "intact")
    return np.repeat(frame[:, :, None], 3, axis=2)


def image_env():
    space = gym.spaces.Box(0, 255, shape=(45, 290, 3), dtype=np.uint8)
    return gym.wrappers.TransformObservation(gym.make(ID), visual, space)


@lru_cache
def vocabulary():
    def lookup(words):
        return {label(text).tobytes(): value for text, value in words}

    return (
        lookup((f"${p}", p) for p in range(51)),
        lookup((f"{d} days", d) for d in range(5)),
        lookup((t.name, int(t)) for t in Task),
        *[
            lookup(
                (f"{prefix} {s + 1}" if s < 2 else f"{prefix} -", s) for s in range(3)
            )
            for prefix in ("sel", "quo", "ord")
        ],
    )


def state(frame):
    frame = frame[:, :, 0]
    price, days, *status = vocabulary()
    costs = [price[frame[y : y + 15, :58].tobytes()] for y in (0, 15)]
    on_time = [
        int(days[frame[y : y + 15, 58:116].tobytes()] <= DEADLINE) for y in (0, 15)
    ]
    task, selected, quote, order = [
        table[frame[30:, i * 58 : (i + 1) * 58].tobytes()]
        for i, table in enumerate(status)
    ]
    return (
        task,
        int(costs[1] < costs[0]),
        *on_time,
        selected,
        quote,
        order,
        int(np.array_equal(frame[30:, 232:], label("changed"))),
    )


def initial():
    return np.zeros((3, 2, 2, 2, 3, 3, 3, 2, len(Action)))


def greedy(values, rng):
    return int(rng.choice(np.flatnonzero(values == values.max())))


def choose(weights, frame, options, rng):
    return greedy(weights[state(frame)], rng)


def train(rng):
    q = initial()
    with image_env() as env:
        for seed in range(EPISODES):
            obs, _ = env.reset(seed=seed, options=OPTIONS[seed % len(OPTIONS)])
            key = state(obs)
            transitions = []
            while True:
                if rng.random() < max(0.12, 0.95 - seed / EPISODES):
                    action = int(rng.integers(len(Action)))
                else:
                    action = greedy(q[key], rng)
                obs, reward, done, truncated, _ = env.step(action)
                next_key = state(obs)
                transitions.append((key, action, reward, next_key, done or truncated))
                if done or truncated:
                    break
                key = next_key
            for key, action, reward, next_key, terminal in reversed(transitions):
                target = reward if terminal else reward + 0.94 * q[next_key].max()
                q[key][action] += 0.25 * (target - q[key][action])
    return q, EPISODES
