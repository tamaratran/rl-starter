"""Learn the shop actions from the terminal checkout reward over RGB receipts."""

from functools import lru_cache

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

from . import COUPONS, DEADLINE, OFFERS, Action, Task, effective_totals

ID = "Whim/Shop-v0"
OPTIONS = [{"task": int(t)} for t in Task]
EPISODES = 40000


@lru_cache(maxsize=256)
def label(text):
    tile = Image.new("L", (58, 15))
    ImageDraw.Draw(tile).text((0, 0), text, fill=255)
    return np.asarray(tile)


def visual(obs):
    # A miniature receipt: one row per offer (price, coupon, shipping, days, stock, condition) + status row.
    rows = OFFERS + 1
    frame = np.zeros((rows * 15, 348), dtype=np.uint8)
    for i in range(OFFERS):
        y = i * 15
        frame[y : y + 15, :58] = label(f"${obs['prices'][i]}")
        frame[y : y + 15, 58:116] = label(f"-{obs['coupons'][i]}%")
        frame[y : y + 15, 116:174] = label(f"+${obs['shipping'][i]}")
        frame[y : y + 15, 174:232] = label(f"{obs['days'][i]} days")
        frame[y : y + 15, 232:290] = label(
            "in stock" if obs["in_stock"][i] else "sold out"
        )
        frame[y : y + 15, 290:348] = label("open-box" if obs["open_box"][i] else "new")
    sy = OFFERS * 15
    fields = (
        Task(obs["task"]).name,
        *[
            f"{k[:3]} {obs[k] + 1}" if obs[k] < OFFERS else f"{k[:3]} -"
            for k in ("selected", "quote", "order")
        ],
    )
    for i, value in enumerate(fields):
        frame[sy:, i * 58 : (i + 1) * 58] = label(value)
    frame[sy:, 232:290] = label("changed" if obs["order_changed"] else "intact")
    return np.repeat(frame[:, :, None], 3, axis=2)


def image_env():
    space = gym.spaces.Box(0, 255, shape=((OFFERS + 1) * 15, 348, 3), dtype=np.uint8)
    return gym.wrappers.TransformObservation(gym.make(ID), visual, space)


@lru_cache
def vocabulary():
    def lookup(words):
        return {label(text).tobytes(): value for text, value in words}

    return (
        lookup((f"${p}", p) for p in range(75)),
        lookup((f"-{c}%", c) for c in COUPONS),
        lookup((f"+${s}", s) for s in range(20)),
        lookup((f"{d} days", d) for d in range(7)),
        lookup((("in stock", 1), ("sold out", 0))),
        lookup((("new", 0), ("open-box", 1))),
        lookup((t.name, int(t)) for t in Task),
        *[
            lookup(
                (f"{prefix} {s + 1}" if s < OFFERS else f"{prefix} -", s)
                for s in range(OFFERS + 1)
            )
            for prefix in ("sel", "quo", "ord")
        ],
    )


def state(frame):
    frame = frame[:, :, 0]
    price, coupon, ship, days, stock, cond, *status = vocabulary()
    totals = []
    in_stock = []
    is_new = []
    on_time = []
    for i in range(OFFERS):
        y = i * 15
        p = price[frame[y : y + 15, :58].tobytes()]
        c = coupon[frame[y : y + 15, 58:116].tobytes()]
        s = ship[frame[y : y + 15, 116:174].tobytes()]
        d = days[frame[y : y + 15, 174:232].tobytes()]
        ok = stock[frame[y : y + 15, 232:290].tobytes()]
        ob = cond[frame[y : y + 15, 290:348].tobytes()]
        totals.append(int(effective_totals(p, c, s)))
        in_stock.append(ok)
        is_new.append(1 - ob)
        on_time.append(int(d <= DEADLINE))
    sy = OFFERS * 15
    task, selected, quote, order = [
        table[frame[sy:, i * 58 : (i + 1) * 58].tobytes()]
        for i, table in enumerate(status)
    ]
    if task == int(Task.COMPARE):
        pool = [i for i in range(OFFERS) if in_stock[i] and is_new[i]]
    else:
        pool = [i for i in range(OFFERS) if in_stock[i] and is_new[i] and on_time[i]]
    best = min(pool, key=lambda i: totals[i]) if pool else 0
    return (
        task,
        best,
        int(selected == best) if selected < OFFERS else 2,
        int(quote == best) if quote < OFFERS else 2,
        int(order == best) if order < OFFERS else 2,
        int(np.array_equal(frame[sy:, 232:290], label("changed"))),
    )


def initial():
    return np.zeros((len(Task), OFFERS, 3, 3, 3, 2, len(Action)))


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
                if rng.random() < max(0.10, 0.95 - seed / EPISODES):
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
