"""Render the reference walker searching a full-size maze and tracing its walk, as an animated preview."""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import worlds  # noqa: F401

from . import WALL, distances
from .solver import solve

SEARCH, TRACE, HOLD = 40, 40, 16
INK, PAPER, SEARCHED = (28, 28, 28), (242, 242, 242), (120, 175, 240)
WALK, BEGIN, END = (240, 140, 40), (40, 170, 90), (220, 60, 50)


def frames(env, walk):
    far = distances(env.grid, env.start)
    reach = far[env.goal]
    base = np.where((env.grid == WALL)[..., None], INK, PAPER).astype(np.uint8)
    env.step(walk)
    rows, cols = (np.array(axis) for axis in zip(*env.walked))
    for index in range(SEARCH + TRACE + HOLD):
        searched = min(index + 1, SEARCH) / SEARCH * reach
        image = base.copy()
        image[(far >= 0) & (far <= searched)] = SEARCHED
        traced = max(0, min(index + 1 - SEARCH, TRACE)) * len(rows) // TRACE
        for dr in (-1, 0, 1):  # three pixels wide so the walk reads at a glance
            for dc in (-1, 0, 1):
                image[rows[:traced] + dr, cols[:traced] + dc] = WALK
        for (r, c), colour in ((env.start, BEGIN), (env.goal, END)):
            image[max(r - 4, 0) : r + 5, max(c - 4, 0) : c + 5] = colour
        yield Image.fromarray(image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("preview.gif")
    )
    args = parser.parse_args()
    env = gym.make("Whim/Maze-v0").unwrapped
    maze, _ = env.reset(seed=args.seed)
    colours = Image.new("P", (1, 1))
    colours.putpalette([*INK, *PAPER, *SEARCHED, *WALK, *BEGIN, *END])
    shots = [
        shot.quantize(palette=colours, dither=Image.Dither.NONE)
        for shot in frames(env, solve(maze))
    ]
    shots[0].save(
        args.output,
        save_all=True,
        append_images=shots[1:],
        duration=80,
        loop=0,
        optimize=True,
    )
    print(
        f"{args.output}: {len(shots)} frames, {args.output.stat().st_size // 1024} KB"
    )


if __name__ == "__main__":
    main()
