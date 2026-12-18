"""Render one shuffle and the reference watcher's pick as an animated preview."""

import argparse
from pathlib import Path

import gymnasium as gym
from PIL import Image

import worlds  # noqa: F401

from .solver import follow

SCALE, HOLD = 2, 24


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("preview.gif")
    )
    args = parser.parse_args()
    env = gym.make("Whim/Shuffle-v0").unwrapped
    video, _ = env.reset(seed=args.seed)
    env.step(follow(video))
    size = (video.shape[2] * SCALE, video.shape[1] * SCALE)
    shots = [
        Image.fromarray(frame).resize(size, Image.Resampling.NEAREST)
        for frame in [*video, *[video[-1]] * (HOLD // 2), *[env.render()] * HOLD]
    ]
    shots[0].save(
        args.output,
        save_all=True,
        append_images=shots[1:],
        duration=1000 // env.metadata["render_fps"],
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    main()
