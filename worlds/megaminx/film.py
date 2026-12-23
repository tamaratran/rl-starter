"""Film a saved Mirror or Megaminx attempt call by call and check it grades as it was recorded.

python -m worlds.megaminx.film evals/codex/command-codex-gpt-6.3-astra.jsonl out/ --name "GPT-6.3 Astra"
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import worlds  # noqa: F401
from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip

FPS = 1
WORLDS = {"mirror": "Whim/Mirror-v0", "megaminx": "Whim/Megaminx-v0"}


def pictures(row, name):
    """The photographs the model was sent before each call, then the verdict."""
    env = gym.make(WORLDS[row["environment"]]).unwrapped
    frame, info = env.reset(seed=row["seed"], options={"depth": row["depth"]})

    def shot(note, color=INK):
        image = Image.fromarray(frame).convert("RGB")
        even = image.width // 2 * 2, image.height // 2 * 2
        image = image.crop((0, 0, *even))
        size = max(15, image.width // 60)
        chip(image, size, image.height - 3 * size, name, size=size)
        chip(
            image,
            image.width - size,
            image.height - 3 * size,
            note,
            right=True,
            color=color,
            size=size,
        )
        return image

    yield from [shot(f"Mixed by {row['depth']} turns")] * 2
    for count, call in enumerate(row["calls"], 1):
        turns = [info["moves"].index(word) for word in call.split()]
        if hasattr(env, "play"):
            frame, _, _, late, info = env.play(turns)
        else:
            for turn in turns:
                frame, _, _, late, info = env.step(turn)
                if info["success"] or late:
                    break
        yield from [shot(f"Call {count}: {call}")] * 2
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The puzzle regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * 3


def film(row, name, path):
    shots = pictures(row, name)
    first = next(shots)
    stream = (np.asarray(p).tobytes() for p in [first, *shots])
    return encode(stream, path, first.size, FPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", help="label for the model; its id by default")
    args = parser.parse_args()
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] in WORLDS and "calls" in row:
            name = f"{row['environment']}-{row['variant']}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], args.output / name))


if __name__ == "__main__":
    main()
