"""Film a saved cube attempt turn by turn and check it grades as it was recorded.

python -m worlds.rubik.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.rubik.film --preview worlds/rubik/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip

from . import Rubik
from .scene import frame as bounds

FPS = 5


def pictures(row, name):
    """One labelled picture per turn, then the verdict held for two seconds."""
    env = Rubik(size=row["size"])
    frame, info = env.reset(seed=row["seed"], options={"depth": row["depth"]})
    width, height = bounds(row["size"])
    zoom = width // 720

    def shot(note, color=INK):
        image = Image.fromarray(frame)
        low, size = height - 42 * zoom, 15 * zoom
        chip(image, 12 * zoom, low, name, size=size)
        chip(image, width - 12 * zoom, low, note, right=True, color=color, size=size)
        return image

    yield from [shot(f"Mixed by {row['depth']} turns")] * FPS
    for count, call in enumerate(row["calls"], 1):
        for word in call.split():
            if env.done:
                break
            frame, _, _, _, info = env.step(info["moves"].index(word))
            yield shot(f"Call {count}: {word}")
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The cube regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (2 * FPS)


def film(row, name, path):
    stream = (np.asarray(p).tobytes() for p in pictures(row, name))
    return encode(stream, path, bounds(row["size"]), FPS)


def preview(path, seed=0):
    """The scramble undone, as a small GIF. Models are never given the scramble."""
    env = Rubik()
    _, info = env.reset(seed=seed)
    call = " ".join(info["moves"][move] for move in env.reference())
    row = {"seed": seed, "size": 3, "depth": 25, "calls": [call], "score": 1.0}
    shots = [
        p.quantize(64) for p in pictures(row | {"reason": "solved"}, "Scramble undone")
    ]
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=200, loop=0)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, nargs="?", help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--name", help="label for the model; its id by default")
    parser.add_argument(
        "--preview", type=Path, help="write the reference solve here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "rubik":
            path = args.output / f"{row['variant']}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
