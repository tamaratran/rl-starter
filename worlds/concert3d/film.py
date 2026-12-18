"""Film a walk through the crowd and check it grades as it was recorded.

python -m worlds.concert3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.concert3d.film --preview worlds/concert3d/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np

from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip

from . import HEIGHT, WIDTH, Concert3D
from .scene import draw
from .solver import solve

FPS = 20
SCALE = 1.5
SIZE = (round(WIDTH * SCALE), round(HEIGHT * SCALE))


def pictures(row, name):
    """Labelled views along one walk, then the verdict held for a second and a half."""
    env = Concert3D()
    _, info = env.reset(seed=row["seed"])

    def shot(state, note, color=INK):
        image = draw(state).resize(SIZE)
        chip(image, 12, 12, f"Find the {info['friend']}", size=17)
        chip(image, SIZE[0] - 12, 12, name, right=True, size=17)
        chip(image, SIZE[0] - 12, SIZE[1] - 44, note, right=True, color=color, size=17)
        return image

    state = env.state()
    for count, action in enumerate(row["actions"], 1):
        trace = [state]
        *_, info = env.step(action, trace)
        for state in trace[1::3] or trace:
            yield shot(state, f"Command {count}")
        state = env.state()
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The walk regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(
        state, row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER
    )
    yield from [end] * (FPS * 3 // 2)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0):
    """The reference walk, which knows where everyone stands, as a small GIF."""
    env = Concert3D()
    env.reset(seed=seed)
    row = {"seed": seed, "actions": solve(env), "score": 1.0, "reason": env.reason}
    shots = [
        p.resize((480, 270)).quantize(96) for p in pictures(row, "Reference walk")
    ][::2]
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=100, loop=0)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, nargs="?", help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--name", help="label for the model; its id by default")
    parser.add_argument(
        "--preview", type=Path, help="write the reference walk here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "concert3d":
            path = args.output / f"{row['seed']}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
