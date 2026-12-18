"""Film a saved shop move by move and check it grades as it was recorded.

python -m worlds.grocery3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.grocery3d.film --preview worlds/grocery3d/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np

from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip

from . import HEIGHT, MOVES, WIDTH, Grocery3D, solve
from .scene import draw

FPS = 12
SIZE = (WIDTH, HEIGHT)


def pictures(row, name):
    """Glide along the lanes one command at a time, then hold the verdict."""
    env = Grocery3D()
    _, info = env.reset(seed=row["seed"])

    def shot(x, note, color=INK):
        image = draw(env.state() | {"x": x})
        chip(image, 12, 12, name, size=17)
        chip(image, WIDTH - 12, 12, note, right=True, color=color, size=17)
        return image

    yield from [shot(env.at, "Start")] * FPS
    for count, move in enumerate(row["actions"], 1):
        was = env.at
        *_, info = env.step(MOVES.index(move))
        note = f"Command {count}: {move}"
        for part in np.linspace(0, 1, 7)[1:] if env.at != was else ():
            yield shot(was + (env.at - was) * part, note)
        yield from [shot(env.at, note)] * (FPS // 2)
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The shop regraded as {info['success']}, saved as {row['score']}"
        )
    verdict = row["reason"].capitalize()
    if info["joined"]:
        verdict = f"Joined lane {info['joined']}: {row['reason']}"
    end = shot(env.at, verdict, "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (FPS * 2)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0):
    """The reference shopper, who knows every wait, as a small GIF."""
    env = Grocery3D()
    env.reset(seed=seed)
    actions = [MOVES[a] for a in solve(env)]
    row = {"seed": seed, "actions": actions, "score": 1.0, "reason": "fastest lane"}
    shots = [p.resize((480, 270)).quantize(96) for p in pictures(row, "Reference")]
    shots[0].save(
        path, save_all=True, append_images=shots[1:], duration=1000 // FPS, loop=0
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, nargs="?", help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--name", help="label for the model; its id by default")
    parser.add_argument(
        "--preview", type=Path, help="write the reference shop here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "grocery3d" and "actions" in row:
            path = args.output / f"{row['seed']}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
