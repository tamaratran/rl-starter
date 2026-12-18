"""Film a saved run at the speed it was played and check it grades as it was recorded.

python -m worlds.labyrinth.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.labyrinth.film --preview worlds/labyrinth/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import DT, HEIGHT, WIDTH, Labyrinth, solve, ticks
from .scene import draw

FPS = 10
BAR = 56
SIZE = (WIDTH, HEIGHT + BAR)
CHUNK = round(1 / FPS / DT)


def pictures(row, name):
    """The board ten times a second, with the tilt being held written under it."""
    env = Labyrinth()
    _, info = env.reset(seed=row["seed"])

    def shot(note, color=INK):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(draw(env.state()), (0, 0))
        d = ImageDraw.Draw(image)
        d.text((16, HEIGHT + 28), name, font=sans(17, True), fill=INK, anchor="lm")
        d.text(
            (WIDTH - 16, HEIGHT + 28),
            note,
            font=sans(17, True),
            fill=color,
            anchor="rm",
        )
        return image

    yield from [shot("Start")] * FPS
    for count, (right, toward, seconds) in enumerate(row["actions"], 1):
        left = ticks(seconds)
        note = f"Command {count}: right {right:+.2f}, toward {toward:+.2f}, {seconds:.2f} s"
        while left and env.reason == "rolling":
            run = left if left < 2 * CHUNK else CHUNK
            left -= run
            *_, info = env.step((right, toward, run * DT))
            yield shot(note)
        if env.reason != "rolling":
            break
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The run regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (2 * FPS)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0):
    """The reference player, who knows the maze, as a small GIF."""
    env = Labyrinth()
    env.reset(seed=seed)
    row = {
        "seed": seed,
        "actions": solve(env),
        "score": 1.0,
        "reason": "reached the goal",
    }
    shots = [p.resize((480, 348)).quantize(64) for p in pictures(row, "Reference")][::2]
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
        "--preview", type=Path, help="write the reference run here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "labyrinth" and "actions" in row:
            print(
                film(row, args.name or row["model"], args.output / f"{row['seed']}.mp4")
            )


if __name__ == "__main__":
    main()
