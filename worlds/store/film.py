"""Film a saved store visit click by click and check it grades as it was recorded.

python -m worlds.store.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.store.film --preview worlds/store/preview.gif
"""

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import HEIGHT, MOVES, WIDTH, Store, solve
from .page import draw

FPS = 2
BAR = 96
SIZE = (WIDTH, HEIGHT + BAR)


def pictures(row, name):
    """Each page the shopper saw, with the brief and the click under it."""
    env = Store()
    _, info = env.reset(seed=row["seed"])

    def shot(note, color=INK):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(draw(env.state()), (0, 0))
        d = ImageDraw.Draw(image)
        for k, line in enumerate(textwrap.wrap(info["brief"], 110)):
            d.text(
                (16, HEIGHT + 18 + k * 22),
                line,
                font=sans(15),
                fill="#c9cbd1",
                anchor="lm",
            )
        d.text((16, HEIGHT + 74), name, font=sans(17, True), fill=INK, anchor="lm")
        d.text(
            (WIDTH - 16, HEIGHT + 74),
            note,
            font=sans(17, True),
            fill=color,
            anchor="rm",
        )
        return image

    yield from [shot("Start")] * (2 * FPS)
    for count, move in enumerate(row["actions"], 1):
        if env.reason != "shopping":
            break
        *_, info = env.step(MOVES.index(move))
        yield from [shot(f"Click {count}: {move}")] * (1 + (move.startswith("open")))
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The visit regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (3 * FPS)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0):
    """The reference shopper, who knows the catalogue, as a small GIF."""
    env = Store()
    env.reset(seed=seed)
    actions = [MOVES[a] for a in solve(env)]
    row = {"seed": seed, "actions": actions, "score": 1.0, "reason": "best order"}
    shots = [p.resize((640, 540)).quantize(128) for p in pictures(row, "Reference")]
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
        "--preview", type=Path, help="write the reference visit here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "store" and "actions" in row:
            print(
                film(row, args.name or row["model"], args.output / f"{row['seed']}.mp4")
            )


if __name__ == "__main__":
    main()
