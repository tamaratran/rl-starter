"""Film a saved spacewalk move by move and check it grades as it was recorded.

python -m worlds.spacewalk3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.spacewalk3d.film --preview worlds/spacewalk3d/preview.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import HEIGHT, MOVES, WIDTH, Spacewalk3D, solve

FPS = 5
BAR = 56
SIZE = (WIDTH, HEIGHT + BAR)


def pictures(row, name):
    """The helmet view after every move, with the move written under it."""
    env = Spacewalk3D(**row.get("size", {}))
    frame, info = env.reset(seed=row["seed"])

    def shot(note, color=INK):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(Image.fromarray(frame), (0, 0))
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
    for count, move in enumerate(row["actions"], 1):
        if env.reason != "on the walk":
            break
        frame, _, _, _, info = env.step(
            MOVES.index(move) if isinstance(move, str) else move
        )
        yield shot(
            f"Move {count}: {MOVES[move] if not isinstance(move, str) else move}"
        )
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The walk regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (2 * FPS)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0):
    """The reference astronaut, who knows where the panel is, as a small GIF."""
    env = Spacewalk3D()
    env.reset(seed=seed)
    row = {"seed": seed, "actions": solve(env), "score": 1.0, "reason": "back inside"}
    shots = [p.resize((480, 348)).quantize(48) for p in pictures(row, "Reference")][::2]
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
        "--preview", type=Path, help="write the reference walk here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "spacewalk3d" and "actions" in row:
            # The larger station's walks share seeds with the small one's.
            stem = f"{row['seed']}-large" if row.get("size") else f"{row['seed']}"
            print(film(row, args.name or row["model"], args.output / f"{stem}.mp4"))


if __name__ == "__main__":
    main()
