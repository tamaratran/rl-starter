"""Film a saved run at the speed it was played and check it grades as it was recorded.

python -m worlds.labyrinth.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.labyrinth.film --preview worlds/labyrinth/preview.gif
python -m worlds.labyrinth.film --line-preview worlds/labyrinth/line.gif
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import DT, HEIGHT, WIDTH, Labyrinth, line, solve, ticks

FPS = 10
BAR = 56
SIZE = (WIDTH, HEIGHT + BAR)
SMOOTH = 25  # the line board is filmed at this rate


def board(row):
    """The board a saved run was played on, and the rate to film it at."""
    if row.get("environment") == "labyrinth-line":
        return line.LabyrinthLine(length=row["variant"].split()[0]), SMOOTH
    return Labyrinth(**row.get("size", {})), FPS


def pictures(row, name):
    """The board as the run is replayed, with the tilt being held written under it."""
    env, fps = board(row)
    chunk = round(1 / fps / DT)
    _, info = env.reset(seed=row["seed"])
    picture = env.render
    env.render = lambda: None

    def shot(note, color=INK):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(Image.fromarray(picture()), (0, 0))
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

    yield from [shot("Start")] * fps
    for count, (right, toward, seconds) in enumerate(row["actions"], 1):
        left = ticks(seconds)
        note = f"Command {count}: right {right:+.2f}, toward {toward:+.2f}, {seconds:.2f} s"
        while left and env.reason == "rolling":
            run = left if left < 2 * chunk else chunk
            left -= run
            if isinstance(env, Labyrinth):
                *_, info = env.step((right, toward, run * DT))
            else:
                env.roll((right, toward), run)
                info = env.info()
            yield shot(note)
        if env.reason != "rolling":
            break
    score = info.get("progress", float(info["success"]))
    if abs(score - row["score"]) > 1e-9:
        raise ValueError(f"The run regraded as {score}, saved as {row['score']}")
    end = row["reason"].capitalize()
    if "progress" in info:
        end += f", {info['progress']:.0%} of the line"
    end = shot(end, "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (2 * fps)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)),
        path,
        SIZE,
        board(row)[1],
    )


def reference(seed=0, length="short"):
    """The reference player's run on a line board, as a saved row."""
    env = line.LabyrinthLine(length=length)
    env.render = lambda: None
    env.reset(seed=seed)
    return {
        "environment": "labyrinth-line",
        "variant": f"{length} line",
        "seed": seed,
        "actions": line.solve(env),
        "score": 1.0,
        "reason": "reached the goal",
    }


def line_preview(path, seed=0):
    """The reference player on a short line board, as a small GIF."""
    shots = [
        p.resize((384, 278), Image.LANCZOS).quantize(48, dither=Image.Dither.NONE)
        for p in list(pictures(reference(seed), "Reference"))[::3]
    ]
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=120, loop=0)
    return path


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
    parser.add_argument(
        "--line-preview", type=Path, help="write the line board's reference run here"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    if args.line_preview:
        return print(line_preview(args.line_preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] in ("labyrinth", "labyrinth-line") and "actions" in row:
            name = f"{row['seed']}.mp4"
            if row.get("size"):  # the larger board shares seeds with the small one
                name = f"large-{name}"
            if row["environment"] == "labyrinth-line":
                name = f"{row['variant'].split()[0]}-{name}"
            print(film(row, args.name or row["model"], args.output / name))


if __name__ == "__main__":
    main()
