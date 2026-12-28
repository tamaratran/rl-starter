"""Film a saved shift move by move and check it grades as it was recorded.

python -m worlds.cottagebowl3d.film evals/codex/openai-gpt-6.3-astra.jsonl out/ --name "GPT-6.3 Astra"
python -m worlds.cottagebowl3d.film --preview worlds/cottagebowl3d/preview.gif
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

from . import HEIGHT, MOVES, WIDTH, CottageBowl3D, solve

FPS = 2
BAR = 96
SIZE = (WIDTH, HEIGHT + BAR)


def pictures(row, name):
    """Each picture the cook saw, with the ticket and their last move under it."""
    env = CottageBowl3D(
        walkthrough=row.get("walkthrough", False), **row.get("size", {})
    )
    frame, info = env.reset(seed=row["seed"])

    def shot(note, color=INK, spot=None):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(Image.fromarray(frame), (0, 0))
        d = ImageDraw.Draw(image)
        if spot:
            x, y = spot
            d.ellipse((x - 14, y - 14, x + 14, y + 14), outline="#ff3b6b", width=4)
        ticket = textwrap.wrap(info["brief"], 125)
        if len(ticket) > 2:  # a four-bowl ticket, in smaller lines
            ticket = textwrap.wrap(info["brief"], 135)[:4]
        tall, size = (22, 14) if len(ticket) <= 2 else (14, 12)
        for k, line in enumerate(ticket):
            d.text(
                (16, HEIGHT + (18 if tall == 22 else 10) + k * tall),
                line,
                font=sans(size),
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

    frames = [shot("start")]
    for k, (move, x, y) in enumerate(row["actions"]):
        if env.reason != "cooking":
            break
        move = MOVES.index(move) if isinstance(move, str) else move
        if MOVES[move] == "use":
            frames.append(shot(f"move {k + 1}: use", spot=(x, y)))
        frame, _, _, _, info = env.step((move, x, y))
        frames.append(shot(f"move {k + 1}: {MOVES[move]}"))
    won = info["success"]
    if "score" in row and float(won) != row["score"]:
        raise ValueError(
            f"seed {row['seed']} replays to {info['reason']!r}, not its saved score"
        )
    reason = info["reason"] if env.reason != "cooking" else row.get("reason", "stopped")
    frames += [shot(textwrap.shorten(reason, 70), "#3ecf6e" if won else AMBER)] * (
        FPS * 3
    )
    return frames


def film(rows, out, name):
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in rows:
        frames = [np.asarray(image).tobytes() for image in pictures(row, name)]
        large = "-large" if row.get("size") else ""
        paths.append(out / f"cottagebowl3d-seed{row['seed']}{large}.mp4")
        encode(frames, paths[-1], SIZE, FPS)
    return paths


def preview(path, seed=0):
    env = CottageBowl3D()
    env.reset(seed=seed)
    row = {"seed": seed, "actions": solve(env), "score": 1.0}
    frames = [
        f.resize((480, (HEIGHT + BAR) // 2)) for f in pictures(row, "Reference cook")
    ]
    frames = [f.quantize(64) for f in frames[::2]]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=400, loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", nargs="?")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--name", default="model")
    parser.add_argument("--preview")
    args = parser.parse_args()
    if args.preview:
        preview(args.preview)
    else:
        rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()]
        rows = [
            r
            for r in rows
            if r.get("environment") == "cottagebowl3d" and "actions" in r
        ]
        print(*film(rows, Path(args.out), args.name), sep="\n")
