"""Film a saved stay move by move and check it grades as it was recorded.

python -m worlds.hotelroom.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.hotelroom.film --preview worlds/hotelroom/preview.gif
"""

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds import walkthrough
from worlds.dockyard3d.film import encode
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK

from . import HEIGHT, MOVES, WIDTH, HotelRoom, solve
from .scene import draw

FPS = 2
QUAKE_FPS = 8  # an earthquake round is filmed in step with its shaking
BAR = 96
SIZE = (WIDTH, HEIGHT + BAR)


def pictures(row, name):
    """Each wall the guest saw, with what they brought and their last move under it."""
    env = HotelRoom(**row.get("size", {}))
    _, info = env.reset(seed=row["seed"])

    def shot(note, color=INK, at=None):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(draw(env.state()), (0, 0))
        d = ImageDraw.Draw(image)
        if at:
            x, y = at
            d.ellipse((x - 14, y - 14, x + 14, y + 14), outline="#ff3b6b", width=4)
        for k, line in enumerate(
            textwrap.wrap(info["brief"].partition(". ")[0] + ".", 125)[:2]
        ):
            d.text(
                (16, HEIGHT + 18 + k * 22),
                line,
                font=sans(14),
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
    for count, (move, x, y) in enumerate(row["actions"], 1):
        if env.reason != "packing":
            break
        if move == "take":
            yield shot(f"Move {count}: take", at=(x, y))
        *_, info = env.step((MOVES.index(move), x, y))
        yield shot(f"Move {count}: {move}")
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The stay regraded as {info['success']}, saved as {row['score']}"
        )
    end = shot(row["reason"].capitalize(), "#a7dbb5" if info["success"] else AMBER)
    yield from [end] * (3 * FPS)


def shaking(row, name):
    """An earthquake round as it was seen, with the hidden grade shown at the end."""
    from worlds.earthquake import MOVES as QUAKE_MOVES
    from worlds.earthquake import Earthquake

    env = Earthquake(quake=row["variant"] == "shaking")
    frame, info = env.reset(seed=row["seed"])
    brief = textwrap.wrap(info["brief"].partition(". ")[0] + ".", 125)[:2]

    def shot(note, color=INK, at=None):
        image = Image.new("RGB", SIZE, "#171819")
        image.paste(Image.fromarray(frame), (0, 0))
        d = ImageDraw.Draw(image)
        if at:
            x, y = at
            d.ellipse((x - 14, y - 14, x + 14, y + 14), outline="#ff3b6b", width=4)
        for k, line in enumerate(brief):
            d.text(
                (16, HEIGHT + 18 + k * 22),
                line,
                font=sans(14),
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

    hold = QUAKE_FPS // FPS
    yield from [shot("Start")] * (2 * QUAKE_FPS)
    for count, (move, x, y) in enumerate(row["actions"], 1):
        if env.reason != "packing":
            break
        if move == "take":
            yield from [shot(f"Move {count}: take", at=(x, y))] * (2 * hold)
        last, *_, info = env.step((QUAKE_MOVES.index(move), x, y))
        if (
            env.shaking and walkthrough.enabled
        ):  # the things in the room move between pictures
            for k in range(1, 6):
                frame = env.render(k / 6)
                yield shot(f"Move {count}: {move}")
            frame = last
            yield shot(f"Move {count}: {move}")
        else:
            frame = last
            yield from [shot(f"Move {count}: {move}")] * (2 * hold)
    if float(info.get("score", 0.0)) != row["score"]:
        raise ValueError(
            f"The round regraded as {info.get('score')}, saved as {row['score']}"
        )
    end = shot(
        f"{row['reason'].capitalize()}: {row['score']:g}",
        "#a7dbb5" if row["score"] == 1 else AMBER,
    )
    yield from [end] * (3 * QUAKE_FPS)


def film(row, name, path):
    shots = shaking if row.get("environment") == "earthquake" else pictures
    fps = QUAKE_FPS if shots is shaking else FPS
    return encode((np.asarray(p).tobytes() for p in shots(row, name)), path, SIZE, fps)


def preview(path, seed=0):
    """The reference guest, who knows what is theirs, as a small GIF."""
    env = HotelRoom()
    env.reset(seed=seed)
    actions = [(MOVES[move], x, y) for move, x, y in solve(env)]
    row = {
        "seed": seed,
        "actions": actions,
        "score": 1.0,
        "reason": "packed everything",
    }
    shots = [p.resize((640, 490)).quantize(128) for p in pictures(row, "Reference")]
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
        "--preview", type=Path, help="write the reference stay here instead"
    )
    args = parser.parse_args()
    if args.preview:
        return print(preview(args.preview))
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "hotelroom" and "actions" in row:
            stem = f"{row['seed']}-large" if row.get("size") else f"{row['seed']}"
            print(film(row, args.name or row["model"], args.output / f"{stem}.mp4"))
        if row["environment"] == "earthquake" and "actions" in row:
            clip = args.output / f"{row['variant']}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], clip))


if __name__ == "__main__":
    main()
