"""Film a saved Jigsaw episode, each piece sliding where it was dragged, and check its grade.

python -m worlds.jigsaw.film evals/jigsaw/gpt-6.3-astra-24-0.json jigsaw.mp4 --name "GPT-6.3 Astra"
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import HEIGHT, WIDTH, Jigsaw

STRIP = 64  # under the table: who is playing and how many joins are made
SIZE = (WIDTH, HEIGHT + STRIP)
FPS = 30
LENGTH = 18  # seconds the drags are fitted into
GREEN, GREY = "#6ee7b7", "#2d3038"


def frame(table, name, facts, env, mouse=None):
    image = Image.new("RGB", SIZE, "#07080a")
    image.paste(Image.fromarray(table), (0, 0))
    d = ImageDraw.Draw(image)
    if mouse is not None:
        x, y = mouse
        d.ellipse((x - 9, y - 9, x + 9, y + 9), outline="#ffffff", width=3)
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#ffffff")
    y = HEIGHT + STRIP // 2
    d.line((0, HEIGHT, WIDTH, HEIGHT), fill=GREY, width=2)
    d.text((20, y), name, font=sans(19, True), fill="#f4f3ee", anchor="lm")
    count = f"{env.pieces - facts['parts']} / {env.pieces - 1} joins"
    d.text((WIDTH - 20, y), count, font=sans(19, True), fill=GREEN, anchor="rm")
    right = WIDTH - 40 - sans(19, True).getlength(f"{env.pieces - 1} / {env.pieces - 1} joins")
    used = f"drag {facts['drags']} of {env.limit}"
    d.text((right, y), used, font=sans(16), fill="#aab0bb", anchor="rm")
    right -= sans(16).getlength(f"drag {env.limit} of {env.limit}") + 20
    left = 40 + sans(19, True).getlength(name)
    if right - left > 80:
        d.rounded_rectangle((left, y - 5, right, y + 5), 5, fill=GREY)
        done = (right - left) * facts["score"]
        if done >= 10:
            d.rounded_rectangle((left, y - 5, left + done, y + 5), 5, fill=GREEN)
    return image


def pictures(record, name):
    """Frames for one saved episode; raises if it no longer grades as it was saved."""
    env = Jigsaw(record["pieces"], record["picture"])
    facts = env.reset(seed=record["seed"])[1]
    facts.pop("statement")
    drags = record["drags"]
    each = min(12, max(2, round(LENGTH * FPS / max(1, len(drags)))))
    yield from [frame(env.render(), name, facts, env)] * FPS
    for drag in drags:
        if facts["success"] or env.drags >= env.limit:
            break
        start, end = np.array(drag[:2]), np.array(drag[2:])
        held = env.under(*drag[:2])
        moved = env.members(held) if held is not None else []
        before, earlier = env.spots.copy(), facts
        facts = env.step(drag)[4]
        after = env.spots.copy()
        for k in range(1, each):
            t = k / each
            env.spots = after.copy()
            env.spots[moved] = np.rint(before[moved] * (1 - t) + after[moved] * t).astype(int)  # fmt: skip
            mouse = start + (end - start) * t
            yield frame(env.render(), name, earlier, env, mouse)
        env.spots = after
        yield frame(env.render(), name, facts, env, end)
    if facts != record["verdict"]:
        raise ValueError(f"Regraded verdict {facts} did not match saved {record['verdict']}")  # fmt: skip
    yield from [frame(env.render(), name, facts, env)] * int(2.5 * FPS)


def label_for(model_id):
    short = model_id.split(":", 1)[-1]
    return re.sub(r"(\d)-(\d)", r"\1.\2", short).replace("-", " ").title()


def film(record, name, path):
    return encode((np.asarray(p).tobytes() for p in pictures(record, name)), path, SIZE, FPS)  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("run", type=Path, help="saved episode JSON from evals/jigsaw/")
    parser.add_argument("output", type=Path, help="output .mp4 path")
    parser.add_argument("--name", help="model label shown under the table")
    args = parser.parse_args()
    record = json.loads(args.run.read_text())
    print(film(record, args.name or label_for(record["model"]), args.output))


if __name__ == "__main__":
    main()
