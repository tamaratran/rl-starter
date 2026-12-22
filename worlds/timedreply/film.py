"""Film saved attempts: six clocks start together and each stops when its reply arrived.

python -m worlds.timedreply.film evals/codex/command-codex-gpt-6.3-astra.jsonl out.mp4 --name "GPT-6.3 Astra"
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import grade

FPS = 20
SPEED = 4  # seconds of waiting per second of film
WIDTH, HEIGHT, BAR = 960, 560, 40
GREEN, RED, INK, PAPER = "#2e9e5b", "#d64545", "#1f1f1f", "#f4f1ea"
LEFT, RIGHT = 150, 820


def page(rows, now, span, title, target=25.0, tolerance=1.0):
    image = Image.new("RGB", (WIDTH, HEIGHT + BAR), PAPER)
    d = ImageDraw.Draw(image)

    def x(seconds):
        return LEFT + (RIGHT - LEFT) * min(seconds, span) / span

    d.text((WIDTH / 2, 44), f"{min(now, span):.1f} s", INK, sans(44, True), anchor="mm")
    top, gap = 110, (HEIGHT - 150) / len(rows)
    d.rectangle(
        (x(target - tolerance), top - 12, x(target + tolerance), HEIGHT - 44), "#cfe8d6"
    )
    d.line((x(target), top - 12, x(target), HEIGHT - 44), GREEN, 2)
    d.text(
        (x(target), HEIGHT - 24), f"{target:g} s", GREEN, sans(20, True), anchor="mm"
    )
    for k, row in enumerate(rows):
        y, took = top + gap * k, row["seconds"]
        done = now >= took
        color = (GREEN if row["score"] else RED) if done else "#5a6577"
        d.text((LEFT - 16, y + 18), f"Reply {k + 1}", INK, sans(20), anchor="rm")
        d.rounded_rectangle((LEFT, y, RIGHT, y + 36), 8, "#ffffff", "#c9c4b8")
        if min(now, took) > 0:
            d.rounded_rectangle(
                (LEFT, y, max(x(min(now, took)), LEFT + 10), y + 36), 8, color
            )
        if done:
            d.text(
                (RIGHT + 14, y + 18),
                f"{took:.1f} s",
                color,
                sans(20, True),
                anchor="lm",
            )
    d.rectangle((0, HEIGHT, WIDTH, HEIGHT + BAR), fill="#171819")
    d.text((16, HEIGHT + BAR / 2), title, "#e8e9ee", sans(17, True), anchor="lm")
    won = sum(bool(row["score"]) for row in rows if now >= row["seconds"])
    if all(now >= row["seconds"] for row in rows):
        note = f"{won} of {len(rows)} on time"
        d.text(
            (WIDTH - 16, HEIGHT + BAR / 2), note, "#e8e9ee", sans(17, True), anchor="rm"
        )
    return image


def pictures(rows, name):
    for row in rows:
        if grade(row["seconds"])[0] != row["score"]:
            raise ValueError("An attempt regraded differently")
    longest = max(row["seconds"] for row in rows)
    span = max(40.0, np.ceil(longest / 10) * 10)
    title = f"{name}  ·  make the reply take 25 seconds  ·  {SPEED}x speed"
    for step in range(int(min(longest, span) / SPEED * FPS) + 2):
        yield page(rows, step * SPEED / FPS, span, title)
    yield from [page(rows, longest + 1, span, title)] * (3 * FPS)


def film(rows, name, path):
    size = (WIDTH, HEIGHT + BAR)
    return encode(
        (np.asarray(p).tobytes() for p in pictures(rows, name)), path, size, FPS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("runs", type=Path, help="a model's .jsonl")
    parser.add_argument("output", type=Path, help="the .mp4 to write")
    parser.add_argument("--name", help="label for the model; its id by default")
    args = parser.parse_args()
    rows = map(json.loads, args.runs.read_text().splitlines())
    rows = [row for row in rows if row["environment"] == "timedreply"]
    if not rows:
        raise SystemExit("No saved rounds match")
    print(film(rows, args.name or rows[0]["model"], args.output))


if __name__ == "__main__":
    main()
