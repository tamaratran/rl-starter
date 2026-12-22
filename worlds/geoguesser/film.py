"""Film saved rounds: each photo, then the country the model named and the right one.

python -m worlds.geoguesser.film evals/codex/command-codex-gpt-6.3-astra.jsonl out.mp4 --name "GPT-6.3 Astra"
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import HERE, Geoguesser, replay

FPS = 20
WIDTH, HEIGHT, BAR = 960, 560, 40
GREEN, RED = "#7fd49a", "#ff6b6b"


def page(photo, title, note="", color="#e8e9ee", banner=None):
    image = Image.new("RGB", (WIDTH, HEIGHT + BAR), "#111111")
    small = photo.copy()
    small.thumbnail((WIDTH, HEIGHT))
    image.paste(small, ((WIDTH - small.width) // 2, (HEIGHT - small.height) // 2))
    d = ImageDraw.Draw(image, "RGBA")
    if banner:
        d.rectangle((0, HEIGHT - 86, WIDTH, HEIGHT), (17, 17, 17, 215))
        d.text((WIDTH / 2, HEIGHT - 43), banner, color, sans(38, True), anchor="mm")
    d.rectangle((0, HEIGHT, WIDTH, HEIGHT + BAR), fill="#171819")
    d.text((16, HEIGHT + BAR / 2), title, "#e8e9ee", sans(17, True), anchor="lm")
    d.text((WIDTH - 16, HEIGHT + BAR / 2), note, color, sans(17, True), anchor="rm")
    return image


def pictures(row, name):
    env = Geoguesser(room=row["variant"])
    env.reset(seed=row["seed"])
    score, verdict = replay(row["seed"], row["variant"], row.get("guess"))
    if score != row["score"]:
        raise ValueError(f"The round regraded as {score}")
    photo = Image.open(HERE / "photos" / f"{env.photo['id']}.jpg")
    title = f"{name}  ·  which country is this {row['variant']} in?"
    yield from [page(photo, title)] * (2 * FPS)
    guess = verdict.get("guess") or str(row.get("guess"))
    if len(guess) > 24:
        guess = "no country named"
    yield from [page(photo, title, banner=f"{guess}?")] * FPS
    if score:
        banner, note, color = f"{guess}: right", "right country", GREEN
    else:
        right = env.photo["country"]
        banner, color = f"{guess}: no, {right}", RED
        note = verdict["reason"]
    yield from [page(photo, title, note, color, banner)] * (2 * FPS)


def film(rows, name, path):
    size = (WIDTH, HEIGHT + BAR)
    shots = (np.asarray(p).tobytes() for row in rows for p in pictures(row, name))
    return encode(shots, path, size, FPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("runs", type=Path, help="a model's .jsonl")
    parser.add_argument("output", type=Path, help="the .mp4 to write")
    parser.add_argument("--name", help="label for the model; its id by default")
    parser.add_argument("--room", default="kitchen")
    args = parser.parse_args()
    rows = map(json.loads, args.runs.read_text().splitlines())
    rows = [
        row
        for row in rows
        if row["environment"] == "geoguesser" and row["variant"] == args.room
    ]
    if not rows:
        raise SystemExit("No saved rounds match")
    print(film(rows, args.name or rows[0]["model"], args.output))


if __name__ == "__main__":
    main()
