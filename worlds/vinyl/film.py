"""Film a saved round: fly down to the turning record, take the photograph, name each groove.

python -m worlds.vinyl.film evals/codex/command-codex-gpt-6.3-astra.jsonl out/ --name "GPT-6.3 Astra"
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import Vinyl, spell
from .photo import PITCH, RPM
from .photo import WIDTH as CUT
from .reader import trace

FPS = 20
WIDTH, HEIGHT, BAR = 960, 560, 40
GREEN, RED, INK = "#7fd49a", "#ff6b6b", "#e8e9ee"
EDGE, LABEL, HOLE = 87.5, 44.0, 3.6  # mm: a 7 inch single, its paper label, its hole
TOP = 24  # pixels above the photograph
LAMP = np.array([-0.45, -0.35, 0.82])


def ease(t):
    return t * t * (3 - 2 * t)


def turntable(eye, aim, angle, spot):
    """The record seen from `eye` looking at `aim`, turned by `angle`, lit by one lamp."""
    eye, aim = np.asarray(eye, float), np.asarray(aim, float)
    ahead = (aim - eye) / np.linalg.norm(aim - eye)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    u = (np.arange(WIDTH) - WIDTH / 2 + 0.5) / (WIDTH / 2) * 0.42
    v = (HEIGHT / 2 - np.arange(HEIGHT) - 0.5) / (WIDTH / 2) * 0.42
    way = ahead + u[None, :, None] * right + v[:, None, None] * up
    way /= np.linalg.norm(way, axis=-1, keepdims=True)
    reach = -eye[2] / np.minimum(way[..., 2], -1e-6)
    at = eye + reach[..., None] * way
    x, y = at[..., 0], at[..., 1]
    r = np.hypot(x, y)
    # The plinth, then the rubber mat, then the record on top.
    shade = np.full(r.shape, 0.16) + 0.02 * np.sin(x * 0.07) * np.sin(y * 0.05)
    shade = np.where(r < 100, 0.07, shade)
    half = LAMP - way
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    # Grooves are tiny ridges round the centre: they flash where the light glances across them.
    along = (-y * half[..., 0] + x * half[..., 1]) / np.maximum(r, 1e-6)
    gloss = np.exp(-((along / 0.09) ** 2)) * half[..., 2] ** 6
    mm = reach * 0.84 / WIDTH  # millimetres one pixel covers
    seen = np.clip((0.05 - mm) / 0.04, 0, 1)  # near enough to tell the grooves apart
    lane = np.abs(((spot[0] - r) / PITCH + 0.5) % 1 - 0.5) * PITCH
    cut = np.where(lane < CUT / 2, 0.25 + 1.6 * (lane / CUT), 1.0)
    vinyl = (0.05 + 0.5 * gloss) * (1 - seen) + (0.42 * cut) * seen
    band = (r > 50) & (r < 85)
    vinyl = np.where(band, vinyl, 0.045 + 0.25 * gloss**3)
    shade = np.where(r < EDGE, vinyl, shade)
    rgb = np.stack([shade * 0.97, shade, shade * 0.96], -1)
    turn = np.arctan2(y, x) - angle
    paper = np.array([0.78, 0.30, 0.16]) * (0.8 + 0.2 * np.cos(turn))[..., None]
    paper = np.where(
        (
            (np.abs(r - 30) < 1.2)
            | ((np.abs(turn % (2 * np.pi) - 1) < 0.5) & (np.abs(r - 22) < 3))
        )[..., None],
        np.array([0.95, 0.9, 0.8]),
        paper,
    )
    rgb = np.where((r < LABEL)[..., None], paper, rgb)
    rgb = np.where((r < HOLE)[..., None], 0.6, rgb)
    near = np.hypot(x - spot[1][0], y - spot[1][1])
    ring = ((np.abs(near - 7) < 0.25 + 1.5 * mm) * (1 - seen))[..., None]
    rgb = rgb * (1 - ring) + np.array([1.0, 0.82, 0.4]) * ring
    rgb *= np.clip(1.15 - np.hypot(u[None, :], v[:, None]) * 0.9, 0, 1)[..., None]
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255))


def page(picture, note, color=INK):
    image = Image.new("RGB", (WIDTH, HEIGHT + BAR), "#141416")
    image.paste(picture)
    d = ImageDraw.Draw(image)
    d.rectangle((0, HEIGHT, WIDTH, HEIGHT + BAR), fill="#171819")
    d.text((16, HEIGHT + BAR / 2), note[0], font=sans(17, True), fill=INK, anchor="lm")
    d.text(
        (WIDTH - 16, HEIGHT + BAR / 2),
        note[1],
        font=sans(17, True),
        fill=color,
        anchor="rm",
    )
    return image


def pictures(row, name):
    count = int(row["variant"].split()[0])
    env = Vinyl(count=count, sharps="all keys" in row["variant"])
    photo, _ = env.reset(seed=row["seed"])
    tune = [env.notes[n] for n in env.tune]
    sent = row.get("notes")
    said = [spell(n) for n in sent] if isinstance(sent, list) else []
    said = said if len(said) == count and all(n in env.notes for n in said) else None
    if float(said == tune) != row["score"]:
        raise ValueError(f"The round regraded as {float(said == tune)}")
    title = f"{name}  ·  a {RPM:g} rpm record, {count} notes"
    spot = (env.radius, (0.0, env.radius))
    start, close = (
        np.array([0.0, -250.0, 150.0]),
        np.array([0.0, env.radius - 0.5, 14.3]),
    )
    steps = 3 * FPS
    for step in range(steps + 1):
        t = ease(step / steps)
        eye = (
            np.array([0, close[1], 0])
            + (start - [0, close[1], 0]) * (close[2] / start[2]) ** t
        )
        eye[1] = start[1] + (close[1] - start[1]) * (1 - (1 - t) ** 2)
        aim = np.array([0.0, env.radius * (1 - (1 - t) ** 3), 0.0])
        angle = -2 * np.pi * RPM / 60 * step / FPS
        last = page(turntable(eye, aim, angle, spot), (title, "The record turning"))
        yield last
    scale = WIDTH / photo.shape[1]
    small = Image.fromarray(photo).resize(
        (WIDTH, round(photo.shape[0] * scale)), Image.Resampling.LANCZOS
    )
    still = Image.new("RGB", (WIDTH, HEIGHT), "#141416")
    still.paste(small, (0, TOP))
    caption = (title, "One photograph, 12 mm across")
    shot, white = page(still, caption), Image.new("RGB", (WIDTH, HEIGHT + BAR), "white")
    for step in range(FPS // 2):  # the shutter
        t = step / (FPS // 2)
        yield Image.blend(Image.blend(last, shot, t), white, 0.5 * (1 - t))
    yield from [shot] * (FPS * 3 // 2)
    if said is None:
        yield from [page(still, (title, row["reason"]), RED)] * (3 * FPS)
        return
    xs, lines = trace(photo)
    draw, right = ImageDraw.Draw(still), 0
    wide = (WIDTH - 32) / count
    floor = TOP + small.height
    for k in range(count):
        good = said[k] == tune[k]
        right += good
        color = GREEN if good else RED
        marked = still.copy()
        pen = ImageDraw.Draw(marked)
        for x in xs[:: max(len(xs) // 400, 1)]:  # run a light along the groove
            y = TOP + lines[k + 1][np.searchsorted(xs, x)] * scale
            pen.ellipse((x * scale - 2, y - 2, x * scale + 2, y + 2), fill=color)
        for image in (draw, pen):
            left = 16 + wide * k
            image.rounded_rectangle(
                (left + 3, floor + 34, left + wide - 3, HEIGHT - 34),
                8,
                fill="#1d1e22",
                outline=color,
                width=2,
            )
            middle = (left + wide / 2, (floor + HEIGHT) / 2)
            size = int(min(wide * 0.36, 44))
            image.text(middle, said[k], font=sans(size, True), fill=color, anchor="mm")
            image.text(
                (middle[0], floor + 18),
                str(k + 1),
                font=sans(14, True),
                fill="#8b8d95",
                anchor="mm",
            )
            if not good:
                image.text(
                    (middle[0], HEIGHT - 17),
                    f"was {tune[k]}",
                    font=sans(15, True),
                    fill=INK,
                    anchor="mm",
                )
        note = f"Groove {k + 1}: {said[k]} " + (
            "is right" if good else f"is wrong, it plays {tune[k]}"
        )
        yield from [page(marked, (title, note), color)] * (FPS * 3 // 4)
    end = f"{right} of {count} notes right: " + ("won" if right == count else "lost")
    yield from [page(still, (title, end), GREEN if right == count else RED)] * (3 * FPS)


def film(row, name, path):
    size = (WIDTH, HEIGHT + BAR)
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, size, FPS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", help="label for the model; its id by default")
    args = parser.parse_args()
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "vinyl":
            clip = args.output / f"{row['variant'].split()[0]}-{row['seed']}.mp4"
            print(film(row, args.name or row["model"], clip))


if __name__ == "__main__":
    main()
