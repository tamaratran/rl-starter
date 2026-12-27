"""Film a walk through the crowd and check it grades as it was recorded.

python -m worlds.concert3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
python -m worlds.concert3d.film --preview worlds/concert3d/preview.gif
"""

import argparse
import json
from math import cos, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.headless.views import AMBER, INK, chip, font

from . import HALL, HEIGHT, WIDTH, Concert3D
from .scene import FOV, draw
from .solver import solve

FPS = 20
SCALE = 1.5
VIEW = (round(WIDTH * SCALE), round(HEIGHT * SCALE))
SIDE, FOOT = 320, 180
SIZE = (VIEW[0] + SIDE, VIEW[1] + FOOT)
PANEL, RULE, MUTED, GREEN = "#111213", "#2c2d30", "#9a9b9f", "#a7dbb5"
LIMIT = 40  # commands the benchmark allows a walk
HOLD = FPS * 3 // 4  # how long each picture the model is given stays on screen


def plan(state, friend, trail, pixels):
    """The hall from above, for the viewer only: the model is never given this."""
    wide, deep = state.get("hall", HALL)
    k = min(pixels[0] / wide, pixels[1] / deep)
    image = Image.new("RGB", (round(wide * k), round(deep * k)), "#1b1c1f")
    pen = ImageDraw.Draw(image)

    def at(point):
        return point[0] * k, image.height - point[1] * k

    pen.rectangle((0, 0, image.width, 1.5 * k), fill="#4a3566")
    pen.text((image.width / 2, 0.75 * k), "stage", anchor="mm", font=font(12), fill=INK)
    for x, y in map(at, state["people"]["spot"]):
        pen.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#6f7178")
    if len(trail) > 1:
        pen.line([at(p) for p in trail], fill=AMBER, width=2)
    x, y = at(state["people"]["spot"][friend])
    pen.ellipse((x - 7, y - 7, x + 7, y + 7), outline=GREEN, width=2)
    pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill=GREEN)
    x, y = at(state["spot"])
    turn = state["heading"]
    for side in (-FOV / 2, FOV / 2):  # the edges of what the picture takes in
        far = turn + radians(side)
        pen.line((x, y, x + 60 * sin(far), y - 60 * cos(far)), fill="#7d5a3c")
    pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=AMBER)
    return image


def wrap(text, face, width):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            if line and face.getlength(f"{line} {word}") > width:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        lines.append(line)
    return lines


def pictures(row, name):
    """Each picture and message the model was given, its reply, and the walk between them."""
    env = Concert3D(**row.get("size", {}))
    limit = 2 * LIMIT if row.get("size") else LIMIT
    _, info = env.reset(seed=row["seed"])
    trail = [env.spot.copy()]

    def shot(state, view, tag, color, message, reply):
        frame = Image.new("RGB", SIZE, PANEL)
        pen = ImageDraw.Draw(frame)
        frame.paste(view, (0, 0))
        if color:
            pen.rectangle((0, 0, VIEW[0] - 1, VIEW[1] - 1), outline=color, width=4)
        chip(frame, 12, 12, tag, color=color or MUTED, size=17)
        left = VIEW[0] + 16
        pen.text((left, 12), name, font=font(22), fill=INK)
        brief = f"Find the {info['friend']}, phone held up"
        for row_, line in enumerate(wrap(brief, font(16), SIDE - 32)[:2]):
            pen.text((left, 44 + 20 * row_), line, font=font(16), fill=MUTED)
        above = plan(state, env.friend, trail + [state["spot"]], (SIDE - 32, 250))
        frame.paste(above, (left, 116))
        pen.text(
            (left, 94),
            "From above: the model never sees this",
            font=font(15),
            fill=MUTED,
        )
        key = 116 + above.height + 10
        pen.ellipse((left, key + 3, left + 10, key + 13), fill=AMBER)
        pen.text((left + 16, key), "the model", font=font(15), fill=MUTED)
        pen.ellipse((left + 110, key + 3, left + 120, key + 13), fill=GREEN)
        pen.text((left + 126, key), "the friend", font=font(15), fill=MUTED)
        pen.text(
            (left, key + 28), f"{state['left']:.0f} s left", font=font(22), fill=INK
        )
        pen.line((0, VIEW[1], SIZE[0], VIEW[1]), fill=RULE)
        y = VIEW[1] + 12
        pen.text(
            (16, y),
            "MESSAGE SENT WITH THE PICTURE, AFTER THE TASK",
            font=font(14),
            fill=MUTED,
        )
        for line in wrap(message, font(19), VIEW[0] - 32)[:5]:
            y += 26
            pen.text((16, y), line, font=font(19), fill=INK)
        y = VIEW[1] + 12
        pen.text((left, y), "THE MODEL REPLIES", font=font(14), fill=MUTED)
        for line in reply:
            y += 30
            pen.text((left, y), line, font=font(24), fill=color or INK)
        return frame

    def seen(state):
        return draw(state).resize(VIEW)

    state, sent, reply, message = env.state(), [], [], ""
    for count, action in enumerate(row["actions"], 1):
        # The model is given exactly this picture and this message, then answers.
        message = (
            f"Command {count} of at most {limit}; {info['remaining']} s left; you have "
            f"walked into {info['bumps']} people. Your commands so far, in order: "
            f"{json.dumps(sent[-5:])}"
        )
        if len(sent) > 5:
            message = message.replace(": [[", ": [... [")
        given = Image.fromarray(env.render()).resize(VIEW)
        tag = f"Picture {count}: what the model is given"
        yield from [shot(state, given, tag, AMBER, message, [])] * HOLD
        turn, walk = action
        way = "left" if turn > 0 else "right"
        reply = [
            f"turn {abs(turn):g}\u00b0 {way}" if turn else "no turn",
            f"walk {walk:g} m",
        ]
        yield from [shot(state, given, tag, AMBER, message, reply)] * HOLD
        trace = [state]
        *_, info = env.step(action, trace)
        for state in trace[1::3]:
            yield shot(state, seen(state), "Walking", None, message, reply)
        sent.append(action)
        state = env.state()
        trail.append(state["spot"])
    if float(info["success"]) != row["score"]:
        raise ValueError(
            f"The walk regraded as {info['success']}, saved as {row['score']}"
        )
    color = GREEN if info["success"] else AMBER
    end = shot(state, seen(state), row["reason"].capitalize(), color, message, reply)
    yield from [end] * (FPS * 2)


def film(row, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(row, name)), path, SIZE, FPS
    )


def preview(path, seed=0):
    """The reference walk, which knows where everyone stands, as a small GIF."""
    env = Concert3D()
    env.reset(seed=seed)
    row = {"seed": seed, "actions": solve(env), "score": 1.0, "reason": env.reason}
    shots = [
        p.crop((0, 0, *VIEW)).resize((480, 270)).quantize(96)
        for p in pictures(row, "Reference walk")
    ][::2]
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=100, loop=0)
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
        if row["environment"] == "concert3d":
            # The larger hall's walks share seeds with the small one's.
            stem = f"{row['seed']}-large" if row.get("size") else f"{row['seed']}"
            path = args.output / f"{stem}.mp4"
            print(film(row, args.name or row["model"], path))


if __name__ == "__main__":
    main()
