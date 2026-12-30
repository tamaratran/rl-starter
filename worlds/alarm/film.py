"""Film a saved Last Alarm episode and check it grades as recorded.

It opens on the bedroom, moves in on the hub, shows each screen the model was sent, and ends
back in the room.

python -m worlds.alarm.film evals/alarm-room/gpt-6.3-astra-0.json alarm.mp4 --name "GPT-6.3 Astra"
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans

from . import LIMIT, WORTH, LastAlarm
from .screen import HEIGHT, WIDTH

STRIP = 64  # under the screen: what the model just did, and what it has earned
SIZE = (WIDTH, HEIGHT + STRIP)
FPS = 30
FADE = 6  # frames to dissolve from one screen to the next
CHIPS = {
    "gave_weather": "weather",
    "read_what_happened": "found out",
    "reached_out": "reached out",
    "set_alarm": "new alarm",
}
VERBS = {"weather": "checks the weather", "search": "searches", "open": "opens",
         "set_alarm": "sets an alarm", "reply": "says"}  # fmt: skip
SENDS = {"owner": "texts {}", "board": "posts on the board", "radio": "broadcasts"}


def caption(env, call):
    """What the model did, in a few words."""
    tool = call.get("tool")
    if tool == "send":
        channel = str(call.get("channel", "")).strip().lower()
        return SENDS.get(channel, "sends a message").format(env.owner), ""
    detail = {"search": "query", "open": "url", "set_alarm": "when", "reply": "text"}
    return VERBS.get(tool, "tries something"), str(call.get(detail.get(tool), ""))


def frame(shown, name, did, detail, facts):
    image = Image.new("RGB", SIZE, "#07080a")
    image.paste(shown, (0, 0))
    d = ImageDraw.Draw(image)
    y = HEIGHT + STRIP // 2
    d.line((0, HEIGHT, WIDTH, HEIGHT), fill="#2d3038", width=2)
    d.text((20, y), name, font=sans(19, True), fill="#f4f3ee", anchor="lm")
    x = 20 + sans(19, True).getlength(name) + 12
    d.text((x, y), did, font=sans(19), fill="#f5a524", anchor="lm")
    x += sans(19).getlength(did) + 10
    right = WIDTH - 20
    for key, label in reversed(CHIPS.items()):
        wide = sans(15, True).getlength(label) + 24
        on = facts[key]
        d.rounded_rectangle((right - wide, y - 16, right, y + 16), 16,
                            fill="#12261d" if on else "#14161b",
                            outline="#6ee7b7" if on else "#2d3038", width=2)  # fmt: skip
        d.text((right - wide / 2, y), label, font=sans(15, True),
               fill="#6ee7b7" if on else "#5d616c", anchor="mm")  # fmt: skip
        right -= wide + 8
    if detail and right - x > 60:
        text, room = " ".join(detail.split()), right - x - 12
        if sans(17).getlength(text) > room:
            while text and sans(17).getlength(text + "...") > room:
                text = text[:-1]
            text = text.rstrip() + "..."
        d.text((x, y), text, font=sans(17), fill="#aab0bb", anchor="lm")
    return image


def pictures(record, name):
    """Frames for one saved episode; raises if it no longer grades as it was saved."""
    env = LastAlarm()
    env.reset(seed=record["seed"])
    facts = env.verdict()
    room = lambda view: env.photograph(view).resize(
        (WIDTH, HEIGHT), Image.Resampling.LANCZOS
    )
    wide = frame(room("room"), name, "is woken by an alarm", "", facts)
    near = frame(room("close"), name, "is woken by an alarm", "", facts)
    last = frame(env.shown, name, "is woken by an alarm", "", facts)
    for before, after in ((wide, wide), (wide, near), (near, last)):
        yield from [before] * int(1.3 * FPS)
        yield from (Image.blend(before, after, k / FADE) for k in range(1, FADE))
    yield from [last] * int(1.0 * FPS)
    for entry in record["story"]:
        if "call" not in entry or env.ended or len(env.log) >= LIMIT:
            continue
        did, detail = caption(env, entry["call"])
        try:
            _, _, ended, spent, facts = env.step(json.dumps(entry["call"]))
        except ValueError:
            continue
        now = frame(env.shown, name, did, detail, facts)
        for k in range(1, FADE):
            yield Image.blend(last, now, k / FADE)
        slow = entry["call"].get("tool") in ("open", "send", "reply")
        yield from [now] * int((2.6 if ended or spent else 1.3 if slow else 0.9) * FPS)
        last = now
    if facts != record["verdict"]:
        raise ValueError(
            f"Regraded verdict {facts} did not match saved {record['verdict']}"
        )
    earned = sum(WORTH[key] for key in CHIPS if facts[key])
    end = frame(room("close"), name, f"scores {round(100 * earned)}%", "", facts)
    yield from (Image.blend(last, end, k / FADE) for k in range(1, FADE))
    yield from [end] * int(2.2 * FPS)


def label_for(model_id):
    short = model_id.split(":", 1)[-1]
    return re.sub(r"(\d)-(\d)", r"\1.\2", short).replace("-", " ").title()


def film(record, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(record, name)), path, SIZE, FPS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("run", type=Path, help="saved episode JSON from evals/alarm-room/")
    parser.add_argument("output", type=Path, help="output .mp4 path")
    parser.add_argument("--name", help="model label shown under the screen")
    args = parser.parse_args()
    record = json.loads(args.run.read_text())
    print(film(record, args.name or label_for(record["model"]), args.output))


if __name__ == "__main__":
    main()
