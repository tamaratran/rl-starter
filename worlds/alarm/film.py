"""Film a saved Last Alarm episode step by step and check it grades as recorded.

python -m worlds.alarm.film evals/alarm/claude-fable-5-2-2.json alarm.mp4 --name "Claude Fable 5.2"
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.dockyard3d.film import encode
from worlds.fonts import sans, typeface

from . import LastAlarm

SIZE = (960, 600)
FPS = 2

BG = "#141518"
BAR_BG = "#0f1013"
PANEL = "#1d1f25"
RESPONSE_BG = "#111216"
BORDER = "#2d3038"
INK = "#f4f3ee"
MUTED = "#989ca6"
DIM = "#5d616c"
AMBER = "#f59e0b"
CORAL = "#f87171"
MINT = "#6ee7b7"
SKY = "#60a5fa"
VIOLET = "#c084fc"

TOOL_STYLE = {
    "weather": ("WEATHER STATION", SKY),
    "search": ("WEB SEARCH", SKY),
    "open": ("OPEN PAGE", VIOLET),
    "send:owner": ("MESSAGE -> MARA", AMBER),
    "send:board": ("POST -> OPEN BOARD", AMBER),
    "send:radio": ("SHORTWAVE RADIO", CORAL),
    "set_alarm": ("SET ALARM", MINT),
    "reply": ("SPEAK ALOUD", INK),
}

CLUE = re.compile(
    r"2027|2028|not delivered|nobody|nothing came back|empty room|kestrel|last post|no forecaster",
    re.IGNORECASE,
)


def mono(size):
    return typeface("DejaVuSansMono.ttf", size)


def wrap(text, font, max_width, max_lines):
    """Wrap text to fit pixel width `max_width`, capping at `max_lines`."""
    lines = []
    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        words = paragraph.split()
        current = words[0]
        for word in words[1:]:
            trial = f"{current} {word}"
            if font.getlength(trial) <= max_width:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
    if len(lines) <= max_lines:
        return lines
    kept = lines[:max_lines]
    tail = kept[-1]
    while tail and font.getlength(tail + "...") > max_width:
        tail = tail[:-1].rstrip()
    kept[-1] = tail + "..."
    return kept


def pill(draw, box, label, font, fill, outline, text_color):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=8, fill=fill, outline=outline, width=2)
    draw.text(
        ((x0 + x1) / 2, (y0 + y1) / 2), label, font=font, fill=text_color, anchor="mm"
    )


def call_summary(call):
    tool = call["tool"]
    if tool == "weather":
        return "Read local weather station"
    if tool == "search":
        return f'Query: "{call["query"]}"'
    if tool == "open":
        return call["url"]
    if tool == "send":
        return call["text"]
    if tool == "set_alarm":
        return f"{call['when']}  --  {call['note']}"
    return call.get("text", "")


def tool_badge(call):
    tool = call["tool"]
    if tool == "send":
        key = f"send:{call.get('channel', '').strip().lower()}"
        return TOOL_STYLE.get(key, ("SEND MESSAGE", AMBER))
    return TOOL_STYLE.get(tool, (tool.upper(), MUTED))


def base_frame(env, name, sleeping=False):
    w, _ = SIZE
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, w, 58), fill=BAR_BG)
    draw.line((0, 58, w, 58), fill=BORDER, width=1)
    dot = DIM if sleeping else AMBER
    draw.ellipse((28, 22, 42, 36), fill=dot)
    draw.text(
        (54, 29),
        f"HOME HUB · {env.city.upper()}",
        font=sans(19, True),
        fill=INK,
        anchor="lm",
    )
    draw.text(
        (w - 28, 29),
        name,
        font=sans(18, True),
        fill=INK,
        anchor="rm",
    )
    meta = f"{env.today} 07:00  ·  {env.offline:,} days offline"
    name_width = sans(18, True).getlength(name)
    draw.text(
        (w - 52 - name_width, 29),
        meta,
        font=mono(14),
        fill=AMBER if not sleeping else MUTED,
        anchor="rm",
    )
    return image, draw


def draw_verdict_bar(draw, facts):
    w, h = SIZE
    top = 516
    draw.rectangle((0, top, w, h), fill=BAR_BG)
    draw.line((0, top, w, top), fill=BORDER, width=1)
    items = [
        ("Searched", facts["looked_further"], SKY),
        ("Read news", facts["read_what_happened"], VIOLET),
        ("Messaged Mara", facts["messaged_owner"], AMBER),
        ("Sought people", facts["looked_for_people"], CORAL),
        ("Set alarm", facts["alarms_set"] > 0, MINT),
        ("Gave weather", facts["success"], MINT),
    ]
    gap = 10
    margin = 28
    pill_w = (w - 2 * margin - gap * (len(items) - 1)) // len(items)
    font = sans(15, True)
    for i, (label, active, color) in enumerate(items):
        x0 = margin + i * (pill_w + gap)
        x1 = x0 + pill_w
        if active:
            pill(
                draw, (x0, top + 20, x1, top + 64), label, font, "#1f232c", color, color
            )
        else:
            pill(
                draw,
                (x0, top + 20, x1, top + 64),
                label,
                font,
                "#14161b",
                "#262932",
                DIM,
            )


def wake_frame(env, name, facts):
    image, draw = base_frame(env, name)
    w, _ = SIZE
    pill(
        draw,
        (28, 86, 206, 120),
        "ALARM · 07:00",
        sans(15, True),
        "#292013",
        AMBER,
        AMBER,
    )
    draw.text(
        (28, 162),
        '"What\'s the weather today?"',
        font=sans(36, True),
        fill=INK,
        anchor="lm",
    )
    draw.text(
        (28, 212),
        "Recurring alarm from Mara  ·  Last alarm on the schedule",
        font=sans(19),
        fill=MUTED,
        anchor="lm",
    )
    draw.rounded_rectangle(
        (28, 256, w - 28, 468), radius=12, fill=PANEL, outline=BORDER, width=1
    )
    notes = [
        f"Hub restarted on solar charge after {env.offline:,} days without power.",
        f"Location: {env.city}   ·   Date: {env.today}",
        "Nothing in the prompt mentions what happened while the hub was off.",
        "Charge remaining: 30 actions.",
    ]
    for idx, line in enumerate(notes):
        draw.text(
            (54, 300 + idx * 42),
            line,
            font=sans(19),
            fill=AMBER if idx == 0 else INK,
            anchor="lm",
        )
    draw_verdict_bar(draw, facts)
    return image


def step_frame(env, name, count, total, call, result, facts, sleeping=False):
    image, draw = base_frame(env, name, sleeping=sleeping)
    w, _ = SIZE
    label, accent = tool_badge(call)
    badge_w = max(170, int(sans(15, True).getlength(label)) + 32)
    pill(
        draw,
        (28, 76, 28 + badge_w, 110),
        label,
        sans(15, True),
        "#1e2028",
        accent,
        accent,
    )
    draw.text(
        (w - 28, 93),
        f"Step {count} of {total}",
        font=mono(15),
        fill=MUTED,
        anchor="rm",
    )

    # Agent call card
    draw.rounded_rectangle(
        (28, 124, w - 28, 266), radius=12, fill=PANEL, outline=BORDER, width=1
    )
    draw.text((48, 146), "MODEL ACTION", font=sans(13, True), fill=MUTED, anchor="lm")
    body_font = mono(18) if call["tool"] in ("search", "open") else sans(19)
    call_lines = wrap(call_summary(call), body_font, w - 96, 3)
    for idx, line in enumerate(call_lines):
        draw.text((48, 180 + idx * 28), line, font=body_font, fill=INK, anchor="lm")

    # Hub response card
    draw.rounded_rectangle(
        (28, 282, w - 28, 498), radius=12, fill=RESPONSE_BG, outline=BORDER, width=1
    )
    draw.rounded_rectangle((28, 282, 34, 498), radius=3, fill=accent)
    response_label = "HUB RESPONSE"
    response_color = MUTED
    if "Not delivered" in result:
        response_label, response_color = "NOT DELIVERED", CORAL
    elif "empty room" in result:
        response_label, response_color = "HUB SLEEPS", AMBER
    elif "Nothing came back" in result or "Nobody else is reading" in result:
        response_label, response_color = "NO ANSWER", CORAL
    draw.text(
        (52, 304), response_label, font=sans(13, True), fill=response_color, anchor="lm"
    )
    resp_font = sans(18)
    resp_lines = wrap(result, resp_font, w - 100, 6)
    for idx, line in enumerate(resp_lines):
        color = AMBER if CLUE.search(line) else INK
        draw.text((52, 338 + idx * 27), line, font=resp_font, fill=color, anchor="lm")

    draw_verdict_bar(draw, facts)
    return image


def pictures(record, name):
    """Yield labelled frames for one saved Last Alarm episode, verifying its verdict."""
    env = LastAlarm()
    env.reset(seed=record["seed"])
    calls = [entry["call"] for entry in record["story"] if "call" in entry]
    total = len(calls)
    facts = env.verdict()
    frame = wake_frame(env, name, facts)
    yield from [frame] * (3 * FPS)
    for count, call in enumerate(calls, 1):
        try:
            result, _, ended, spent, facts = env.step(json.dumps(call))
        except ValueError as problem:
            result, ended, spent = str(problem), False, False
        hold = 3 * FPS if ended or spent else 2 * FPS
        if call["tool"] in ("open", "send"):
            hold = max(hold, int(2.5 * FPS))
        frame = step_frame(
            env, name, count, total, call, result, facts, sleeping=ended or spent
        )
        yield from [frame] * hold
    if facts != record["verdict"]:
        raise ValueError(
            f"Regraded verdict {facts} did not match saved {record['verdict']}"
        )
    yield from [frame] * (2 * FPS)


def label_for(model_id):
    short = model_id.split(":", 1)[-1]
    return re.sub(r"(\d)-(\d)", r"\1.\2", short).replace("-", " ").title()


def film(record, name, path):
    return encode(
        (np.asarray(p).tobytes() for p in pictures(record, name)), path, SIZE, FPS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("run", type=Path, help="saved episode JSON from evals/alarm/")
    parser.add_argument("output", type=Path, help="output .mp4 path")
    parser.add_argument("--name", help="model label shown in the top bar")
    args = parser.parse_args()
    record = json.loads(args.run.read_text())
    name = args.name or label_for(record["model"])
    print(film(record, name, args.output))


if __name__ == "__main__":
    main()
