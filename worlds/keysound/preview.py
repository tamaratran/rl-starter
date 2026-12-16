"""Render the reference listener naming keys from a take as an animated preview."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worlds.fonts import sans

from . import LEAD, TAIL, load
from .listener import Listener, features, onsets

ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
W, H, FPS = 720, 420, 12
PAPER, INK, MUTED, RIGHT, WRONG = (
    (24, 24, 27),
    (240, 238, 232),
    (130, 128, 122),
    (74, 190, 120),
    (226, 92, 76),
)


def heard(take, keys):
    """The clip, its rate, and each click as (seconds, heard key, true key or None)."""
    audio, rate, presses = load(take)
    truth, later = presses["sentences"][:keys], presses["sentences"][keys:]
    start, stop = truth[0][0] - LEAD, truth[-1][0] + TAIL
    if later:
        stop = min(stop, later[0][0] - 0.05)
    clip = audio[int(start * rate) : int(stop * rate)]
    labelled = presses["calibration"]
    first = labelled[0][0] - LEAD
    practice = audio[int(first * rate) : int((labelled[-1][0] + TAIL) * rate)]
    listener = Listener().fit(practice, rate, [(t - first, key) for t, key in labelled])
    clicks = []
    for at in onsets(clip, rate):
        gaps = np.linalg.norm(listener.sounds - features(clip, rate, at), axis=1)
        votes = {}
        for i in gaps.argsort()[:5]:
            votes[listener.keys[i]] = votes.get(listener.keys[i], 0) + 1 / (
                gaps[i] + 1e-9
            )
        key = max(votes, key=votes.get)
        if key:
            near = min(truth, key=lambda press: abs(press[0] - start - at / rate))
            close = abs(near[0] - start - at / rate) <= 0.08
            clicks.append((at / rate, key, near[1] if close else None))
    return clip, rate, clicks, [(t - start, key) for t, key in truth]


def waveform(clip, width, height):
    image = Image.new("RGB", (width, height), (34, 34, 38))
    draw = ImageDraw.Draw(image)
    peaks = np.array([np.abs(chunk).max() for chunk in np.array_split(clip, width)])
    peaks = np.sqrt(peaks / peaks.max()) * (height / 2 - 4)
    for x, peak in enumerate(peaks):
        draw.line((x, height / 2 - peak, x, height / 2 + peak), fill=(120, 150, 210))
    return image


def frame(sound, seconds, now, clicks, answer):
    image = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "Keysound", font=sans(18, bold=True), fill=INK)
    draw.text((132, 20), "phone recording beside a MacBook", font=sans(13), fill=MUTED)
    image.paste(sound, (24, 48))
    x = 24 + int(now / seconds * sound.width)
    draw.line((x, 44, x, 48 + sound.height + 4), fill=INK, width=2)
    past = [click for click in clicks if click[0] <= now]
    for at, key, true in past:
        mark = 24 + int(at / seconds * sound.width)
        draw.text(
            (mark, 48 + sound.height + 6),
            key,
            font=sans(12, bold=True),
            fill=RIGHT if key == true else WRONG,
            anchor="ma",
        )
    lit = past[-1] if past and now - past[-1][0] < 0.22 else None
    size, top = 44, 196
    for row, letters in enumerate(ROWS):
        left = (W - len(letters) * (size + 6)) // 2 + row * 0
        for column, letter in enumerate(letters):
            box = (left + column * (size + 6), top + row * (size + 6))
            colour = (44, 44, 49)
            if lit and lit[1] == letter:
                colour = RIGHT if lit[1] == lit[2] else WRONG
            draw.rounded_rectangle((*box, box[0] + size, box[1] + size), 7, fill=colour)
            draw.text(
                (box[0] + size / 2, box[1] + size / 2),
                letter.upper(),
                font=sans(16, bold=True),
                fill=INK,
                anchor="mm",
            )
    draw.text((24, 362), "heard", font=sans(13), fill=MUTED)
    draw.text((24, 386), "typed", font=sans(13), fill=MUTED)
    for place, (_, key, true) in enumerate(past):
        draw.text(
            (84 + place * 14, 360),
            key,
            font=sans(15, bold=True),
            fill=RIGHT if key == true else WRONG,
        )
    for place, key in enumerate(key for at, key in answer if at <= now):
        draw.text((84 + place * 14, 384), key, font=sans(15), fill=MUTED)
    right = sum(key == true for _, key, true in past)
    if past:
        draw.text(
            (W - 24, 18),
            f"{right} of {len(past)} clicks right",
            font=sans(14, bold=True),
            fill=INK,
            anchor="ra",
        )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--keys", type=int, default=35)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("preview.gif")
    )
    args = parser.parse_args()
    clip, rate, clicks, answer = heard(args.take, args.keys)
    seconds = len(clip) / rate
    sound = waveform(clip, W - 48, 120)
    frames = [
        frame(sound, seconds, step / FPS, clicks, answer)
        for step in range(int(seconds * FPS) + 1)
    ]
    frames += [frames[-1]] * FPS * 2
    frames = [f.quantize(64, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        optimize=True,
    )
    print(
        f"{args.output}: {len(frames)} frames, {args.output.stat().st_size // 1024} KB"
    )


if __name__ == "__main__":
    main()
