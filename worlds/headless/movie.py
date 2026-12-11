"""Render a simulator replay directly into a silent H.264 recording."""

import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from worlds.cameraman.scene import CUTS, FPS, original, render_camera
from worlds.concert import MOVES as STEPS
from worlds.pocket_cube.geometry import MOVES as TURNS
from worlds.shop import Action

from . import replay

SIZE = (960, 640)


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def shop_view(obs):
    image = Image.new("RGB", (840, 260), "#171d22")
    draw = ImageDraw.Draw(image)
    for i, (price, days) in enumerate(zip(obs["prices"], obs["days"])):
        x = 12 + 420 * i
        draw.rounded_rectangle(
            (x, 8, x + 390, 248),
            12,
            fill="#293239",
            outline="#f1b973" if obs["selected"] == i else "#657178",
            width=3,
        )
        draw.text((x + 18, 22), f"Offer {i + 1}", font=font(26), fill="white")
        draw.text((x + 18, 68), f"${price}", font=font(44), fill="#fbcb89")
        draw.text(
            (x + 18, 140), f"Delivery in {days} days", font=font(24), fill="white"
        )
        if obs["order"] == i:
            draw.text((x + 18, 188), "Ordered", font=font(24), fill="#a1e8b0")
    return image


def marble_view(obs):
    position, speed, target, still = obs
    image = Image.new("RGB", (840, 200), "#222b33")
    draw = ImageDraw.Draw(image)

    def x(value):
        return int(420 + 380 * value)

    draw.line((40, 114, 800, 114), fill="#959da0", width=3)
    draw.rectangle((x(target - 0.05), 95, x(target + 0.05), 133), fill="#47846c")
    draw.ellipse((x(position) - 14, 97, x(position) + 14, 125), fill="#ffc879")
    draw.text(
        (24, 24),
        f"Velocity {speed:+.2f}    ·    Settled {int(still)}/5",
        font=font(23),
        fill="white",
    )
    return image


def action_text(name, action):
    if action is None:
        return "Starting position"
    if name == "dockyard":
        steer, speed, seconds = action
        return f"Steer {steer:g}°   ·   {speed:g} m/s   ·   {seconds:g} s"
    if name == "grocery":
        lanes = ", ".join(str(x + 1) for x in np.flatnonzero(action["eligible"]))
        return f"Eligible lanes {lanes}   ·   Join lane {action['join']}"
    if name == "concert":
        direction, pace = STEPS[action]
        return f"{pace.title()} {direction}"
    if name == "hotel":
        return ("Leave in room", "Pack")[action]
    if name == "pocket-cube":
        return "Turn " + TURNS[action]
    if name == "shop":
        return Action(action).name.replace("_", " ").capitalize()
    if name == "marble":
        return ("Tilt left", "Level", "Tilt right")[action]
    pan, tilt, zoom = action
    return f"Pan {pan:.2f}   ·   Tilt {tilt:.2f}   ·   Zoom {zoom:.2f}"


def captioned_frame(trace, pic, caption):
    title = trace["environment"].replace("-", " ").title()
    canvas = Image.new("RGB", SIZE, "#15191c")
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), title, font=font(32), fill="white")
    draw.text((940, 22), trace["policy"], font=font(18), fill="#bdd3c8", anchor="ra")
    scaled = ImageOps.contain(pic, (926, 470), method=Image.Resampling.LANCZOS)
    canvas.paste(scaled, ((960 - scaled.width) // 2, 64 + (470 - scaled.height) // 2))
    draw.line((20, 550, 940, 550), fill="#41484d")
    draw.text((20, 575), caption, font=font(22), fill="#f4efe8")
    return canvas.tobytes()


def action_frames(trace, step, action, obs, info):
    name = trace["environment"]
    caption = f"{step:02d}   /   " + action_text(name, action)
    if name == "cameraman" and step:
        camera = np.asarray(action)
        mirrored = trace["options"].get("case") == "reverse-marks"
        for t in range(CUTS[step - 1], CUTS[step]):
            pair = np.concatenate(
                (original(t), render_camera(t, camera, mirrored)), axis=1
            )
            yield Image.fromarray(pair), caption, 1
        return

    if name == "shop":
        pic = shop_view(obs)
    elif name == "marble":
        pic = marble_view(obs)
    else:
        pic = Image.fromarray(obs)
    if name == "concert":
        caption += f"   ·   {info['remaining']} s left"
    if name == "hotel" and step:
        caption += f"   ·   {info['item']}"
    holds = {"shop": 12, "grocery": 12, "hotel": 16, "marble": 2}
    yield pic, caption, holds.get(name, 6) if step else 12


def encode_replay(stream, trace):
    last = None

    def visit(step, action, obs, info):
        nonlocal last
        for pic, caption, repeats in action_frames(trace, step, action, obs, info):
            last = pic
            raw = captioned_frame(trace, pic, caption)
            for _ in range(repeats):
                stream.write(raw)

    grade = replay(trace, visit)
    verdict = f"{grade['score']}/1   ·   {grade['reason'].capitalize()}   ·   {grade['steps']} actions"
    raw = captioned_frame(trace, last, verdict)
    for _ in range(20):
        stream.write(raw)
    return grade


def write_movie(path, trace):
    """Publish the recording after the encoder finishes writing its MP4 index."""
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "episode.mp4"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE[0]}x{SIZE[1]}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(staged),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            with proc.stdin as stream:
                grade = encode_replay(stream, trace)
            if proc.wait():
                raise RuntimeError("FFmpeg could not finish encoding the episode")
        staged.replace(path)
    return grade
