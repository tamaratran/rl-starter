"""Render a simulator replay directly into a silent H.264 recording."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image

from worlds.cameraman.moving import glide
from worlds.cameraman.moving import view as moving_view
from worlds.cameraman.scene import (
    CUTS,
    FPS,
    original,
    render_camera,
)
from worlds.cameraman.scene import (
    WIDTH as CAMERA_WIDTH,
)
from worlds.pocket_cube.geometry import MOVES as TURNS
from worlds.pyraminx.movie import frames as pyraminx_frames
from worlds.shop import Action, Task
from worlds.spacewalk.movie import frames as eva_frames

from . import replay_with_state, shots
from .hotel import room_views
from .views import AMBER, INK, chip, paired, split_at
from .views import FRAME as SIZE


def action_text(name, action):
    if action is None:
        return ""
    if name == "dockyard":
        steer, speed, _ = action
        return f"Steer {steer:g}°   ·   {speed:g} m/s"
    if name == "grocery":
        lanes = ", ".join(str(i + 1) for i in np.flatnonzero(action["eligible"]))
        return f"Eligible {lanes}   ·   Join {action['join']}"
    if name == "pocket-cube":
        return "Turn " + TURNS[action]
    if name == "shop":
        return Action(action).name.replace("_", " ").capitalize()
    if name == "marble":
        return ("Tilt left", "Level", "Tilt right")[action]
    return ""


def action_frames(name, env, step, action, obs, info):
    """Yield a camera frame, action label, progress and number of video ticks."""
    if name == "pyraminx":
        yield from pyraminx_frames(env, step, action)
        return
    if name == "spacewalk":
        yield from eva_frames(env, step, action)
        return
    if name == "hotel":
        progress = f"Reviewed {step}/{len(env.order)}   ·   Packed {sum(env.choices)}"
        rate = "Pantry included" if env.rate == "pantry-included" else "Standard stay"
        label = (
            "Ready to pack"
            if not step
            else ("Pack" if action else "Leave") + " · " + info["item"]
        )
        for tick in range(8 if action else 1):
            pic = room_views(
                env.order, env.choices, SIZE, fraction=(tick + 1) / 8, moving=bool(step)
            )
            chip(pic, split_at(SIZE[0]) + 12, 52, rate, size=16)
            holds = 12
            if action:
                holds = 6 if tick == 7 else 1
            yield pic, label, progress, holds
        return
    if name == "cameraman" and np.ndim(env.camera) == 2:
        if step:
            path = glide(step - 1, env.camera)
            for t, camera in zip(range(CUTS[step - 1], CUTS[step]), path):
                yield (
                    paired(original(t), moving_view(t, camera, env.mirrored)),
                    "Real video  /  Camera",
                    f"Shot {step}/{len(CUTS) - 1}",
                    1,
                )
        else:
            yield (
                paired(original(0), moving_view(0, env.camera[0], env.mirrored)),
                "Real video  /  Camera",
                "Ready",
                12,
            )
        return
    if name == "cameraman":
        if step:
            for t in range(CUTS[step - 1], CUTS[step]):
                yield (
                    paired(original(t), render_camera(t, env.camera, env.mirrored)),
                    "Reference  /  Camera",
                    f"Shot {step}/{len(CUTS) - 1}",
                    1,
                )
        else:
            yield (
                paired(
                    Image.fromarray(obs[:, :CAMERA_WIDTH]),
                    Image.fromarray(obs[:, CAMERA_WIDTH:]),
                ),
                "Reference  /  Camera",
                "Ready",
                12,
            )
        return

    label = action_text(name, action)
    progress = f"Step {step}"
    holds = 6
    if name == "dockyard":
        pic = shots.dockyard(obs)
        progress = f"Drive {step}   ·   {info['elapsed']:.1f} s sim"
        label = label or "Yard  /  Receiving bay"
    elif name == "pocket-cube":
        pic = shots.cube(env, obs)
        progress = f"Turns {step}/10"
        label = label or "Return the star home"
        holds = 10
    elif name == "grocery":
        pic = shots.grocery(env)
        progress = f"Joined lane {env.joined}" if step else "Choose a lane"
        holds = 14
    elif name == "shop":
        pic = shots.shop(obs)
        label = (
            label
            or {
                Task.BUY: "Buy by day 2",
                Task.COMPARE: "Quote the cheapest",
                Task.CANCEL: "Cancel the order",
            }[env.task]
        )
        holds = 12
    else:
        pic = shots.marble(obs)
        label = label or "Park in the green"
        holds = 2
    yield pic, label, progress, holds if step else 12


def overlay(trace, pic, elapsed, label, progress, verdict=None):
    image = pic.copy()
    w, h = SIZE
    name = trace["environment"].replace("-", " ").title()
    chip(image, 12, 12, f"{name}  ·  {elapsed:.1f} s")
    chip(image, split_at(w) + 12, 12, trace["policy"])
    if label:
        chip(image, 12, h - 44, label)
    if verdict:
        progress = f"{verdict['reason'].capitalize()}   ·   {verdict['score']}/1"
    color = INK if verdict is None else "#a7dbb5" if verdict["score"] else AMBER
    chip(image, w - 12, h - 44, progress, right=True, color=color)
    return image.tobytes()


def encode_replay(stream, trace):
    ticks = 0
    last = None

    def visit(env, step, action, obs, info):
        nonlocal ticks, last
        for pic, label, progress, holds in action_frames(
            trace["environment"], env, step, action, obs, info
        ):
            for _ in range(holds):
                stream.write(overlay(trace, pic, ticks / FPS, label, progress))
                ticks += 1
            last = pic, label, progress

    grade = replay_with_state(trace, visit)
    pic, label, progress = last
    raw = overlay(trace, pic, ticks / FPS, label, progress, grade)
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
