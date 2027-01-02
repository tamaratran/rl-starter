"""Cameraman as an agent task: a shell in a VM that holds the video, and a camera in the office.

The six dancers stand in a circle around the camera's tripod, as they stood around the person
filming the real video, and the camera turns from one to the next (`circle.py`).

    python -m worlds.agent run worlds.cameraman.agent gpt-6.3-astra

The VM holds the real clip, `reference.mp4`. Besides `shell` and `look` (`worlds/agent`), the
agent has `camera(frame, pan, tilt, zoom)` (pan and tilt in degrees): it films the 3D office at one moment of the dance,
returns the picture and saves it in the VM. The office is drawn outside the VM, so the dancers'
tracked positions and the real camera's path never enter it.

The answer is `camera.json`: `{"frames": [[pan, tilt, zoom], ...]}`, one row per 1/8 s of the
clip (`FRAMES` rows). `grade` films the office along it and scores every frame against the real
video: how far the lead dancer's joints are from where the video has them.
"""

import json
from itertools import pairwise
from typing import Annotated

import numpy as np
from PIL import Image
from pydantic import Field

from worlds.agent import HOME, LIMITS

from . import circle
from .circle import HIGH, LOW
from .moving import WORST
from .scene import CUTS, FPS, HEIGHT, ROOT, WIDTH

NAME = "cameraman-agent"
ANSWER = "camera.json"
FRAMES = CUTS[-1]

PROMPT = f"""You are the camera operator for a dance video, working in a Linux VM.

The real video is in the VM at {HOME}/reference.mp4 (19.3 s, portrait). It has six cuts; each cut \
films a different lead dancer, and the camera moves and zooms during each cut.

The same dance is staged in a 3D office. The six dancers stand in a circle around your camera, \
which is on a tripod in the middle and can only turn, tip and zoom. Your job is to film it so \
that, at every moment, the lead dancer sits in the same place and at the same size in your \
picture as in the real video.

Tools:
- shell(command): run a command in the VM. ffmpeg and Python (numpy, Pillow, OpenCV, scipy) are \
installed; the VM has no internet. Use it to study the video however you like.
- look(path): see a picture file from the VM.
- camera(frame, pan, tilt, zoom): look through your camera in the 3D office at moment `frame`. \
It returns the picture and saves it in the VM so your code can read it. Looking is free; nothing \
is recorded until you write your answer.

Time: frame n is the moment n/{FPS} s into the video, for n = 0 to {FRAMES - 1}.
Camera: pan {LOW[0]:g} to {HIGH[0]:g} degrees turns the camera around the circle (larger is \
further right; pan 0 and pan 360 look the same way), tilt {LOW[1]:g} to {HIGH[1]:g} degrees \
(larger looks lower), zoom {LOW[2]:g} to {HIGH[2]:g} (larger is closer).

Answer: write {HOME}/camera.json holding {{"frames": [[pan, tilt, zoom], ...]}} with exactly \
{FRAMES} rows, row n being your camera at frame n. Only that file is graded: the office is \
filmed along it and each frame is compared with the real video. A missing or malformed file \
scores 0. {LIMITS} Finish by writing the file and \
replying with one line."""


FINE = 3  # the picture is this many times the size the video was tracked at


def view(frame, camera):
    """The office through the lens on the tripod, drawn by the page's renderer."""
    from worlds import walkthrough

    if not walkthrough.enabled:  # a blind run: the picture is withheld, so none is drawn
        return Image.new("RGB", (WIDTH * FINE, HEIGHT * FINE))
    pan, tilt, zoom = camera
    return walkthrough.render(
        "cameraman",
        width=WIDTH * FINE,
        height=HEIGHT * FINE,
        focal=zoom * circle.FOCAL * FINE,
        position=circle.EYE.tolist(),
        rotation=[-np.radians(tilt), -np.radians(pan), 0],
        near=20,  # past the tripod's head
        state={"frame": frame},
    )


def score(frames):
    """How like the real video a camera path is, and the per-frame differences."""
    path = np.asarray(frames, dtype=np.float64)
    if path.shape != (FRAMES, 3) or not np.isfinite(path).all():
        raise ValueError(f"camera.json needs {FRAMES} rows of [pan, tilt, zoom]")
    if (path < LOW).any() or (path > HIGH).any():
        raise ValueError("Camera settings outside the available range")
    return circle.score(path)


def grade(text):
    try:
        value, errors = score(json.loads(text)["frames"])
    except (ValueError, KeyError, TypeError) as problem:
        return {"score": 0.0, "reason": f"invalid answer: {problem}"}
    by_cut = [
        float(np.clip(1 - np.asarray(errors[a:b]) / WORST, 0, 1).mean())
        for a, b in pairwise(CUTS)
    ]
    return {
        "score": value,
        "reason": f"{value:.0%} like the real video",
        "cuts": by_cut,
    }


def real():
    """The real camera on every frame: what a perfect answer holds."""
    return circle.real_camera().tolist()


def files():
    return {"reference.mp4": (ROOT / "web/reference.mp4").read_bytes()}


def tools(server, kit):
    from mcp.types import TextContent

    @server.tool(structured_output=False)
    def camera(
        frame: Annotated[int, Field(ge=0, lt=FRAMES)],
        pan: Annotated[float, Field(ge=LOW[0], le=HIGH[0])],
        tilt: Annotated[float, Field(ge=LOW[1], le=HIGH[1])],
        zoom: Annotated[float, Field(ge=LOW[2], le=HIGH[2])],
    ):
        """Look through your camera in the 3D office at one moment of the dance."""
        kit.spend()
        image = view(frame, [pan, tilt, zoom])
        where = f"{HOME}/views/f{frame:03d}_p{pan:.3f}_t{tilt:.3f}_z{zoom:.3f}.png"
        kit.put(where, image)
        kit.note(
            "camera",
            {"frame": frame, "pan": pan, "tilt": tilt, "zoom": zoom},
            where,
            image,
        )
        return [
            kit.shown(image),
            TextContent(type="text", text=f"Saved in the VM at {where}"),
        ]
