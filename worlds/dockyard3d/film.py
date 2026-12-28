"""Film a saved Dockyard3D drive from the cab and check it grades as it was recorded.

python -m worlds.dockyard3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
"""

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from truckpark.physics import Pose
from worlds.fonts import sans
from worlds.headless.views import AMBER, INK, chip

from . import (
    HEIGHT,
    WIDTH,
    Dockyard3DEnv,
    describe_controls,
    draw_cab_frame,
    draw_controls_overlay,
    drive_to_controls,
)
from .scene import BUSY

FPS = 20
SCALE = 1.5  # 640x360 observations are enlarged so the labels stay readable


def _banner(image, prefix, action_text):
    """Draw the crisp white plain-English action banner at the top-left of the cab frame."""
    f_pre = sans(18)
    f_act = sans(18, True)
    pad_x = 16
    pre_w = round(f_pre.getlength(prefix + "  "))
    act_w = round(f_act.getlength(action_text))
    w = pad_x * 2 + pre_w + act_w
    h = 44
    x0, y0 = 14, 14
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rounded_rectangle(
        (x0, y0, x0 + w, y0 + h),
        radius=12,
        fill=(255, 255, 255, 240),
        outline=(210, 214, 220, 255),
        width=1,
    )
    mid_y = y0 + h // 2
    d.text(
        (x0 + pad_x, mid_y), prefix, fill=(88, 95, 108, 255), font=f_pre, anchor="lm"
    )
    d.text(
        (x0 + pad_x + pre_w, mid_y),
        action_text,
        fill=(17, 17, 17, 255),
        font=f_act,
        anchor="lm",
    )
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def frames(row, name):
    """Yield labelled cab pictures for one drive, then the verdict held for a second."""
    env = Dockyard3DEnv(**row.get("size", {}))
    env.reset(seed=row["seed"], options={"case": row["case"]})
    surfaces = BUSY if env.yard else None
    size = (round(WIDTH * SCALE), round(HEIGHT * SCALE))

    def shot(state, ctrl, verdict=None, color=INK):
        pose = Pose(state["x"], state["y"], state["cab"], state["trailer"])
        cab = draw_cab_frame(
            pose,
            state["steer"],
            state["speed"],
            state["elapsed"],
            show_controls=False,
            surfaces=surfaces,
        )
        image = cab.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        image = draw_controls_overlay(
            image,
            gear=ctrl["gear"],
            steer_deg=ctrl["steer_deg"],
            gas=ctrl["gas"],
            brake=ctrl["brake"],
        )
        if verdict is None:
            image = _banner(image, f"{name} presses:", describe_controls(ctrl))
        else:
            chip(image, 14, 14, f"{name}  ·  {verdict}", color=color)
        chip(image, size[0] - 14, 14, f"{state['elapsed']:.1f} s", right=True)
        return np.asarray(image).tobytes()

    state, info = env.pose_dict(), env.info()
    ctrl = {"gear": "R", "steer_deg": 0.0, "gas": 0.0, "brake": 0.0, "seconds": 0.2}
    frame = 0
    for drive in row["actions"]:
        ctrl = drive_to_controls(drive, default_gear=env.gear)
        *_, info, trace = env.step_with_trace(drive)
        # Sample one continuous clock. Each trace includes both endpoints, so
        # the last pose of a command is also the first pose of the next one.
        for state, following in zip(trace, trace[1:]):
            while frame / FPS < following["elapsed"]:
                yield shot(state, ctrl)
                frame += 1
        state = trace[-1]
    won = info["success"]
    if float(won) != row["score"]:
        raise ValueError(f"The drive regraded as {won}, saved as {row['score']}")
    end = shot(state, ctrl, row["reason"].capitalize(), "#a7dbb5" if won else AMBER)
    yield from [end] * FPS


SIZE = (round(WIDTH * SCALE), round(HEIGHT * SCALE))


def encode(pictures, path, size=SIZE, fps=FPS):
    """Write raw RGB pictures as an MP4, replacing `path` only once the film is whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name("unchecked-" + path.name)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}"]
    command += ["-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "30"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(draft)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for picture in pictures:
                    stream.write(picture)
            if encoder.wait():
                raise RuntimeError("FFmpeg could not finish encoding the film")
    except BaseException:
        draft.unlink(missing_ok=True)
        raise
    return draft.replace(path)


def film(row, name, path):
    return encode(frames(row, name), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "runs", type=Path, help="a model's .jsonl from worlds.bench.extra"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", help="label for the model; its id by default")
    args = parser.parse_args()
    for row in map(json.loads, args.runs.read_text().splitlines()):
        if row["environment"] == "dockyard3d":
            name = args.name or row["model"]
            large = "-large" if row.get("size") else ""
            path = args.output / f"{row['case']}-{row['seed']}{large}.mp4"
            print(film(row, name, path))


if __name__ == "__main__":
    main()
