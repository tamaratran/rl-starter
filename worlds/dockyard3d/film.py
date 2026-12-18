"""Film a saved Dockyard3D drive from the cab and check it grades as it was recorded.

python -m worlds.dockyard3d.film evals/extra/openai-gpt-6-astra.jsonl out/ --name "GPT-6 Astra"
"""

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from truckpark.physics import DT, Pose
from worlds.headless.views import AMBER, INK, chip

from . import HEIGHT, WIDTH, Dockyard3DEnv, draw_cab_frame

FPS = 20
SCALE = 1.5  # 640x360 observations are enlarged so the labels stay readable


def frames(row, name):
    """Yield labelled cab pictures for one drive, then the verdict held for a second."""
    env = Dockyard3DEnv()
    env.reset(seed=row["seed"], options={"case": row["case"]})
    every = max(1, round(1 / (FPS * DT)))
    size = (round(WIDTH * SCALE), round(HEIGHT * SCALE))

    def shot(state, note, color=INK):
        pose = Pose(state["x"], state["y"], state["cab"], state["trailer"])
        cab = draw_cab_frame(pose, state["steer"], state["speed"], state["elapsed"])
        image = cab.convert("RGB").resize(size)
        chip(image, 12, 12, f"Dockyard 3D  ·  {state['elapsed']:.1f} s")
        chip(image, size[0] - 12, 12, name, right=True)
        chip(image, size[0] - 12, size[1] - 44, note, right=True, color=color)
        return np.asarray(image).tobytes()

    state, info = env.pose_dict(), env.info()
    for count, drive in enumerate(row["actions"], 1):
        *_, info, trace = env.step_with_trace(drive)
        for state in trace[::every]:
            yield shot(state, f"Command {count}")
        state = trace[-1]
    won = info["success"]
    if float(won) != row["score"]:
        raise ValueError(f"The drive regraded as {won}, saved as {row['score']}")
    end = shot(state, row["reason"].capitalize(), "#a7dbb5" if won else AMBER)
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
            path = args.output / f"{row['case']}-{row['seed']}.mp4"
            print(film(row, name, path))


if __name__ == "__main__":
    main()
