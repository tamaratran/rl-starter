"""Encode the camera's recorded frames into a silent, seekable MP4."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np

from .scene import CUTS, FPS, HEIGHT, SHOTS, WIDTH, render_camera


def encode_take(actions, mirrored=False):
    if len(actions) != SHOTS:
        raise ValueError("Record every shot before exporting a take")
    with TemporaryDirectory() as directory:
        movie = Path(directory) / "take.mp4"
        frames = (
            render_camera(frame, np.asarray(action), mirrored).tobytes()
            for shot, action in enumerate(actions)
            for frame in range(CUTS[shot], CUTS[shot + 1])
        )
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{WIDTH}x{HEIGHT}",
                "-r",
                str(FPS),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            input=b"".join(frames),
            check=True,
        )
        return movie.read_bytes()
