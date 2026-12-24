"""Film each model's first Cameraman attempt for the site, camera view only.

    python site/scripts/cameraman.py

The saved camera settings of the first `studio` attempt are played back in `Whim/Cameraman-v2`
and written to `site/public/rl/outputs/cameraman/<model>.mp4`, the same shape as the real clip
beside them.
"""

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from worlds.cameraman.moving import glide
from worlds.cameraman.scene import CUTS, FPS
from worlds.cameraman.tracked import view

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    "gpt-6.3-astra": "codex/command-codex-gpt-6.3-astra",
    "claude-fable-5-2": "claude-code/command-claude_code-claude-fable-5-2",
    "gpt-6.1-terra": "codex/command-codex-gpt-6.1-terra",
}


def main():
    for slug, run in RUNS.items():
        rows = map(
            json.loads,
            (ROOT / f"evals/cameraman-v2/{run}.jsonl").read_text().splitlines(),
        )
        shots = next(row["actions"] for row in rows if row["variant"] == "studio")
        frames = [
            view(t, camera, False)
            for shot, keys in enumerate(shots)
            for t, camera in zip(
                range(CUTS[shot], CUTS[shot + 1]), glide(shot, np.array(keys))
            )
        ]
        size = "{}x{}".format(*frames[0].size)
        out = ROOT / f"site/public/rl/outputs/cameraman/{slug}.mp4"
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
        command += [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            size,
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
        ]
        command += [
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        data = b"".join(frame.convert("RGB").tobytes() for frame in frames)
        subprocess.run(command, input=data, check=True)
        print(out.relative_to(ROOT), len(frames), "frames", size)


if __name__ == "__main__":
    main()
