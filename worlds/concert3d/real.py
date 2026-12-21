"""Find one person in real concert-crowd footage; where they are is held back as the key.

Each clip directory under ``worlds/concert3d/clips/<clip_id>/`` contains:
- ``video.mp4``: the muted walk through a real crowd, two frames a second.
- ``key.mp4``: only the frames the person is in, with them boxed, kept as the answer key.
- ``clip.json``: who to look for, the frames they show in and their box in each, and the source.

To cut a new clip, with one ``--box frame:left,top,right,bottom`` for each frame the person shows in::

    python -m worlds.concert3d.real detach walk.mp4 worlds/concert3d/clips/my_clip \\
        --target "the person in the red coat by the bar" --box 35:96,428,124,470
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

CLIPS_DIR = Path(__file__).parent / "clips"
FPS = 2
WIDTH, HEIGHT = 1280, 720
FRAMES = 40
MARGIN = 12  # pixels of slack around the box, since the people are small

RULES = (
    "The pictures are frames from a muted walk through a real concert crowd, in order. "
    "One person is described below. They are small, far from the camera, and in view "
    "for only a few of the frames. Find them: name one frame they are in, counting "
    "from 1, and a point on them in that frame, in pixels from its top left corner."
)


def streams(path, kind):
    """How many audio ("a") or video ("v") streams a file holds."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", kind]
        + ["-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        text=True,
    )
    return len(out.split())


def decode(video):
    """Every frame of a clip as one array."""
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo"]
        + ["-pix_fmt", "rgb24", "pipe:1"]
    )
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3).copy()


def encode(pattern, out, boxes=None):
    """Join numbered stills into a muted clip, boxing the person when given the key."""
    drawn = [
        f"drawbox=x={a - 3}:y={b - 3}:w={c - a + 6}:h={d - b + 6}:color=yellow:t=3"
        f":enable='eq(n,{int(frame) - 1})'"
        for frame, (a, b, c, d) in (boxes or {}).items()
    ]
    if boxes:  # the key keeps only the frames the person is in
        shown = "+".join(f"eq(n,{int(frame) - 1})" for frame in boxes)
        drawn += [f"select='{shown}'", f"setpts=N/{FPS}/TB"]
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(pattern)]
        + ["-an", "-vf", ",".join([*drawn, "format=yuv420p"]), "-c:v", "libx264"]
        + ["-crf", "30", "-preset", "slow", "-movflags", "+faststart", str(out)],
        check=True,
    )


def detach_clip(
    source, out_dir, *, target, boxes, start=0.0, source_url="", creator=""
):
    """Cut a walk into the clip a model sees and the boxed copy that stays behind as the key."""
    boxes = {str(int(frame)): [int(v) for v in box] for frame, box in boxes.items()}
    if not boxes:
        raise ValueError("the person must show in at least one frame")
    for frame, (a, b, c, d) in boxes.items():
        if not 1 <= int(frame) <= FRAMES:
            raise ValueError(f"frame {frame} is not one of the {FRAMES} frames")
        if not (0 <= a < c <= WIDTH and 0 <= b < d <= HEIGHT):
            raise ValueError(f"box {a, b, c, d} does not fit in the frame")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for n in range(FRAMES):
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{start + n / FPS:.3f}"]
                + ["-i", str(source), "-frames:v", "1"]
                + [
                    "-vf",
                    f"scale={WIDTH}:{HEIGHT}:flags=lanczos",
                    f"{tmp}/{n:02d}.png",
                ],
                check=True,
            )
        encode(f"{tmp}/%02d.png", out / "video.mp4")
        encode(f"{tmp}/%02d.png", out / "key.mp4", boxes)
    manifest = {
        "clip_id": out.name,
        "target": target,
        "boxes": boxes,
        "source_url": source_url,
        "creator": creator,
        "start": start,
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "video": "video.mp4",
        "key": "key.mp4",
    }
    (out / "clip.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def load_clips(clips_dir=CLIPS_DIR):
    clips = []
    for manifest in sorted(Path(clips_dir).glob("*/clip.json")):
        data = json.loads(manifest.read_text())
        data["video_path"] = manifest.parent / data["video"]
        data["key_path"] = manifest.parent / data["key"]
        clips.append(data)
    return clips


class ConcertReal(gym.Env):
    """Point at one described person in a real crowd; the boxes that grade it stay behind."""

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"]}

    def __init__(self, clips_dir=CLIPS_DIR, render_mode=None):
        self.clips = load_clips(clips_dir)
        if not self.clips:
            raise ValueError(f"No real concert clips found in {clips_dir}")
        self.render_mode = render_mode
        # frame counted from 1, then x and y in pixels
        self.action_space = spaces.Box(
            np.array([1, 0, 0]),
            np.array([FRAMES, WIDTH - 1, HEIGHT - 1]),
            dtype=np.int32,
        )
        self.observation_space = spaces.Box(
            0, 255, shape=(FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        self.clip = self.video = None
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index = (
            int(options["clip_index"]) % len(self.clips)
            if options and "clip_index" in options
            else int(self.np_random.integers(len(self.clips)))
        )
        self.clip = self.clips[index]
        if streams(self.clip["video_path"], "a"):
            raise RuntimeError(f"Clip must be muted: {self.clip['video_path']}")
        self.video = decode(self.clip["video_path"])
        self.done = False
        info = {
            "statement": RULES,
            "clip_id": self.clip["clip_id"],
            "target": self.clip["target"],
            "frames": len(self.video),
            "fps": FPS,
            "width": WIDTH,
            "height": HEIGHT,
        }
        return self.video.copy(), info

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset() before step().")
        frame, x, y = (float(v) for v in np.asarray(action, float).reshape(3))
        self.done = True
        boxes = self.clip["boxes"]
        box = boxes.get(str(round(frame))) if frame == round(frame) else None
        if box is None:
            ok, reason = False, f"the person is not in frame {frame:g}"
        else:
            a, b, c, d = box
            ok = a - MARGIN <= x <= c + MARGIN and b - MARGIN <= y <= d + MARGIN
            reason = (
                "pointed at the person"
                if ok
                else f"({x:g}, {y:g}) in frame {frame:g} is not on the person"
            )
        verdict = {
            "success": ok,
            "reason": reason,
            "boxes": boxes,
            "key": str(self.clip["key_path"]),
        }
        return self.video.copy(), float(ok), True, False, verdict

    def render(self):
        return None if self.video is None else self.video[0].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("detach", help="Cut a walk into a clip and its boxed answer key")
    p.add_argument("source", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--box", action="append", required=True, metavar="FRAME:L,T,R,B")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--source-url", default="")
    p.add_argument("--creator", default="")
    args = parser.parse_args()
    boxes = {}
    for each in args.box:
        frame, _, box = each.partition(":")
        boxes[frame] = box.split(",")
    print(
        detach_clip(
            args.source,
            args.out_dir,
            target=args.target,
            boxes=boxes,
            start=args.start,
            source_url=args.source_url,
            creator=args.creator,
        )
    )


if __name__ == "__main__":
    main()
