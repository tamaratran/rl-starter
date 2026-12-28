"""Motion-capture dances for the Cameraman walkthrough.

The model films poses tracked from the real video, and replays keep those. The
walkthrough on the page is a free look around the office, so its six dancers
loop full-body clips from the CMU Graphics Lab Motion Capture Database
(mocap.cs.cmu.edu, free to use) instead of three seconds of tracked points.

    python site/scripts/dance_moves.py <folder of CMU .bvh files>

The .bvh files come from github.com/una-dinosauria/cmu-mocap, data/<subject>/.
"""

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "public/rl/scenes/cameraman-moves.json"
# One clip per dancer, left to right: (trial, earliest start in seconds).
CLIPS = [
    ("94_10", 1),
    ("94_01", 3),
    ("94_04", 1),
    ("94_12", 5),
    ("94_03", 13),
    ("94_13", 1),
]
JOINTS = [
    "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
    "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot",
    "LeftToeBase", "RightToeBase",
]  # fmt: skip
FPS = 15
FADE = 6  # frames blended across the loop seam
COLLAR = 5.3  # hips to shoulders in the walkthrough skin


def turn(axis, angle):
    c, s, one, zero = (
        np.cos(angle),
        np.sin(angle),
        np.ones_like(angle),
        np.zeros_like(angle),
    )
    rows = {
        "X": [one, zero, zero, zero, c, -s, zero, s, c],
        "Y": [c, zero, s, zero, one, zero, -s, zero, c],
        "Z": [c, -s, zero, s, c, zero, zero, zero, one],
    }[axis]
    return np.stack(rows, -1).reshape(angle.shape + (3, 3))


def load(path):
    """Joint positions per frame, y up, with the head point moved to the nose."""
    lines = path.read_text().split("\n")
    joints, stack, at = [], [], 0
    while not lines[at].startswith("MOTION"):
        word = lines[at].split()
        if word and word[0] in ("ROOT", "JOINT", "End"):
            joints.append(
                {
                    "name": word[1],
                    "parent": stack[-1] if stack else None,
                    "channels": [],
                }
            )
            stack.append(len(joints) - 1)
        elif word and word[0] == "OFFSET":
            joints[stack[-1]]["offset"] = np.array(word[1:4], float)
        elif word and word[0] == "CHANNELS":
            joints[stack[-1]]["channels"] = word[2:]
        elif word and word[0] == "}":
            stack.pop()
        at += 1
    step = round(1 / float(lines[at + 2].split()[-1]) / FPS)
    data = np.array([line.split() for line in lines[at + 3 :] if line.strip()], float)[
        ::step
    ]
    column, place, facing = 0, {}, {}
    for index, joint in enumerate(joints):
        spin = np.tile(np.eye(3), (len(data), 1, 1))
        offset = np.tile(joint["offset"], (len(data), 1))
        for channel in joint["channels"]:
            value = data[:, column]
            column += 1
            if channel.endswith("position"):
                offset[:, "XYZ".index(channel[0])] += value
            else:
                spin = spin @ turn(channel[0], np.radians(value))
        parent = joint["parent"]
        if parent is None:
            place[index], facing[index] = offset, spin
        else:
            place[index] = place[parent] + np.einsum(
                "nij,nj->ni", facing[parent], offset
            )
            facing[index] = facing[parent] @ spin
    names = [joint["name"] for joint in joints]
    points = np.stack([place[names.index(name)] for name in JOINTS], 1)
    head = names.index("Head")
    size = np.linalg.norm(joints[head + 1]["offset"])
    points[:, 0] += np.einsum("nij,j->ni", facing[head], [0, 0.55 * size, 0.9 * size])
    return points


def loop(points, earliest):
    """The liveliest stretch of four to nine seconds on one spot that ends close to where it starts."""
    hips = points[:, 7:9].mean(1)
    pose = points - hips[:, None] * [1, 0, 1]
    speed = np.linalg.norm(np.diff(pose, axis=0), axis=2).mean(1)
    body = np.median(np.linalg.norm(points[:, 1:3].mean(1) - hips, axis=1))
    best = None
    for roam in (
        1.2,
        1.6,
        2.2,
        3,
    ):  # the smallest patch of floor, in torso lengths, with a loop in it
        for start in range(int(earliest * FPS), len(points) - 9 * FPS - FADE):
            for length in range(4 * FPS, 9 * FPS + 1):
                end = start + length
                if np.ptp(hips[start:end, [0, 2]], 0).max() > roam * body:
                    continue
                if hips[start:end, 1].min() < 0.8 * np.median(hips[:, 1]):
                    continue
                gap = np.linalg.norm(pose[end] - pose[start], axis=1).mean()
                gap += (
                    3
                    * np.linalg.norm(
                        (pose[end + 1] - pose[end]) - (pose[start + 1] - pose[start]),
                        axis=1,
                    ).mean()
                )
                score = gap - 4 * speed[start:end].mean() - 0.3 * length / FPS
                if best is None or score < best[0]:
                    best = score, start, end
        if best:
            break
    _, start, end = best
    print(f"  {roam} torso lengths of floor, {start / FPS:.1f}s to {end / FPS:.1f}s")
    clip = points[start : end + FADE].copy()
    clip[..., [0, 2]] -= hips[start:end, None, [0, 2]].mean(0)
    # Face the room: the mean of left shoulder minus right shoulder points along +x.
    across = (clip[:, 1] - clip[:, 2]).mean(0)
    angle = np.arctan2(across[2], across[0])
    c, s = np.cos(angle), np.sin(angle)
    x, z = clip[..., 0] * c + clip[..., 2] * s, clip[..., 2] * c - clip[..., 0] * s
    clip[..., 0], clip[..., 2] = x, z
    # Fade the first frames in from the ones after the end, so the loop has no jump.
    length = end - start
    for i in range(FADE):
        mix = (i / FADE) ** 2 * (3 - 2 * i / FADE)
        clip[i] = clip[length + i] * (1 - mix) + clip[i] * mix
    clip = clip[:length]
    torso = np.linalg.norm(clip[:, 1:3].mean(1) - clip[:, 7:9].mean(1), axis=1)
    clip *= COLLAR / np.median(torso)
    clip[..., 1] -= np.percentile(
        clip[:, 11:13, 1].min(1), 5
    )  # ankles rest at height 0
    return clip


def main(folder):
    clips = [
        loop(load(Path(folder) / f"{name}.bvh"), earliest) for name, earliest in CLIPS
    ]
    told = {"fps": FPS, "clips": [np.round(clip, 2).tolist() for clip in clips]}
    OUT.write_text(json.dumps(told, separators=(",", ":")))
    print(OUT, OUT.stat().st_size, [len(clip) for clip in clips])


if __name__ == "__main__":
    main(sys.argv[1])
