"""Measure how the real camera moved in each cut, from the office behind the dancers.

    python -m worlds.cameraman.track site/public/rl/inputs/cameraman/original.mp4

Points on the background are followed from each frame to the next (needs `opencv-python-headless`)
and the shift and scale that best carries them over is chained through the cut. The result,
`background.json`, holds for every frame how far the background has shifted, in frame widths
and heights, and how much larger it has grown, since the first frame of its cut.
"""

import json
import sys
from itertools import pairwise

import numpy as np

from .scene import CUTS, ROOT, poses


def people(frame, width, height):
    """What may be followed: not the lead dancer, and not the captions under her."""
    import cv2

    mask = np.full((height, width), 255, np.uint8)
    joints = poses()[frame] * (width, height)
    (x0, y0), (x1, y1) = joints.min(0), joints.max(0)
    wide, tall = x1 - x0, y1 - y0
    low = (int(x0 - 0.3 * wide - 16), int(y0 - 0.25 * tall))
    cv2.rectangle(mask, low, (int(x1 + 0.3 * wide + 16), height), 0, -1)
    mask[int(0.66 * height) :] = 0
    return mask


def carry(grey, a, b):
    """The shift and scale that takes the background of frame `a` to frame `b`."""
    import cv2

    height, width = grey[a].shape
    points = cv2.goodFeaturesToTrack(grey[a], 600, 0.01, 6, mask=people(a, width, height))  # fmt: skip
    if points is None or len(points) < 8:
        return np.eye(3)
    flow = {"winSize": (31, 31), "maxLevel": 4}
    there, found, _ = cv2.calcOpticalFlowPyrLK(grey[a], grey[b], points, None, **flow)
    back, again, _ = cv2.calcOpticalFlowPyrLK(grey[b], grey[a], there, None, **flow)
    clear = people(b, width, height)
    good = (found.ravel() == 1) & (again.ravel() == 1)
    good &= np.linalg.norm(points - back, axis=2).ravel() < 1.0
    for i, ((x, y),) in enumerate(there):
        good[i] &= 0 <= x < width and 0 <= y < height and clear[int(y), int(x)] > 0
    if good.sum() < 6:
        return np.eye(3)
    fit, _ = cv2.estimateAffinePartial2D(
        points[good], there[good], method=cv2.RANSAC, ransacReprojThreshold=2.0
    )
    return np.eye(3) if fit is None else np.vstack([fit, [0, 0, 1]])


def main(video):
    import cv2

    film, grey = cv2.VideoCapture(video), []
    while True:
        more, picture = film.read()
        if not more:
            break
        grey.append(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    if len(grey) != CUTS[-1]:
        raise ValueError(f"The video has {len(grey)} frames, not {CUTS[-1]}")
    height, width = grey[0].shape
    middle = np.array([width / 2, height / 2, 1])
    moved = []
    for start, end in pairwise(CUTS):
        whole = np.eye(3)
        for frame in range(start, end):
            if frame > start:
                whole = carry(grey, frame - 1, frame) @ whole
            x, y, _ = whole @ middle - middle
            scale = float(np.hypot(whole[0, 0], whole[1, 0]))
            moved.append([round(x / width, 4), round(y / height, 4), round(scale, 4)])
    (ROOT / "background.json").write_text(json.dumps(moved) + "\n")
    print(len(moved), "frames")


if __name__ == "__main__":
    main(sys.argv[1])
