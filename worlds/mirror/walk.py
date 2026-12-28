"""Shared mirror geometry for the site and the VM camera."""

import numpy as np

from worlds.cottagebowl3d.walk import paint
from worlds.walkthrough import render

from . import scene as shot

# The props in mirror.glb rest on the tabletop. The mat rises slightly above it.
TABLE = 98.0
MAT_TOP = 97.7


def geometry(boxes):
    unit = 100.0  # the walk-through's lights and lens are set for rooms hundreds of units across
    ends = boxes * shot.SCALE * unit
    # the tracer has y up and the lens on +z; here y is down and z ahead, the same handedness
    ends = ends * (1, -1, -1)
    rim, proud = shot.RIM * shot.SCALE * unit, 0.4
    # Set the lowest foil plate on the mat after every turn or flip. The
    # turning plane moves with the cube, independent of its uneven heights.
    pivot_y = MAT_TOP - proud - ends[:, :, 1].max()
    ends[:, :, 1] += pivot_y
    lows, highs = ends.min(axis=1), ends.max(axis=1)
    chrome, plastic = paint(shot.CHROME * 255), "#141416"
    found = [
        {
            "kind": "box",
            "low": [-900.0, TABLE, -900.0],
            "high": [900.0, TABLE + 40, 900.0],
            "color": "#a8794c",
            "skin": "wood",
        }
    ]
    for low, high in zip(lows, highs):
        first = len(found)
        found.append(
            {
                "kind": "box",
                "low": low.round(2).tolist(),
                "high": high.round(2).tolist(),
                "color": plastic,
                "skin": "paint",
                "bevel": 2,
            }
        )
        for axis in range(3):
            for side in (0, 1):
                a, b = low + rim, high - rim
                if (b <= a).any():
                    continue
                a[axis], b[axis] = (
                    (low[axis] - proud, low[axis])
                    if side == 0
                    else (high[axis], high[axis] + proud)
                )
                found.append(
                    {
                        "kind": "box",
                        "low": a.round(2).tolist(),
                        "high": b.round(2).tolist(),
                        "color": chrome,
                        "skin": "mirror",
                        "bevel": 0.2,
                    }
                )
        if high[1] < pivot_y:  # turn all nine top pieces with their six plates
            for piece in found[first:]:
                piece["motion"] = "top"
    middle = [0.0, round(float(lows[:, 1].min() + highs[:, 1].max()) / 2, 1), 0.0]
    far = float(np.linalg.norm(shot.CAMERA)) * unit
    told = {
        "floor": TABLE,
        "wall": 900.0,
        "half": 900.0,
        "pace": 0.0,
        "turn": {"about": middle, "far": round(far * 0.62, 1)},
        "solids": found,
    }
    return told


def photograph(boxes, turn):
    room = geometry(boxes @ turn.T)
    middle = -room["turn"]["about"][1]
    position = np.array(shot.CAMERA) * 100 + [0, middle, 0]
    return render(
        "mirror",
        room=room,
        position=position.tolist(),
        target=[0, middle, 0],
        width=shot.ACROSS,
        height=shot.ACROSS,
        focal=shot.ACROSS * 2.1,
    )
