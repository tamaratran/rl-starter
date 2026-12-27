"""Draw the two-bowl benchmark with the website's Three.js walk-through."""

import atexit
import base64
import json
import subprocess
import threading
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import scene


def paint(color):
    """A flat colour as hex, or the name and base colour of a pattern."""
    if callable(color):
        kind = color.__qualname__.split(".")[0]
        cells = dict(
            zip(
                color.__code__.co_freevars,
                (c.cell_contents for c in color.__closure__ or ()),
            )
        )
        if kind not in (
            "planks",
            "tiles",
        ):  # stripes or a sheen: the colour most of it has
            return paint(
                cells["base"] if "base" in cells else color(np.zeros((1, 3)))[0]
            )
        return {
            "pattern": kind,
            "color": paint(cells["base"]),
            "size": cells.get("wide") or cells.get("size"),
        }
    return "#" + "".join(
        f"{int(np.clip(v, 0, 255)):02x}" for v in np.asarray(color)[:3]
    )


def dressing():
    """Scenery in both the walk-through and the benchmark, outside the action space."""
    floor, top = scene.FLOOR, -440.0
    near, far, side = (
        scene.WALL,
        scene.WALL - 2 * (scene.WALL + scene.PACE),
        scene.WALL + scene.PACE,
    )
    added = []

    def box(low, high, skin, color):
        added.append(
            {
                "kind": "box",
                "low": list(map(float, low)),
                "high": list(map(float, high)),
                "color": color,
                "skin": skin,
                "added": True,
            }
        )

    def cupboard(x, z, wide, deep, low, high, skin, color, doors, along="x"):
        """A cupboard against a wall with seams between its doors and a bar handle on each."""
        span = (x, x + wide) if along == "x" else (z, z + wide)
        if along == "x":
            box(
                (x, low, min(z, z + deep)),
                (x + wide, high, max(z, z + deep)),
                skin,
                color,
            )
        else:
            box(
                (min(x, x + deep), low, z),
                (max(x, x + deep), high, z + wide),
                skin,
                color,
            )
        face = (z if along == "x" else x) + deep
        out = -1 if deep < 0 else 1
        for k in range(doors + 1):
            at = span[0] + (span[1] - span[0]) * k / doors
            if 0 < k < doors:
                lo, hi = sorted((face, face + out * 0.6))
                if along == "x":
                    box(
                        (at - 1, low + 3, lo),
                        (at + 1, high - 3, hi),
                        "paint",
                        "#2b2d30",
                    )
                else:
                    box(
                        (lo, low + 3, at - 1),
                        (hi, high - 3, at + 1),
                        "paint",
                        "#2b2d30",
                    )
            if k < doors:
                grip = at + (span[1] - span[0]) / doors * (0.86 if k % 2 == 0 else 0.14)
                middle, lo, hi = (low + high) / 2, *sorted((face, face + out * 5))
                if along == "x":
                    box(
                        (grip - 2, middle - 26, lo),
                        (grip + 2, middle + 26, hi),
                        "steel",
                        "#c9ced3",
                    )
                else:
                    box(
                        (lo, middle - 26, grip - 2),
                        (hi, middle + 26, grip + 2),
                        "steel",
                        "#c9ced3",
                    )

    # the stove wall: cupboards beside the hood, a fridge and a larder at the ends of the worktop
    cupboard(-520, near, 170, -110, -230, -70, "paint", "#eef0ee", 2)
    cupboard(190, near, 330, -110, -230, -70, "paint", "#eef0ee", 3)
    cupboard(560, near, 210, -190, -270, floor, "steel", "#c4c9ce", 2)
    cupboard(-770, near, 210, -190, -270, floor, "paint", "#7b8794", 2)
    # the shelf wall: a tall cupboard either side of the shelves
    cupboard(620, far, 300, 130, -250, floor, "wood", "#a9825a", 3)
    cupboard(-920, far, 300, 130, -250, floor, "wood", "#a9825a", 3)
    # the counter wall: a window over the bowls, with a sill
    box((side - 6, -230, -700), (side, -30, -80), "glow", "#dfeeff")
    for low, high in (((-246, -716), (-230, -64)), ((-30, -716), (-14, -64))):
        box((side - 14, low[0], low[1]), (side, high[0], high[1]), "paint", "#f4f2ec")
    for z in (-716, -398, -80):
        box((side - 14, -230, z), (side, -30, z + 16), "paint", "#f4f2ec")
    box((side - 30, -14, -730), (side, -6, -50), "stone", "#e8e4da")
    # the pass wall: a door to the dining room
    box((-side, -250, 330), (-side + 8, floor, 560), "wood", "#8f6c48")
    box((-side + 8, -30, 520), (-side + 16, -22, 548), "steel", "#c9ced3")
    for z in (316, 560):
        box((-side, -264, z), (-side + 12, floor, z + 14), "paint", "#f4f2ec")
    box((-side, -264, 316), (-side + 12, -250, 574), "paint", "#f4f2ec")
    # door seams on the three worktops' fronts, and a dark plinth under each
    for k in (-260, 0, 260):
        box((k - 1, 136, 475.4), (k + 1, 180, 476), "paint", "#2b2d30")
        for x in (846, -846.6):
            box(
                (x - 0.6 if x > 0 else x + 0.6, 136, -370 + k * 1.0 - 1),
                (x if x > 0 else x + 1.2, 180, -370 + k * 1.0 + 1),
                "paint",
                "#2b2d30",
            )
    box((-520, 180, 470), (520, floor, 476.5), "paint", "#26282b")
    box((840, 180, -890), (846.5, floor, 150), "paint", "#26282b")
    box((-846.5, 180, -890), (-840, floor, 150), "paint", "#26282b")
    # a cornice where the walls meet the ceiling
    for low, high in (
        ((-side, top, near - 14), (side, top + 14, near)),
        ((-side, top, far), (side, top + 14, far + 14)),
        ((side - 14, top, far), (side, top + 14, near)),
        ((-side, top, far), (-side + 14, top + 14, near)),
    ):
        box(low, high, "paint", "#f4f2ec")
    return [
        {
            **each,
            "low": [min(a, b) for a, b in zip(each["low"], each["high"])],
            "high": [max(a, b) for a, b in zip(each["low"], each["high"])],
        }
        for each in added
    ]


class Solids:
    """The kitchen drawing primitives, in stove-facing world coordinates."""

    def __init__(self):
        self.items = []

    def add(self, kind, color, **shape):
        if callable(color) and color.__name__ == "seared":
            shape["seared"] = True
        self.items.append({"kind": kind, **shape, "color": paint(color)})


@lru_cache(maxsize=1)
def room():
    found = Solids()
    scene.POSE[:] = [0, 0, 0]
    scene.ground(found, None)
    for turns, wall in enumerate(scene.VIEWS):
        scene.POSE[0] = turns
        scene.ROOMS[wall](found, None)
    return found.items + dressing()


def kitchen_scene(state, rising=None):
    """Collect all four walls in one pass, projecting heat cues separately."""
    with scene.DRAWING:
        found = Solids()
        views = [(wall, k) for k, wall in enumerate(scene.VIEWS)]

        def heat(spot, temp, done, size):
            if rising is not None:
                rising(scene.POSE[0], spot, temp, done, size)

        scene.contents(found, None, state, views, (0, 0), heat)
        return {
            "floor": scene.FLOOR,
            "wall": scene.WALL,
            "half": scene.HALF,
            "pace": scene.PACE,
            "solids": room() + found.items,
        }


class Renderer:
    """Serialize frame requests through one Chrome process across parallel shifts."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.picture = lru_cache(maxsize=128)(self._picture)
        atexit.register(self.close)

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait()
            self.process.stdout.close()
            self.process = None

    def _picture(self, request):
        with self.lock:
            if self.process is None:
                self.process = subprocess.Popen(
                    ["node", "scripts/kitchen.mjs"],
                    cwd=Path(__file__).resolve().parents[2] / "site",
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            self.process.stdin.write(request + b"\n")
            self.process.stdin.flush()
            data = self.process.stdout.readline()
            if not data:
                self.close()
                raise RuntimeError(
                    "Kitchen renderer stopped. Check Chrome and run npm ci in site/."
                )
            return base64.b64decode(data)


renderer = Renderer()


def draw(state):
    """Match the focal length and principal point that scene.area uses for clicks."""
    turns = scene.VIEWS.index(state["view"])
    right, back = state["eye"]
    x, z = scene.turned(right, scene.PACE - back, turns)
    steam = []

    def rising(wall, spot, temp, done, size):
        pose = [(wall - turns) % 4, right, back]
        x, y, deep = scene.at(spot, pose)
        if deep > 50 and 0 <= x < scene.WIDTH and 0 <= y < scene.ROOM:
            steam.append(
                (x, y, temp, done, size * spot[2] / deep * scene.FOCAL / 1000 * 1.6)
            )

    request = {
        "room": kitchen_scene(state, rising),
        "position": [x, 0, scene.PACE - z],
        "turns": turns,
        "focal": scene.FOCAL,
        "middle": scene.MIDDLE,
        "width": scene.WIDTH,
        "height": scene.ROOM,
    }
    png = renderer.picture(json.dumps(request, default=float).encode())
    image = Image.new("RGB", (scene.WIDTH, scene.HEIGHT))
    image.paste(Image.open(BytesIO(png)))
    d = ImageDraw.Draw(image, "RGBA")

    for cue in steam:
        scene.cue(d, *cue)
    return scene.with_hand(image, state["hand"])
