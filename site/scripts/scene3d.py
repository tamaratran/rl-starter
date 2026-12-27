"""Write Cottage Bowl's kitchen as a list of solids for the page's walk-through view.

    python site/scripts/scene3d.py

The environment's tracer draws one wall at a time from boxes, rods, eggs and cans. This
plays the drawing of seed 5 with the tracer swapped for a recorder, and puts every solid
in one frame: x to the right of the cook facing the stove, y down from the eye, z ahead.
"""

import json
from pathlib import Path

import numpy as np

from worlds.cottagebowl3d import CottageBowl3D, scene
from worlds.hotelroom import solid

OUT = Path(__file__).resolve().parents[1] / "public/rl/scenes/cottagebowl3d.json"


def paint(color):
    """A flat colour as hex, or the name and base colour of a pattern."""
    if callable(color):
        kind = color.__qualname__.split(".")[0]
        cells = dict(zip(color.__code__.co_freevars, (c.cell_contents for c in color.__closure__)))
        return {"pattern": kind, "color": paint(cells["base"]), "size": cells.get("wide") or cells.get("size")}
    return "#" + "".join(f"{int(np.clip(v, 0, 255)):02x}" for v in np.asarray(color)[:3])


def record(found, facing):
    reach = scene.ROOMY[0]

    def world(point):
        _, right, back = scene.POSE
        x, z = scene.turned(point[0] + right, point[2] + reach - back, facing)
        return [round(float(x), 1), round(float(point[1]), 1), round(float(z - reach), 1)]

    def sizes(radii):
        radii = [float(r) for r in radii]
        return radii[::-1] if facing % 2 else radii

    def box(c, z, low, high, color):
        a, b = world(low), world(high)
        found.append({"kind": "box", "low": np.minimum(a, b).tolist(), "high": np.maximum(a, b).tolist(), "color": paint(color)})

    def rod(c, z, a, b, radius, color):
        found.append({"kind": "rod", "a": world(a), "b": world(b), "radius": float(radius), "color": paint(color)})

    def egg(c, z, middle, radii, color):
        found.append({"kind": "egg", "middle": world(middle), "radii": sizes(radii), "color": paint(color)})

    def can(c, z, x, deep, foot, top, wide, narrow, color):
        x, _, deep = world((x, 0.0, deep))
        found.append({"kind": "can", "x": x, "z": deep, "foot": float(foot), "top": float(top), "wide": float(wide), "narrow": float(narrow), "color": paint(color)})

    return {"box": box, "rod": rod, "egg": egg, "can": can, "shadow": lambda *a, **k: None}


def main():
    env = CottageBowl3D()
    env.reset(seed=5)
    state = env.state()
    found, kept = [], {name: getattr(solid, name) for name in ("box", "rod", "egg", "can", "shadow")}
    moved, scene.moved = scene.moved, lambda color: color
    try:
        for facing, view in enumerate(scene.VIEWS):
            if facing % 2:
                continue  # each look draws the wall ahead and the two beside it
            scene.EMPTY.clear()
            for name, tool in record(found, facing).items():
                setattr(solid, name, tool)
            scene.draw(state | {"view": view, "eye": (0.0, 0.0)})
    finally:
        scene.moved = moved
        scene.EMPTY.clear()
        for name, tool in kept.items():
            setattr(solid, name, tool)
    solids = []
    for each in found:
        if each not in solids:
            solids.append(each)
    told = {"floor": scene.FLOOR, "wall": scene.WALL, "half": scene.WALL + scene.PACE, "pace": scene.PACE, "solids": solids}
    OUT.write_text(json.dumps(told, separators=(",", ":")) + "\n")
    print(len(found), "drawn,", len(solids), "solids,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
