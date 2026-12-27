"""Write Cottage Bowl's kitchen and the hotel room as lists of solids for the page's walk-through views.

    python site/scripts/scene3d.py

The environment's tracer draws one wall at a time from boxes, rods, eggs and cans. This
plays the drawing of seed 5 with the tracer swapped for a recorder, and puts every solid
in one frame: x to the right of the cook facing the stove, y down from the eye, z ahead.
It then adds cupboards, a window and a door the environment does not have, marked "added".

The hotel room's tracer draws each wall as its own room, 1040 wide. Here the four walls close
a square room 1280 across, each wall's furniture and things kept as far from its wall as drawn.
"""

import json
from pathlib import Path

import numpy as np

from worlds.cottagebowl3d import CottageBowl3D, scene
from worlds.hotelroom import solid

OUT = Path(__file__).resolve().parents[1] / "public/rl/scenes"


def paint(color):
    """A flat colour as hex, or the name and base colour of a pattern."""
    if callable(color):
        kind = color.__qualname__.split(".")[0]
        cells = dict(zip(color.__code__.co_freevars, (c.cell_contents for c in color.__closure__ or ())))
        if kind not in ("planks", "tiles"):  # stripes or a sheen: the colour most of it has
            return paint(cells["base"] if "base" in cells else color(np.zeros((1, 3)))[0])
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


def dressing():
    """Things a kitchen has that the environment does not draw, each marked as added for the page."""
    floor, top = scene.FLOOR, -440.0
    near, far, side = scene.WALL, scene.WALL - 2 * (scene.WALL + scene.PACE), scene.WALL + scene.PACE
    added = []

    def box(low, high, skin, color):
        added.append({"kind": "box", "low": list(map(float, low)), "high": list(map(float, high)), "color": color, "skin": skin, "added": True})

    def cupboard(x, z, wide, deep, low, high, skin, color, doors, along="x"):
        """A cupboard against a wall with seams between its doors and a bar handle on each."""
        span = (x, x + wide) if along == "x" else (z, z + wide)
        if along == "x":
            box((x, low, min(z, z + deep)), (x + wide, high, max(z, z + deep)), skin, color)
        else:
            box((min(x, x + deep), low, z), (max(x, x + deep), high, z + wide), skin, color)
        face = (z if along == "x" else x) + deep
        out = -1 if deep < 0 else 1
        for k in range(doors + 1):
            at = span[0] + (span[1] - span[0]) * k / doors
            if 0 < k < doors:
                lo, hi = sorted((face, face + out * 0.6))
                if along == "x":
                    box((at - 1, low + 3, lo), (at + 1, high - 3, hi), "paint", "#2b2d30")
                else:
                    box((lo, low + 3, at - 1), (hi, high - 3, at + 1), "paint", "#2b2d30")
            if k < doors:
                grip = at + (span[1] - span[0]) / doors * (0.86 if k % 2 == 0 else 0.14)
                middle, lo, hi = (low + high) / 2, *sorted((face, face + out * 5))
                if along == "x":
                    box((grip - 2, middle - 26, lo), (grip + 2, middle + 26, hi), "steel", "#c9ced3")
                else:
                    box((lo, middle - 26, grip - 2), (hi, middle + 26, grip + 2), "steel", "#c9ced3")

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
            box((x - 0.6 if x > 0 else x + 0.6, 136, -370 + k * 1.0 - 1), (x if x > 0 else x + 1.2, 180, -370 + k * 1.0 + 1), "paint", "#2b2d30")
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
    return [{**each, "low": [min(a, b) for a, b in zip(each["low"], each["high"])], "high": [max(a, b) for a, b in zip(each["low"], each["high"])]} for each in added]


def kitchen():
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
    told = {"floor": scene.FLOOR, "wall": scene.WALL, "half": scene.WALL + scene.PACE, "pace": scene.PACE, "solids": solids + dressing()}
    write("cottagebowl3d", told)


def hotel():
    """Seed 0 of the earthquake room before the shaking, its four walls closed into one room."""
    from worlds.hotelroom import scene as room
    from worlds.hotelroom.quake import HotelRoomQuake

    env = HotelRoomQuake(quake=True)
    env.reset(seed=0)
    state = env.state()
    half, found = 640.0, []
    names = ("box", "rod", "egg", "can", "shadow")
    kept = {name: getattr(room, name) for name in names}

    def tools(facing):
        def world(point):
            x, z = scene.turned(float(point[0]), float(point[2]) - room.WALL + half, facing)
            return [round(x, 1), round(float(point[1]), 1), round(z, 1)]

        def sizes(radii):
            radii = [float(r) for r in radii]
            return radii[::-1] if facing % 2 else radii

        def box(c, z, low, high, color):
            low, high = np.minimum(low, high).astype(float), np.maximum(low, high).astype(float)
            if low[2] <= 1:
                return  # the side walls, floor and ceiling of this wall's own room
            if high[0] - low[0] >= 2 * room.SIDE:
                low[0], high[0] = -half, half  # the wall and its skirting run on to the corners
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

    try:
        for facing, view in enumerate(room.VIEWS):
            for name, tool in tools(facing).items():
                setattr(room, name, tool)
            room.ROOMS[view](None, None)
            for item in state["items"]:
                if item["view"] == view and not item["packed"]:
                    at = room.stand(view, item["x"], item["y"], room.KINDS[item["kind"]][2])
                    for trace, *rest in room.parts(item["kind"], room.COLORS[item["color"]], item["striped"], at):
                        trace(None, None, *rest)
    finally:
        for name, tool in kept.items():
            setattr(room, name, tool)
    added = []

    def box(low, high, skin, color):
        low, high = [min(a, b) for a, b in zip(low, high)], [max(a, b) for a, b in zip(low, high)]
        added.append({"kind": "box", "low": list(map(float, low)), "high": list(map(float, high)), "color": color, "skin": skin, "added": True})

    floor, top = room.FLOOR, room.CEILING
    found.insert(0, {"kind": "box", "low": [-half, floor, -half], "high": [half, floor + 10, half], "color": {"pattern": "planks", "color": "#b98f63", "size": 70}})
    # a rug in the middle, and the door to the corridor in the corner past the wardrobe
    box((-230, floor - 3, -170), (230, floor, 170), "paint", "#8d5a4a")
    box((-half, -200, 395), (-half + 8, floor, 605), "wood", "#8f6c48")
    box((-half + 8, -20, 410), (-half + 16, -12, 438), "steel", "#c9ced3")
    for z in (381, 605):
        box((-half, -214, z), (-half + 12, floor, z + 14), "paint", "#f4f2ec")
    box((-half, -214, 381), (-half + 12, -200, 619), "paint", "#f4f2ec")
    for low, high in (
        ((-half, top, half - 12), (half, top + 12, half)),
        ((-half, top, -half), (half, top + 12, -half + 12)),
        ((half - 12, top, -half), (half, top + 12, half)),
        ((-half, top, -half), (-half + 12, top + 12, half)),
    ):
        box(low, high, "paint", "#f4f2ec")
    told = {"floor": floor, "wall": half, "half": half, "pace": 280.0, "ceiling": top, "solids": found + added}
    write("hotelquake", told)


def write(name, told):
    out = OUT / f"{name}.json"
    out.write_text(json.dumps(told, separators=(",", ":")) + "\n")
    print(name, len(told["solids"]), "solids,", out.stat().st_size, "bytes")


def main():
    kitchen()
    hotel()


if __name__ == "__main__":
    main()
