"""Shared hotelquake geometry for the site and the VM camera."""

import numpy as np

from worlds.walkthrough import render
from worlds.cottagebowl3d import scene
from worlds.cottagebowl3d.walk import paint
from . import scene as room
from PIL import Image


def geometry(state):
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
    told = {"floor": floor, "wall": half, "half": half, "pace": 360.0, "ceiling": top, "solids": found + added}
    return told


def draw(state):
    turns = room.VIEWS.index(state["view"])
    layout = geometry(state)
    x, z = scene.turned(0, layout["half"] - room.WALL, turns)
    frame = render("hotelquake", room=layout, position=[x, 0, -z], turns=turns,
                   width=room.WIDTH, height=room.ROOM, focal=room.FOCAL, middle=room.MIDDLE)
    image = Image.new("RGB", (room.WIDTH, room.HEIGHT))
    image.paste(frame)
    return room.suitcase(image, state)
