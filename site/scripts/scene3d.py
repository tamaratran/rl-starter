"""Write Cottage Bowl's kitchen, the hotel room and Cameraman's office as lists of solids for the page's walk-through views.

    python site/scripts/scene3d.py

The environment's tracer draws one wall at a time from boxes, rods, eggs and cans. This
plays the drawing of seed 5 with the tracer swapped for a recorder, and puts every solid
in one frame: x to the right of the cook facing the stove, y down from the eye, z ahead.
It then adds cupboards, a window and a door the environment does not have, marked "added".

The hotel room's tracer draws each wall as its own room, 1040 wide. Here the four walls close
a square room 1280 across, each wall's furniture and things kept as far from its wall as drawn.

Cameraman's office is painted flat through a lens, with no end walls and nothing behind the
camera. Its drawing is played with the lens and the brush swapped for recorders, between the
ends of the camera's slider; the six dancers stand as they do five seconds into the dance.

Mirror's cube is the tracer's own boxes on its table, each with a mirrored plate on every face
inside a rim of black plastic, as the tracer shades them. The page turns it; nobody walks.

Spacewalk's station is its own boxes and panel plates, with its stars, and its painted Earth
saved as one picture looking straight down. The page circles the station from the sunlit side.

Labyrinth's board is the picture the environment paints of it from straight above, laid on a
slab, with its walls standing on it as blocks and the marble as a ball. The board lies level.

Dockyard's yard is the environment's own list of painted flat surfaces (`scene.SURFACES`), each
written as a sheet with its picture. The environment only ever looks out of the cab, so it has no
cab body, wheels or roofs; the page adds plain ones.

Concert's hall is painted flat, back to front. Its walls, stage and fittings are taken from the
calls `scene.hall` makes to its camera, each given a little thickness. Its people are painted as
flat figures; the page stands a simple solid figure where each one is, in the colours, height,
build, hair, hat and pose the environment deals them.
"""

import json
import shutil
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
    told = {"floor": floor, "wall": half, "half": half, "pace": 360.0, "ceiling": top, "solids": found + added}
    write("hotelquake", told)


class Spot:
    """Where a recorded lens puts a point: the point itself, plus any shift added in the picture."""

    def __init__(self, point, shift=0.0):
        self.point, self.shift = np.asarray(point, float), shift

    def __iter__(self):
        return iter((Spot(self.point), Spot(self.point)))

    def __add__(self, more):
        return Spot(self.point, self.shift + more)

    def __sub__(self, less):
        return Spot(self.point, self.shift - less)


def office():
    """The office between the ends of the camera's slider, and the cast at frame 40."""
    from worlds.cameraman import scene as film
    from worlds.cameraman import tracked
    from worlds.cameraman.moving import HIGH, LOW

    middle = (LOW[0] + HIGH[0]) / 2 * film.WIDTH
    ends = (LOW[0] * film.WIDTH - 110, HIGH[0] * film.WIDTH + 110)  # the page's end walls
    back = -150.0  # the page's wall behind the camera
    found = []

    def put(low, high, color, skin="paint"):
        low, high = np.minimum(low, high).astype(float), np.maximum(low, high).astype(float)
        if low[0] < ends[0] - 0.01 and high[0] > ends[1] + 0.01:
            low[0], high[0] = ends  # runs the length of the room
        elif low[0] < ends[0] + 4 or high[0] > ends[1] - 4:
            return  # one of the row that would stand in or past an end wall
        low[0] -= middle
        high[0] -= middle
        told = {"kind": "box", "low": low.round(1).tolist(), "high": high.round(1).tolist(), "color": color}
        found.append(told | ({"skin": skin} if skin else {}))

    def flat(low, high, thick):
        """A painted face or line as a thin slab, standing proud of what it is painted on."""
        low, high = np.minimum(low, high).astype(float), np.maximum(low, high).astype(float)
        for axis in (1, 2):
            if high[axis] - low[axis] < 0.01:
                if axis == 1 and low[1] < 0:
                    high[1] += thick  # under the ceiling
                else:
                    low[axis] -= thick  # on the floor, or on the window wall
        return low, high

    class Lens:
        at = np.array([middle, 0.0, 0.0])
        focal = film.WALL - 52  # so the plant's leaves come out at their size in the room

        def see(self, point):
            return Spot(point)

        def face(self, d, corners, fill, outline=None):
            corners = np.asarray(corners, float)
            low, high = corners.min(axis=0), corners.max(axis=0)
            if high[1] - low[1] < 0.01 and high[2] - low[2] > 500:
                if low[1] > 0:  # the carpet; the ceiling is left to the page
                    low[2] = back
                    put(low, high + (0, 10, 0), fill, None)
                return
            lamp = high[1] - low[1] < 0.01
            pane = fill in ("#a9c1c9", "#c4d8de")
            put(*flat(low, high, 3 if lamp else 2 if fill == "#c4d8de" else 1), fill, "lamp" if lamp else "pane" if pane else "paint")

        def box(self, d, low, high, color):
            put(np.asarray(low, float), np.asarray(high, float), color)

    class Brush:
        def rectangle(self, *a, **k):
            pass

        def line(self, ends_, fill, width=1):
            a, b = (spot.point for spot in ends_)
            wide = max(width / film.FINE, 1.5)
            if np.count_nonzero(np.abs(a - b) > 0.01) > 1:  # a tape cross on the carpet
                a, b = a - (middle, 1, 0), b - (middle, 1, 0)
                found.append({"kind": "rod", "a": a.round(1).tolist(), "b": b.round(1).tolist(), "radius": 1.5, "color": fill, "skin": "paint"})
                return
            along = int(np.argmax(np.abs(a - b)))
            low, high = np.minimum(a, b), np.maximum(a, b)
            on_wall = abs(a[2] - film.WALL) < 0.01
            for axis in range(3):
                if axis != along:
                    low[axis] -= wide / 2
                    high[axis] += wide / 2
            if on_wall:
                low[2], high[2] = film.WALL - 3, film.WALL
            else:
                low[1], high[1] = film.FLOOR - 0.6, film.FLOOR
                low[2] = back if along == 2 else low[2]
            put(low, high, fill)

        def ellipse(self, box, fill):
            x0, y0, x1, y1 = box
            at = x0.point + ((x0.shift + x1.shift) / 2, (y0.shift + y1.shift) / 2, 0)
            radii = [(x1.shift - x0.shift) / 2, (y1.shift - y0.shift) / 2, (x1.shift - x0.shift) / 2]
            if ends[0] < at[0] < ends[1]:
                at = at - (middle, 0, 0)
                found.append({"kind": "egg", "middle": at.round(1).tolist(), "radii": [round(r, 1) for r in radii], "color": fill, "skin": "paint"})

    kept = film.ImageDraw
    film.ImageDraw = type("Draw", (), {"Draw": staticmethod(lambda image: Brush())})
    try:
        film.office(Lens())
    finally:
        film.ImageDraw = kept
    put((ends[0] - 1, film.CEILING, film.WALL), (ends[1] + 1, film.FLOOR, film.WALL + 10), "#d9d2c4", None)  # the picture's ground colour is the window wall
    for dancer in range(film.SHOTS):
        points, away = tracked.stand(dancer, 40, False)
        parts, _, _ = film.solids(points, film.WARDROBE[dancer])
        step = np.array([-middle, 0, away - film.STAGE])
        for a, b, radius, color in parts:
            a, b = np.asarray(a, float) + step, np.asarray(b, float) + step
            if np.allclose(a, b):
                found.append({"kind": "egg", "middle": a.round(1).tolist(), "radii": [round(float(radius), 1)] * 3, "color": color, "skin": "paint"})
            else:
                found.append({"kind": "rod", "a": a.round(1).tolist(), "b": b.round(1).tolist(), "radius": round(float(radius), 1), "color": color, "skin": "paint"})
    added = []

    def box(low, high, skin, color):
        low, high = [min(a, b) for a, b in zip(low, high)], [max(a, b) for a, b in zip(low, high)]
        added.append({"kind": "box", "low": list(map(float, low)), "high": list(map(float, high)), "color": color, "skin": skin, "added": True})

    floor, top, wall = film.FLOOR, film.CEILING, film.WALL
    left, right = ends[0] - middle, ends[1] - middle
    wallpaint = "#d9d2c4"
    box((left - 10, top, back), (left, floor, wall), None, wallpaint)
    box((right, top, back), (right + 10, floor, wall), None, wallpaint)
    box((left, top, back - 10), (right, floor, back), None, wallpaint)
    for low, high in (((left, floor - 5, back), (left + 2, floor, wall)), ((right - 2, floor - 5, back), (right, floor, wall)), ((left, floor - 5, back), (right, floor, back + 2))):
        box(low, high, "paint", "#efe9dc")
    # a door in the end wall, and the camera's slider rail with the camera on it, where the lens is
    box((right - 4, floor - 250, 300), (right, floor, 420), "wood", "#8f6c48")
    box((right - 10, floor - 130, 318), (right - 4, floor - 124, 336), "steel", "#c9ced3")
    low_x, high_x = LOW[0] * film.WIDTH - middle, HIGH[0] * film.WIDTH - middle
    box((low_x, 34, -6), (high_x, 40, 6), "steel", "#8d949a")
    for x in (low_x, 0.0, high_x - 8):
        box((x, 40, -4), (x + 8, floor, 4), "paint", "#2b2d31")
    box((-12, 8, -34), (12, 34, -4), "paint", "#26282d")
    for solid_ in added:
        if solid_["skin"] is None:
            del solid_["skin"]
    told = {"floor": floor, "wall": wall, "half": (wall - back) / 2, "across": (right - left) / 2, "pace": (wall - back) / 2 - 110, "ceiling": top, "start": [0.0, 330.0], "solids": found + added}
    write("cameraman", told)


def cube():
    """Seed 0 of Mirror, scrambled by 6 turns, as it rests on the table for the first photograph."""
    from worlds.mirror import Mirror
    from worlds.mirror import scene as shot

    env = Mirror()
    env.reset(seed=0, options={"depth": 6})
    unit = 100.0  # the walk-through's lights and lens are set for rooms hundreds of units across
    ends = env.boxes() * shot.SCALE * unit
    # the tracer has y up and the lens on +z; here y is down and z ahead, the same handedness
    ends = ends * (1, -1, -1)
    lows, highs = ends.min(axis=1), ends.max(axis=1)
    floor = float(highs[:, 1].max())
    rim, proud = shot.RIM * shot.SCALE * unit, 0.4
    chrome, plastic = paint(shot.CHROME * 255), "#141416"
    found = [{"kind": "box", "low": [-900.0, floor, -900.0], "high": [900.0, floor + 40, 900.0], "color": "#a8794c", "skin": "wood"}]
    for low, high in zip(lows, highs):
        found.append({"kind": "box", "low": low.round(2).tolist(), "high": high.round(2).tolist(), "color": plastic, "skin": "paint"})
        for axis in range(3):
            for side in (0, 1):
                a, b = low + rim, high - rim
                if (b <= a).any():
                    continue
                a[axis], b[axis] = (low[axis] - proud, low[axis]) if side == 0 else (high[axis], high[axis] + proud)
                found.append({"kind": "box", "low": a.round(2).tolist(), "high": b.round(2).tolist(), "color": chrome, "skin": "mirror"})
    middle = [0.0, round(float(lows[:, 1].min() + floor) / 2, 1), 0.0]
    far = float(np.linalg.norm(shot.CAMERA)) * unit
    told = {"floor": floor, "wall": 900.0, "half": 900.0, "pace": 0.0, "turn": {"about": middle, "far": round(far * 0.62, 1)}, "solids": found}
    write("mirror", told)


def station():
    """Seed 0 of Spacewalk at the start of the walk: the station, its panels, the tether, the sky."""
    from PIL import Image

    from worlds.spacewalk3d import Spacewalk3D
    from worlds.spacewalk3d import scene as space

    env = Spacewalk3D()
    env.reset(seed=0)
    state = env.state()
    unit = 20.0

    def world(p):
        """The station has z up and y ahead; here y is down and z ahead, the same handedness."""
        x, y, z = (float(v) * unit for v in p)
        return [round(x, 1), round(-z, 1), round(y, 1)]

    def block(low, high, color, skin="paint", **more):
        a, b = np.array(world(low)), np.array(world(high))
        return {"kind": "box", "low": np.minimum(a, b).tolist(), "high": np.maximum(a, b).tolist(), "color": color, "skin": skin} | more

    boxes, sites = space.STATIONS[state.get("station", "small")]
    found = [block(low, high, color) for low, high, color in boxes]
    broken = state.get("faults", () if state["repaired"] else (state["site"],))
    marks = [(space.AIRLOCK, 0.9, "#282e34", "#46e678")]
    marks += [(site, 0.55, *(("#ffb000", "#1e1808") if k in broken else ("#768496", "#465060"))) for k, site in enumerate(sites)]
    for (point, out), size, fill, edge in marks:
        point, out = np.array(point, float), np.array(out, float)
        across = (1 - np.abs(out)) * size
        found.append(block(point - across, point + across + 0.04 * out, edge))
        found.append(block(point - across * 0.82, point + across * 0.82 + 0.07 * out, fill))
    at = np.asarray(state["at"], float)
    ahead, right, up = space.axes(state["yaw"], state["pitch"])
    hip = at - 0.45 * up + 0.25 * ahead + 0.2 * right
    found.append({"kind": "rod", "a": world(hip), "b": world(space.AIRLOCK[0]), "radius": 0.8, "color": "#ece2be", "skin": "paint"})
    # the environment draws from inside the helmet and has no astronaut to show; the page adds one
    found.append({"kind": "egg", "middle": world(at - 0.35 * up), "radii": [7.0, 7.0, 11.0], "color": "#f1f0ec", "skin": "paint", "added": True})
    found.append({"kind": "egg", "middle": world(at + 0.2 * up), "radii": [5.0, 5.0, 5.0], "color": "#c9a24a", "skin": "steel", "added": True})
    spots, glints = space.stars()
    stars = [round(float(v), 3) for spot in spots if -spot[2] < space.EARTH for v in (spot[0], spot[2], -spot[1])]
    # the Earth as `sky` paints it, for every direction below the station, seen from straight above
    size = 768
    grid = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(grid, -grid)
    down = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    cloud = np.sin(x * 9 + np.sin(y * 7) * 2) * np.sin(y * 11)
    land = np.sin(x * 3.1 + 1) * np.sin(y * 2.3 + 2) > 0.45
    ground = np.where(land[..., None], (58, 98, 62), (24, 70, 140)).astype(float)
    ground += np.clip(cloud, 0, 1)[..., None] * 150
    ground *= np.clip((down - space.EARTH) * 6 + 0.55, 0.3, 1)[..., None]
    glow = np.clip(1 - np.abs(down - space.EARTH) * 28, 0, 1)[..., None] * np.array((90, 150, 255))
    image = np.where((down > space.EARTH)[..., None], ground, 4.0) + glow
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(OUT / "spacewalk3d-earth.jpg", quality=86)
    sun = space.LIGHT / np.linalg.norm(space.LIGHT)
    told = {
        "floor": 0.0, "wall": 0.0, "half": 0.0, "pace": 0.0,
        "turn": {"about": [0.0, 0.0, 0.0], "far": 900.0, "look": [2.5, -0.55], "sky": {"earth": "/rl/scenes/spacewalk3d-earth.jpg", "stars": stars, "sun": [round(float(sun[0]), 3), round(float(sun[2]), 3), round(float(-sun[1]), 3)]}},
        "solids": found,
    }
    write("spacewalk3d", told)


def labyrinth():
    """Seed 0 of the line labyrinth, marble at the start, board level."""
    from worlds.labyrinth import look
    from worlds.labyrinth.line import LabyrinthLine

    env = LabyrinthLine()
    env.reset(seed=0)
    state = env.state()
    unit, cols, rows, edge = 60.0, look.COLS, look.ROWS, look.EDGE
    top = look.board(state).convert("RGB")
    top.resize((top.width * 2 // 3, top.height * 2 // 3)).save(OUT / "labyrinth-board.jpg", quality=86)

    def block(left, up, right, base, low, high, color, skin, **more):
        """A box over part of the board, between two heights above it. x is to the right and z away from the player."""
        a = ((left - cols / 2) * unit, -high * unit, (rows / 2 - base) * unit)
        b = ((right - cols / 2) * unit, -low * unit, (rows / 2 - up) * unit)
        return {"kind": "box", "low": [round(v, 1) for v in a], "high": [round(v, 1) for v in b], "color": color, "skin": skin} | more

    found = [
        block(-15, -15, cols + 15, rows + 15, -0.6, -0.5, "#6b4a2e", "wood", added=True),  # a table to stand on
        block(-edge, -edge, cols + edge, rows + edge, -0.5, 0, "#5a3a22", "paint", picture="/rl/scenes/labyrinth-board.jpg"),
    ]
    found += [block(*bar, 0, look.TALL, "#a8743f", "wood") for bar in state["bars"]]
    x, y = state["ball"]
    found.append({"kind": "egg", "middle": [round((x - cols / 2) * unit, 1), -look.BALL * unit, round((rows / 2 - y) * unit, 1)], "radii": [look.BALL * unit] * 3, "color": "#dfe4ea", "skin": "steel"})
    told = {"floor": 0.5 * unit, "wall": 900.0, "half": 900.0, "pace": 0.0, "turn": {"about": [0.0, 0.0, 0.0], "far": 900.0, "look": [0.0, -0.95]}, "solids": found}
    write("labyrinth", told)


def dockyard():
    """Seed 0 of Dockyard before the first move: every surface the environment paints, seen from outside."""
    from math import cos, sin

    from PIL import Image

    from truckpark import physics
    from worlds.dockyard3d import Dockyard3DEnv
    from worlds.dockyard3d import scene as yard

    env = Dockyard3DEnv()
    env.reset(seed=0)
    pose = env.pose
    unit = 20.0
    web = Path(yard.__file__).with_name("web")
    pictures = OUT / "dockyard3d"
    pictures.mkdir(exist_ok=True)

    def world(p):
        """The yard has x east, y north and z up, in metres; here y is down and z ahead."""
        return [round(p[0] * unit, 1), round(-p[2] * unit, 1), round(p[1] * unit, 1)]

    def placed(p, frame):
        """A point of the cab or the trailer, where the pose puts it in the yard."""
        if frame not in ("cab", "trailer"):
            return np.array(p, float)
        turn = getattr(pose, frame)
        c, s = cos(turn), sin(turn)
        return np.array((pose.x + p[0] * c - p[1] * s, pose.y + p[0] * s + p[1] * c, p[2]))

    def block(low, high, color, frame="yard", skin="paint", **more):
        a, b = np.array(world(placed(low, frame))), np.array(world(placed(high, frame)))
        return {"kind": "box", "low": np.minimum(a, b).tolist(), "high": np.maximum(a, b).tolist(), "color": color, "skin": skin} | more

    found, seen = [], set()
    for k, each in enumerate(yard.SURFACES):
        if each.texture not in seen:
            seen.add(each.texture)
            if each.texture == "paving":  # the crop `render._texture` takes for bare paving
                Image.open(web / "ground.webp").crop((40, 1130, 520, 1500)).save(pictures / "paving.webp", quality=85)
            else:
                shutil.copy(web / f"{each.texture}.webp", pictures / f"{each.texture}.webp")
        origin = np.array(each.origin, float)
        corner = [origin, origin + each.across, origin + each.down]
        if each.frame != "sky" and abs(each.down[2]) < 1e-9:
            # the environment draws back to front with no depth test; here each flat layer sits a hair above the last
            corner = [p + (0, 0, 0.004 * (k % 40)) for p in corner]
        a, b, c = (placed(p, each.frame) for p in corner)
        with Image.open(pictures / f"{each.texture}.webp") as picture:
            clear = picture.mode == "RGBA"
        found.append({
            "kind": "sheet", "origin": world(a), "across": world(b - a), "down": world(c - a),
            "picture": f"/rl/scenes/dockyard3d/{each.texture}.webp", "flip": each.flip, "clear": clear and each.texture != "paving", "soft": each.texture == "shadow",
        })
    # beyond its paving the environment paints one flat colour
    found.append(block((-150, -150, -1), (150, 150, -0.03), "#83796a"))
    # added for the page: roofs behind the painted fronts, the trailer's roof and back, a cab, wheels
    west = physics.YARD.bounds[0]
    back, south, _, north = physics.WALLS["back wall"].bounds
    gate, width, roof = physics.ENTRANCE + 0.06, physics.YARD.bounds[3], "#7c7f80"
    found += [
        block((gate, 0, 0), (back + 14, south - 0.06, 6.98), roof, added=True),
        block((gate, north + 0.06, 0), (back + 14, width, 6.98), roof, added=True),
        block((gate, south - 0.06, 4.96), (back + 14, north + 0.06, 6.98), roof, added=True),
        block((back + 0.06, south - 0.06, 0), (back + 14, north + 0.06, 4.96), roof, added=True),
        block((west - 24, -4, 0), (west - 10.06, 21, 7.28), roof, added=True),
        block((-4, 43.06, 0), (22, 57, 6.98), roof, added=True),
        block((7, -23, 0), (36, -9.06, 6.98), roof, added=True),
    ]
    for name, parked in physics.WALLS.items():
        if name.startswith("parked trailer"):
            x0, y0, x1, y1 = parked.bounds
            found.append(block((x0 + 0.03, y0 + 0.03, 1.15), (x1 - 0.03, y1 - 0.03, 3.88), "#d9d7d0", added=True))
    found.append(block((physics.REAR + 0.02, -1.23, 1.15), (0.83, 1.23, 3.93), "#d9d7d0", "trailer", added=True))
    found.append(block((-1.2, -1.14, 0.75), (3.75, 1.14, 1.3), "#2a2c30", "cab", added=True))  # chassis
    found.append(block((1.0, -1.14, 1.05), (3.75, 1.14, 3.1), "#b3261e", "cab", added=True))  # cab body
    found.append(block((3.74, -1.0, 2.0), (3.8, 1.0, 2.9), "#1b2530", "cab", skin="pane", added=True))  # windscreen
    for x in (3.0, 0.0, -1.0):  # the trailer's own wheels are in its painted sides
        for y in (-1.02, 1.02):
            found.append({"kind": "egg", "middle": world(placed((x, y, 0.52), "cab")), "radii": [0.52 * unit, 0.52 * unit, 0.13 * unit], "color": "#17181a", "skin": "paint", "added": True})
    about = placed((physics.REAR / 2 + 1.5, 0, 1.8), "trailer")
    # the eye stops half a metre short of each building's front; three.js has z towards the south
    keep = [(west - 9.5) * unit, (physics.ENTRANCE - 0.5) * unit, -42.5 * unit, 8.5 * unit]
    told = {
        "floor": 0.0, "wall": 0.0, "half": 0.0, "pace": 0.0,
        "turn": {"about": world(about), "far": 420.0, "span": [0.6, 1.15], "keep": keep, "look": [-2.2, -0.42], "open": "#83796a"},
        "solids": found,
    }
    write("dockyard3d", told)


def concert():
    """Seed 0 of Concert at the first moment: the hall, the band and all 330 people."""
    from worlds.concert3d import Concert3D
    from worlds.concert3d import scene as hall

    env = Concert3D()
    env.reset(seed=0)
    state = env.state()
    wide, deep = state["hall"]
    unit = 119.0  # the page's units in one metre
    LIT = {*hall.SCREEN, "#7d6cf0", "#ff5fb0", "#ffd0e6", "#2fae62", "#ffca7a", "#fff4d6", "#ffd38a", "#7dffb0", "#ffd36a", "#ff6b6b", "#ff5a4a", "#dfeaff"}
    found = []

    def world(x, y, up):
        """The hall has x across, y from the back wall to the stage, and up; here y is down from the eye and z ahead."""
        return [round((x - wide / 2) * unit, 1), round((hall.EYE - up) * unit, 1), round((y - deep / 2) * unit, 1)]

    def paint(fill):
        return fill if isinstance(fill, str) else "#%02x%02x%02x" % tuple(int(v) for v in fill[:3])

    def block(x0, x1, y0, y1, low, high, fill, **more):
        a, b = np.array(world(x0, y0, low)), np.array(world(x1, y1, high))
        fill = paint(fill)
        skin = "lamp" if fill in LIT else "paint"
        found.append({"kind": "box", "low": np.minimum(a, b).tolist(), "high": np.maximum(a, b).tolist(), "color": fill, "skin": skin} | more)

    class Record:
        """Stands in for the environment's camera and keeps what it is asked to draw."""

        spot = np.array([wide / 2, -100.0])
        right = np.array([1.0, 0.0])
        laid = {}

        def view(self, points):  # nothing is ever in front of this camera, so line drawings are skipped
            return np.full((len(points), 3), -1.0)

        def wall(self, draw, a, b, low, high, fill):
            # a flat upright panel: its painted face stays where it is, and it gets 2 cm behind it
            (ax, ay), (bx, by) = a, b
            key = (round(ax, 1), round(ay, 1), round(bx, 1), round(by, 1))
            proud = 0.002 * self.laid.get(key, 0)  # panels painted over one another, in order
            self.laid[key] = self.laid.get(key, 0) + 1
            back = 0.3 if high - low >= hall.TOP else 0.02
            if abs(ax - bx) < 1e-9:  # faces along x, toward the middle of the hall
                way = 1 if ax < wide / 2 else -1
                block(ax - way * back, ax + way * proud, ay, by, low, high, fill)
            else:
                way = 1 if ay < deep / 2 else -1
                block(ax, bx, ay - way * back, ay + way * proud, low, high, fill)

        def slab(self, draw, x0, x1, y0, y1, up, fill):
            block(x0, x1, y0, y1, *((up, up + 0.05) if up > hall.EYE else (up - 0.05, up)), fill)

        def box(self, draw, x0, x1, y0, y1, low, high, fill, lid=None):
            block(x0, x1, y0, y1, low, high, fill)

        def dot(self, draw, point, radius, fill):
            fill = paint(fill)
            found.append({"kind": "egg", "middle": world(*point), "radii": [round(radius * unit, 1)] * 3, "color": fill, "skin": "lamp" if point[2] > 5 else "paint"})

        def polygon(self, draw, corners, fill):
            # the round shapes painted flat on a wall: a disc as wide and as tall, a hair proud of it
            low, high = np.min(corners, axis=0), np.max(corners, axis=0)
            radii = np.maximum((high - low) / 2, 0.012) * unit
            found.append({"kind": "egg", "middle": world(*((low + high) / 2)), "radii": [round(float(radii[0]), 1), round(float(radii[2]), 1), round(float(radii[1]), 1)], "color": paint(fill), "skin": "paint"})
            return 0.0

    class Blank:
        def __getattr__(self, name):
            return lambda *a, **k: None

    def figure(draw, cam, at, who, base=0.0, facing=None):
        """A simple solid person where the environment paints a flat one. `facing` -1 looks back at the hall."""
        x, y = float(at[0]), float(at[1])
        tall, sw = float(who["height"]), float(who["build"])
        way = -1 if facing is not None and facing < 0 else 1  # the crowd faces the stage
        top, skin, hair = paint(who["top"]), paint(who["skin"]), paint(who["hair"])

        def part(kind, color, **more):
            found.append({"kind": kind, "color": color, "skin": "paint", "added": True} | more)

        def spot(a, ahead, up):
            return world(x + a * way, y + ahead * way, base + up)

        def r(*sizes):
            return [round(v * unit, 1) for v in sizes]

        def limb(color, a, b, radius):
            part("rod", color, a=spot(*a), b=spot(*b), radius=round(radius * unit, 1))

        def ball(color, middle, across, high, deep_):
            part("egg", color, middle=spot(*middle), radii=r(across, high, deep_))

        legs, shoes, dark = paint(who["legs"]), paint(who["shoes"]), paint(hall.shade(who["top"], 0.72))
        hip, shoulder, crown, pose = 0.47 * tall, 0.8 * tall, tall, who["pose"]
        # the environment deals no face or cut of clothes, so the page deals each person their own, the same every time
        deal = np.random.default_rng([int(x * 1000), int(y * 1000), 7])
        wear = "hoodie" if who["hood"] else str(deal.choice(["tee", "tee", "jacket", "stripes", "long", "vest"]))
        below = str(deal.choice(["trousers", "trousers", "trousers", "shorts", "skirt"]))
        other = paint(deal.choice(["#f2efe8", "#1c1c22", "#d9d2c0", "#8a8f9a", "#f4c542", "#c9463d"]))
        bare = wear in ("tee", "vest")
        for s in (-1, 1):  # thigh, shin, and a shoe with a sole
            foot = s * sw * 0.45
            limb(legs if below != "skirt" else skin, (foot, 0, hip), (foot, 0.01, 0.27 * tall), 0.08 if below != "skirt" else 0.06)
            limb(legs if below == "trousers" else skin, (foot, 0.01, 0.27 * tall), (foot, 0, 0.09), 0.062 if below == "trousers" else 0.05)
            if below != "trousers":  # socks
                limb(other, (foot, 0.005, 0.17), (foot, 0, 0.09), 0.053)
            ball(shoes, (foot, 0.05, 0.05), 0.058, 0.05, 0.135)
            ball("#101012", (foot, 0.05, 0.018), 0.06, 0.018, 0.14)
        ball(legs, (0, 0, hip + 0.02), sw * 0.86, 0.1, 0.125)
        if below == "skirt":
            ball(legs, (0, 0, hip - 0.1), sw * 1.05, 0.2, 0.17)
        # chest and shoulders in the colour the environment deals, cut as this person's own top
        ball(top, (0, 0, 0.655 * tall), sw * 0.95, 0.2 * tall, 0.135)
        limb(top, (-sw * 0.82, 0, shoulder - 0.02), (sw * 0.82, 0, shoulder - 0.02), 0.075)
        ball(skin, (0, 0.045, 0.835 * tall), 0.045, 0.03, 0.03)
        if wear in ("hoodie", "long"):  # a darker hem
            ball(dark, (0, 0, hip + 0.085), sw * 0.9, 0.035, 0.13)
        if wear == "hoodie":  # a hood on the back, a pocket and two cords on the front
            ball(paint(hall.shade(who["top"], 0.84)), (0, -0.09, 0.815 * tall), 0.115, 0.075, 0.065)
            ball(dark, (0, 0.105, 0.56 * tall), sw * 0.5, 0.05, 0.03)
            for s in (-1, 1):
                limb(other, (s * 0.025, 0.12, 0.79 * tall), (s * 0.03, 0.135, 0.7 * tall), 0.005)
        if wear == "jacket":  # worn open over a shirt, with a collar
            ball(other, (0, 0.03, 0.66 * tall), sw * 0.42, 0.19 * tall, 0.118)
            for s in (-1, 1):
                limb(dark, (s * 0.03, 0.06, 0.845 * tall), (s * 0.085, 0.03, 0.815 * tall), 0.016)
        if wear == "stripes":
            for up_ in (0.56, 0.62, 0.68, 0.74):
                wide_ = (1 - ((up_ - 0.655) / 0.2) ** 2) ** 0.5
                ball(other, (0, 0, up_ * tall), sw * 0.96 * wide_, 0.014, 0.137 * wide_)
        if wear == "tee":  # something printed on the chest
            ball(other, (0, 0.118, 0.7 * tall), 0.06, 0.05, 0.014)
        up = {"phone": (1,), "fist": (1,), "hands": (-1, 1), "clap": (-1, 1)}.get(pose, ())
        for s in (-1, 1):  # upper arm, elbow, forearm, cuff, and a hand with a thumb
            if s in up:
                wrist = (s * sw * (0.25 if pose == "clap" else 0.85), 0.12, tall + 0.14)
                elbow, tip = (s * (sw + 0.1), 0.06, 0.93 * tall), (0, 0, 0.075)
            else:
                wrist = (s * (sw + 0.045), 0.05, 0.47 * tall)
                elbow, tip = (s * (sw + 0.055), -0.02, 0.63 * tall), (0, 0.01, -0.075)
            root = (s * sw * 0.92, 0, shoulder - 0.02)
            if wear == "vest":
                limb(skin, root, elbow, 0.042)
            elif wear == "tee":  # a sleeve to halfway down the upper arm
                half = tuple((a + b) / 2 for a, b in zip(root, elbow))
                limb(top, root, half, 0.054)
                limb(skin, half, elbow, 0.04)
            else:
                limb(top, root, elbow, 0.052)
            limb(skin if bare else top, elbow, wrist, 0.036 if bare else 0.043)
            if not bare:
                ball(dark, wrist, 0.046, 0.02, 0.046)
            elif deal.random() < 0.3:  # a wristband or a watch
                ball(other, wrist, 0.04, 0.014, 0.04)
            palm = tuple(a + b * 0.55 for a, b in zip(wrist, tip))
            if s in up and pose == "fist":
                ball(skin, palm, 0.045, 0.045, 0.045)
            else:
                ball(skin, palm, 0.04, 0.05, 0.022)
                ball(skin, tuple(a + b * 1.25 for a, b in zip(wrist, tip)), 0.034, 0.04, 0.016)  # fingers
                limb(skin, palm, (palm[0] - s * 0.045, palm[1] + 0.02, palm[2] + tip[2] * 0.3), 0.012)  # thumb
            if s in up and pose == "phone":  # the lit screen faces whoever stands behind
                a, b = np.array(spot(wrist[0] - 0.04, wrist[1] - 0.03, wrist[2] + 0.03)), np.array(spot(wrist[0] + 0.04, wrist[1] - 0.02, wrist[2] + 0.19))
                found.append({"kind": "box", "low": np.minimum(a, b).tolist(), "high": np.maximum(a, b).tolist(), "color": "#101014", "skin": "paint", "added": True})
                a, b = np.array(spot(wrist[0] - 0.034, wrist[1] - 0.033, wrist[2] + 0.04)), np.array(spot(wrist[0] + 0.034, wrist[1] - 0.03, wrist[2] + 0.18))
                found.append({"kind": "box", "low": np.minimum(a, b).tolist(), "high": np.maximum(a, b).tolist(), "color": "#dfeaff", "skin": "lamp", "added": True})
        # a head with this person's own face: its width, ears, eyes, brows, nose, mouth, and for some glasses or a beard
        broad, jaw = deal.uniform(0.084, 0.096), deal.uniform(0.0, 0.02)
        apart, eye = deal.uniform(0.029, 0.039), deal.uniform(0.75, 1.25)
        iris = paint(deal.choice(["#17120f", "#3a2a1c", "#2f4a63", "#3f5a3a"]))
        brow, slant = deal.uniform(0.004, 0.0075), deal.uniform(-0.006, 0.002)
        nose, mouth = deal.uniform(0.7, 1.4), str(deal.choice(["shut", "shut", "smile", "open", "open"]))
        limb(skin, (0, 0, 0.82 * tall), (0, 0, 0.88 * tall), 0.045)
        ball(skin, (0, 0, crown - 0.115), broad, 0.115, 0.1)
        ball(skin, (0, 0.012, crown - 0.165), broad * 0.78 + jaw, 0.06, 0.082)
        shadow, lips = paint(hall.shade(who["skin"], 0.82)), paint(hall.shade(who["skin"], 0.6))
        for s in (-1, 1):
            ball(skin, (s * broad, -0.005, crown - 0.125), 0.014, 0.028, 0.018)
            ball("#f4f1ea", (s * apart, 0.087, crown - 0.108), 0.014 * eye, 0.009 * eye, 0.008)
            ball(iris, (s * apart, 0.092, crown - 0.108), 0.007 * eye, 0.007 * eye, 0.005)
            limb(hair, (s * (apart - 0.016), 0.094, crown - 0.088 - slant), (s * (apart + 0.018), 0.086, crown - 0.086 + slant), brow)
        ball(shadow, (0, 0.1, crown - 0.132), 0.013 * nose, 0.022, 0.014 * nose)
        if mouth == "open":  # singing along
            ball("#3a1418", (0, 0.089, crown - 0.172), 0.02, 0.014, 0.008)
        elif mouth == "smile":
            limb(lips, (-0.024, 0.085, crown - 0.162), (0, 0.093, crown - 0.172), 0.005)
            limb(lips, (0.024, 0.085, crown - 0.162), (0, 0.093, crown - 0.172), 0.005)
        else:
            ball(lips, (0, 0.089, crown - 0.168), deal.uniform(0.018, 0.03), 0.006, 0.008)
        extra = deal.random()
        if extra < 0.16:  # glasses: two rims and a bridge
            for s in (-1, 1):
                ball("#15151a", (s * apart, 0.083, crown - 0.108), 0.023, 0.018, 0.006)
                ball("#cfe0ea", (s * apart, 0.087, crown - 0.108), 0.018, 0.013, 0.005)
                ball(iris, (s * apart, 0.092, crown - 0.108), 0.007, 0.007, 0.003)
                limb("#15151a", (s * (apart + 0.02), 0.08, crown - 0.106), (s * broad, 0.0, crown - 0.11), 0.004)
            limb("#15151a", (-0.012, 0.094, crown - 0.106), (0.012, 0.094, crown - 0.106), 0.004)
        elif extra < 0.32 and who["style"] != "long":  # a beard, or only a moustache
            if deal.random() < 0.7:
                ball(hair, (0, 0.03, crown - 0.195), broad * 0.74 + jaw, 0.045, 0.07)
            limb(hair, (-0.02, 0.092, crown - 0.155), (0.02, 0.092, crown - 0.155), 0.006)
        hat, style = who["hat"], who["style"]
        cover = paint(who["hat_color"]) if hat != "none" else None if style == "bald" else hair
        if cover:  # hair or a hat over the top and back of the head; the face is left clear
            ball(cover, (0, -0.022, crown - 0.068), 0.095, 0.095, 0.098)
        if hat == "beanie":  # a turned-up brim
            limb(paint(hall.shade(who["hat_color"], 0.8)), (-0.06, -0.02, crown - 0.07), (0.06, -0.02, crown - 0.07), 0.052)
        if hat == "cap":
            ball(cover, (0, 0.1, crown - 0.068), 0.07, 0.01, 0.075)
        if hat == "none" and style in ("long", "tail"):
            limb(hair, (0, -0.09, 0.76 * tall), (0, -0.09, crown - 0.12), 0.09 if style == "long" else 0.03)
        if hat == "none" and style == "bun":
            ball(hair, (0, -0.02, crown + 0.02), 0.045, 0.045, 0.045)

    # where the environment's picture has dark above the horizon and floor below it
    block(0, wide, 0, deep, -0.2, 0, "#3a3340")
    block(0, wide, 0, deep, hall.TOP, hall.TOP + 0.2, "#0b0912")
    hall.hall(Blank(), Record(), (wide, deep), 0.0)
    painted = hall.person
    hall.person = figure
    try:
        hall.band(Blank(), Record(), (wide, deep), 0.0)
        # from outside the back wall everyone is ahead, so the environment paints every person once
        hall.draw(state | {"spot": np.array([wide / 2, -100.0]), "heading": 0.0})
    finally:
        hall.person = painted
    lamps = [[world(*lamp), world(*fall, 0), paint(color)] for lamp, fall, color in hall.lamps(0.0, (wide, deep))]
    told = {
        "floor": round(hall.EYE * unit, 1),
        "wall": round(deep / 2 * unit, 1),
        "half": round(deep / 2 * unit, 1),
        "across": round(wide / 2 * unit, 1),
        "pace": round((deep / 2 - hall.STAGE - 0.6) / 1.1 * unit, 1),
        "ceiling": round((hall.EYE - hall.TOP - 0.2) * unit, 1),
        "start": [0.0, round((deep / 2 - 2.5) * unit, 1)],
        "night": {"lamps": lamps, "stage": world(wide / 2, deep - hall.STAGE, 6.3)},
        "solids": found,
    }
    write("concert3d", told)


def write(name, told):
    out = OUT / f"{name}.json"
    out.write_text(json.dumps(told, separators=(",", ":")) + "\n")
    print(name, len(told["solids"]), "solids,", out.stat().st_size, "bytes")


def main():
    kitchen()
    hotel()
    office()
    cube()
    station()
    labyrinth()
    dockyard()
    concert()


if __name__ == "__main__":
    main()
