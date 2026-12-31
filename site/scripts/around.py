"""Render a world from many eye positions so the site can let a visitor drag the view.

    python site/scripts/around.py hotelroom

Hotel Room: each of the four walls is traced by the environment's own ray tracer with the
eye moved sideways and up and down. The wall stays put in the frame and nearer things
slide across it. One picture grid per wall goes to `site/public/rl/around/hotelroom/`.
"""

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "site/public/rl/around"
DATA = ROOT / "site/src/data/envAround.json"


def sheet(world, name, frame, columns, rows, size):
    """Draw every cell of the grid and save each as its own picture, numbered row by row."""
    folder = OUT / world / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for k in range(columns * rows):
        image = frame(k % columns, k // columns).convert("RGB")
        image.resize(size, Image.Resampling.LANCZOS).save(folder / f"{k}.webp", quality=80, method=6)
    print(world, name, columns * rows, flush=True)
    return {"name": name, "folder": f"/rl/around/{world}/{name}"}


def told(title, hint, note, views, columns, rows, size, wrap=False):
    return {
        "title": title,
        "hint": hint,
        "note": note,
        "views": views,
        "columns": columns,
        "rows": rows,
        "width": size[0],
        "height": size[1],
        "wrap": wrap,
    }


def hotelroom(name="hotelroom"):
    from worlds.earthquake import Earthquake
    from worlds.hotelroom import HotelRoom, scene, solid

    across, down = np.linspace(-300, 300, 15), (-110, -20, 70)  # the eye, from where the guest stands
    size = (960, 540)
    traced = {name: getattr(solid, name) for name in ("box", "rod", "egg", "can", "shadow")}
    middle, way = solid.MIDDLE, solid.WAY
    eye = np.zeros(3)

    def there(color):
        return (lambda spot: color(spot + eye)) if callable(color) else color

    def box(canvas, depth, low, high, color):
        traced["box"](canvas, depth, np.asarray(low) - eye, np.asarray(high) - eye, there(color))

    def rod(canvas, depth, a, b, radius, color):
        traced["rod"](canvas, depth, np.asarray(a) - eye, np.asarray(b) - eye, radius, there(color))

    def egg(canvas, depth, middle, radii, color):
        traced["egg"](canvas, depth, np.asarray(middle) - eye, radii, there(color))

    def can(canvas, depth, x, z, foot, top, wide, narrow, color):
        traced["can"](
            canvas, depth, x - eye[0], z - eye[2], foot - eye[1], top - eye[1], wide, narrow, there(color)
        )

    def shadow(canvas, depth, axis, level, middle, reach, strength=0.38):
        other = [k for k in range(3) if k != axis]
        traced["shadow"](canvas, depth, axis, level - eye[axis], np.asarray(middle) - eye[other], reach, strength)

    for tool, moved in {"box": box, "rod": rod, "egg": egg, "can": can, "shadow": shadow}.items():
        setattr(scene, tool, moved)
    env = HotelRoom() if name == "hotelroom" else Earthquake(quake=True)
    env.reset(seed=0)
    state = env.state()
    def frame(wall):
        def at(column, row):
            x, y = across[column], down[row]
            eye[:] = x, y, 0
            # the lens shifts with the eye, so the far wall does not move in the frame
            solid.MIDDLE = (middle[0] + x * solid.FOCAL / scene.WALL, middle[1] + y * solid.FOCAL / scene.WALL)
            solid.WAY = solid.rays()
            scene.EMPTY.clear()
            return scene.draw(state | {"view": wall}).crop((0, 0, scene.WIDTH, scene.ROOM))

        return at

    try:
        views = [sheet(name, wall, frame(wall), len(across), len(down), size) for wall in env.views]
    finally:
        solid.MIDDLE, solid.WAY = middle, way
    return told(
        "Look around the room" if name == "hotelroom" else "Look around the office",
        "Drag to move your eye",
        ("Seed 0. Traced" if name == "hotelroom" else "Seed 0, before the shaking. Traced")
        + " by the environment's own renderer from 45 eye positions per wall.",
        views, len(across), len(down), size,
    )


def concert3d():
    from worlds.concert3d import HALL, Concert3D
    from worlds.concert3d import scene

    env = Concert3D()
    env.reset(seed=0)
    state = env.state() | {"spot": np.array([HALL[0] / 2, 7.0])}
    turns = np.linspace(-math.pi, math.pi, 48, endpoint=False)
    size = (960, 540)
    # drawn at twice the environment's size, with the lens scaled to match
    scene.WIDTH, scene.HEIGHT = 1280, 720
    scene.FOCAL = scene.WIDTH * scene.SS / 2 / math.tan(math.radians(scene.FOV / 2))
    draw = scene.draw
    view = sheet("concert3d", "hall", lambda c, r: draw(state | {"heading": float(turns[c])}), len(turns), 1, size)
    return told(
        "Look around the hall",
        "Drag to turn around",
        "Seed 0, standing in the middle of the crowd. Drawn by the environment's own renderer every 7.5 degrees of a full turn.",
        [view], len(turns), 1, size, wrap=True,
    )


def grocery3d():
    from worlds.grocery3d import RUSH, Grocery3D
    from worlds.grocery3d.scene import draw

    env = Grocery3D(**RUSH)
    env.reset(seed=0)
    state = env.state()
    spots = range(len(state["lanes"]))
    size = (960, 540)
    view = sheet("grocery3d", "shop", lambda c, r: draw(state | {"x": float(spots[c])}), len(spots), 1, size)
    return told(
        "Walk along the checkouts",
        "Drag to walk sideways",
        "Seed 0 before anyone new arrives. Slide between the eight checkout views from the simulator.",
        [view], len(spots), 1, size,
    )


def spacewalk3d():
    from worlds.spacewalk3d import Spacewalk3D
    from worlds.spacewalk3d.scene import draw

    env = Spacewalk3D()
    env.reset(seed=0)
    state = env.state()
    yaws = state["yaw"] - np.linspace(-math.pi, math.pi, 36, endpoint=False)
    pitches = state["pitch"] + np.radians((30, 0, -30))
    size = (960, 640)
    view = sheet(
        "spacewalk3d", "helmet",
        lambda c, r: draw(state | {"yaw": float(yaws[c]), "pitch": float(pitches[r])}),
        len(yaws), len(pitches), size,
    )
    return told(
        "Look around from the airlock",
        "Drag to turn your helmet",
        "Seed 0, at the start of the walk. Drawn by the environment's own renderer every 10 degrees of a full turn, at three heights.",
        [view], len(yaws), len(pitches), size, wrap=True,
    )


def labyrinth():
    from worlds.labyrinth.line import LabyrinthLine
    from worlds.labyrinth.look import draw

    env = LabyrinthLine()
    env.reset(seed=0)
    state = env.state()
    across, toward = np.linspace(1, -1, 9), np.linspace(1, -1, 5)
    size = (960, 640)
    view = sheet(
        "labyrinth", "board",
        lambda c, r: draw(state | {"tilt": np.array([across[c], toward[r]])}),
        len(across), len(toward), size,
    )
    return told(
        "Tilt the board",
        "Drag to tilt the board",
        "Seed 0, marble at the start. Drawn by the environment's own renderer at 45 tilts; the marble does not roll here.",
        [view], len(across), len(toward), size,
    )


def cottagebowl3d():
    from worlds.cottagebowl3d import CottageBowl3D
    from worlds.cottagebowl3d import scene, walk

    env = CottageBowl3D()
    env.reset(seed=5)
    state = env.state()
    right = np.arange(-1, 2) * scene.PACE
    back = np.arange(3) * scene.PACE
    size = (scene.WIDTH, scene.HEIGHT)

    def frame(wall):
        def at(column, row):
            eye = (float(right[column]), float(back[row]))
            return walk.draw(state | {"view": wall, "eye": eye})

        return at

    views = [sheet("cottagebowl3d", wall, frame(wall), len(right), len(back), size) for wall in scene.VIEWS]
    return told(
        "Walk around the kitchen",
        "Drag to step sideways, or up and down to step closer",
        "Seed 5, at the start of the shift. The nine positions the model can stand in, facing each of the four walls.",
        views, len(right), len(back), size,
    )


def mirror():
    from worlds.mirror import Mirror
    from worlds.mirror import scene

    env = Mirror()
    env.reset(seed=0, options={"depth": 6})
    boxes = env.boxes()
    turns = np.linspace(0, 2 * math.pi, 36, endpoint=False)
    size = (640, 640)
    scene.ACROSS = size[0]  # photographed at the size shown

    camera = np.array(scene.CAMERA)

    def frame(column, row):
        # the camera walks round the cube; turning the cube itself would misshape its pieces
        c, s = math.cos(turns[column]), math.sin(turns[column])
        scene.CAMERA = tuple(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ camera)
        try:
            return scene.shot(boxes, np.eye(3))
        finally:
            scene.CAMERA = tuple(camera)

    view = sheet("mirror", "cube", frame, len(turns), 1, size)
    return told(
        "Walk round the cube",
        "Drag to walk round the cube",
        "Seed 0, scrambled by 6 turns. Photographed by the environment's own ray tracer every 10 degrees of a full circle.",
        [view], len(turns), 1, size, wrap=True,
    )


def dockyard3d():
    from dataclasses import replace

    from worlds.dockyard3d import Dockyard3DEnv
    from worlds.dockyard3d import render

    env = Dockyard3DEnv()
    env.reset(seed=0)
    pose = env.pose
    swing = np.radians(np.linspace(-60, 60, 31))
    size = (960, 540)
    # drawn at twice the environment's size
    render.WIDTH, render.HEIGHT = 1280, 720
    render.SCALE = render.WIDTH / render.DESIGN_WIDTH

    def frame(column, row):
        there = replace(pose, cab=pose.cab + swing[column])
        return render.draw_cab_frame(there, 0.0, 0.0, 0.0, gear="R", gas=0.0, brake=0.0, cmd_steer=0.0)

    view = sheet("dockyard3d", "cab", frame, len(swing), 1, size)
    return told(
        "Swing the cab",
        "Drag to swing the cab",
        "Seed 0, before the first move, with the trailer left where it is. Drawn by the environment's own renderer every 4 degrees.",
        [view], len(swing), 1, size,
    )


def cameraman():
    from worlds.cameraman.moving import HIGH, LOW
    from worlds.cameraman import tracked

    pans, tilts = np.linspace(LOW[0], HIGH[0], 27), np.linspace(-0.2, 0.2, 5)
    size = (384, 656)
    tracked.WIDTH, tracked.HEIGHT = size  # keep more of the larger picture the renderer draws
    made = sheet(
        "cameraman", "office",
        lambda c, r: tracked.view(40, [pans[c], tilts[r], 1.0]),
        len(pans), len(tilts), size,
    )
    return told(
        "Work the camera",
        "Drag to pan and tilt the camera",
        "Five seconds into the dance, zoom 1. Drawn by the environment's own renderer at 135 camera settings.",
        [made], len(pans), len(tilts), size,
    )


def earthquake():
    return hotelroom("earthquake")


WORLDS = (hotelroom, earthquake, concert3d, grocery3d, spacewalk3d, labyrinth, cottagebowl3d, mirror, dockyard3d, cameraman)


def main():
    saved = json.loads(DATA.read_text()) if DATA.exists() else {}
    for world in WORLDS:
        if sys.argv[1:] and world.__name__ not in sys.argv[1:]:
            continue
        saved[world.__name__] = world()
    DATA.write_text(json.dumps(saved, indent=2) + "\n")


if __name__ == "__main__":
    main()
