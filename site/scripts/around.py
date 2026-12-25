"""Render a world from many eye positions so the site can let a visitor drag the view.

    python site/scripts/around.py hotelquake

Hotel Room: each of the four walls is traced by the environment's own ray tracer with the
eye moved sideways and up and down. The wall stays put in the frame and nearer things
slide across it. One picture grid per wall goes to `site/public/rl/around/hotelquake/`.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "site/public/rl/around"
DATA = ROOT / "site/src/data/envAround.json"


def hotelquake():
    from worlds.hotelroom import scene, solid
    from worlds.hotelroom.quake import HotelRoomQuake

    across, down = np.linspace(-300, 300, 15), (-110, -20, 70)  # the eye, from where the guest stands
    size = (640, 360)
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

    for name, moved in {"box": box, "rod": rod, "egg": egg, "can": can, "shadow": shadow}.items():
        setattr(scene, name, moved)
    env = HotelRoomQuake(quake=True)
    env.reset(seed=0)
    state = env.state()
    folder = OUT / "hotelquake"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for wall in scene.VIEWS:
            sheet = Image.new("RGB", (size[0] * len(across), size[1] * len(down)))
            for row, y in enumerate(down):
                for column, x in enumerate(across):
                    eye[:] = x, y, 0
                    # the lens shifts with the eye, so the far wall does not move in the frame
                    solid.MIDDLE = (middle[0] + x * solid.FOCAL / scene.WALL, middle[1] + y * solid.FOCAL / scene.WALL)
                    solid.WAY = solid.rays()
                    scene.EMPTY.clear()
                    image = scene.draw(state | {"view": wall}).crop((0, 0, scene.WIDTH, scene.ROOM))
                    sheet.paste(image.resize(size, Image.Resampling.LANCZOS), (column * size[0], row * size[1]))
                print(wall, row, flush=True)
            sheet.save(folder / f"{wall}.webp", quality=72, method=6)
    finally:
        solid.MIDDLE, solid.WAY = middle, way
    return {
        "note": "Seed 0, before the shaking. Traced by the environment's own renderer from 45 eye positions per wall.",
        "views": [{"name": wall, "image": f"/rl/around/hotelquake/{wall}.webp"} for wall in scene.VIEWS],
        "columns": len(across),
        "rows": len(down),
        "width": size[0],
        "height": size[1],
    }


WORLDS = (hotelquake,)


def main():
    saved = json.loads(DATA.read_text()) if DATA.exists() else {}
    for world in WORLDS:
        if sys.argv[1:] and world.__name__ not in sys.argv[1:]:
            continue
        saved[world.__name__] = world()
    DATA.write_text(json.dumps(saved, indent=2) + "\n")


if __name__ == "__main__":
    main()
