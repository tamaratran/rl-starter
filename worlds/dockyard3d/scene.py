"""Shared camera calibration and textured surfaces, in Dockyard metres."""

from dataclasses import dataclass
from math import pi, radians

from truckpark.physics import BUSY_WALLS, BUSY_YARD, CENTER, ENTRANCE, REAR, WALLS, YARD

WIDTH, HEIGHT = 640, 360
DESIGN_WIDTH, DESIGN_HEIGHT = 1536, 864
NEAR = 0.05


@dataclass(frozen=True)
class Camera:
    # Viewport, focal length and horizon in cab artwork pixels.
    rect: tuple
    eye: tuple
    yaw: float
    focal: int
    horizon: int
    mirror: bool = False


CAMERAS = (
    Camera((208, 26, 1122, 599), (2.35, 0.52, 2.58), 0, 690, 270),
    Camera((41, 60, 330, 418), (2.85, 1.77, 2.52), pi - radians(1), 518, 153, True),
    Camera((1166, 60, 330, 418), (2.85, -1.77, 2.52), pi + radians(1), 518, 153, True),
    Camera((42, 487, 326, 180), (2.85, 1.77, 2.15), pi - radians(17), 202, 43, True),
    Camera((1170, 487, 326, 160), (2.85, -1.77, 2.15), pi + radians(17), 202, 43, True),
)


@dataclass(frozen=True)
class Surface:
    texture: str
    origin: tuple
    across: tuple
    down: tuple
    frame: str = "yard"
    flip: bool = False


def wall(texture, a, b, top, bottom=0, *, frame="yard", flip=False):
    """A vertical quad facing left of the directed ground edge a -> b."""
    return Surface(
        texture,
        (*a, top),
        (b[0] - a[0], b[1] - a[1], 0),
        (0, 0, bottom - top),
        frame,
        flip,
    )


def scene(walls=WALLS, yard=YARD):
    # Draw in layers from the horizon inwards for the CPU projection.
    for a, b in [
        ((-150, 150), (-150, -150)),
        ((-150, -150), (150, -150)),
        ((150, -150), (150, 150)),
        ((150, 150), (-150, 150)),
    ]:
        yield wall("sky", a, b, 84, -24, frame="sky", flip=a[0] == b[0])
    west, _, _, _ = yard.bounds
    _, _, length, width = YARD.bounds
    for x in range(int(west), 0, 10):  # bare paving west of the painted yard
        yield Surface("paving", (x, 0, 0), (10, 0, 0), (0, width, 0))
    yield Surface("ground", (0, 0, 0), (length, 0, 0), (0, width, 0))
    yield wall("warehouse", (west - 10, 21), (west - 10, -4), 7.3)
    yield wall("warehouse", (22, 43), (-4, 43), 7)
    yield wall("warehouse", (7, -9), (36, -9), 7)
    for y in (2, 22, 31):
        yield wall("lamp", (west - 1, y + 1.6), (west - 1, y - 1.6), 8)
    for y in range(0, 32, 8):
        yield wall("fence", (west, y + 8), (west, y), 2.15)
    for x in range(int(west), ENTRANCE, 8):
        end = min(x + 8, ENTRANCE)
        yield wall("fence", (x, 0), (end, 0), 2.15)
        yield wall("fence", (end, width), (x, width), 2.15)
    for name, parked in walls.items():
        if not name.startswith("parked trailer"):
            continue
        x0, y0, x1, y1 = parked.bounds
        yield wall("side", (x1, y0), (x0, y0), 3.9)
        yield wall("side", (x0, y1), (x1, y1), 3.9, flip=True)
        yield wall("doors", (x1, y1), (x1, y0), 3.9, flip=True)
        yield wall("front", (x0, y0), (x0, y1), 3.9, 1.15)

    back, south, _, north = WALLS["back wall"].bounds
    yield Surface(
        "back", (ENTRANCE, north, 4.9), (back - ENTRANCE, 0, 0), (0, south - north, 0)
    )
    yield wall("back", (back, south), (back, north), 5)
    yield wall("bay", (ENTRANCE, south), (back, south), 4.9)
    yield wall("bay", (back, north), (ENTRANCE, north), 4.9, flip=True)
    yield wall("warehouse", (ENTRANCE, 0), (ENTRANCE, south), 7)
    yield wall("warehouse", (ENTRANCE, north), (ENTRANCE, width), 7, flip=True)
    yield wall("sign", (ENTRANCE, south), (ENTRANCE, north), 7, 4.9, flip=True)
    for y in (south, north):
        outer = y + (0.56 if y > CENTER else -0.56)
        yield wall("post", (ENTRANCE, min(y, outer)), (ENTRANCE, max(y, outer)), 4.9)
        edge = [(ENTRANCE, y), (ENTRANCE + 0.56, y)]
        yield wall("post", *(edge if y < CENTER else reversed(edge)), 4.9)

    yield Surface(
        "shadow", (REAR - 1, -2.3, 0.01), (13.5, 0, 0), (0, 4.6, 0), "trailer"
    )
    for y in (-1.25, 1.25):
        yield wall(
            "marker", (REAR, y + 0.13), (REAR, y - 0.13), 1.4, 1.01, frame="trailer"
        )
    yield wall("trailer", (REAR, 1.25), (0.85, 1.25), 3.95, frame="trailer")
    yield wall(
        "trailer", (0.85, -1.25), (REAR, -1.25), 3.95, frame="trailer", flip=True
    )
    yield wall("front", (0.85, 1.25), (0.85, -1.25), 3.95, 1.15, frame="trailer")
    yield wall("paint", (1.05, 1.16), (2.35, 1.16), 3.1, 1.05, frame="cab")
    yield wall("paint", (2.35, -1.16), (1.05, -1.16), 3.1, 1.05, frame="cab", flip=True)


SURFACES = tuple(scene())
BUSY = tuple(scene(BUSY_WALLS, BUSY_YARD))
