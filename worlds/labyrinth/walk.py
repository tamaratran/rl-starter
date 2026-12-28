"""The live wooden maze, shared by the agent camera and the interactive preview."""

import base64
import math
from functools import lru_cache
from io import BytesIO

from worlds.walkthrough import render

from . import look, scene

UNIT = 60.0
DISTANCE = scene.AWAY * UNIT
TABLE = 108.0  # Clearance under the frame at maximum diagonal tilt.


def point(x, y, height=0):
    """Scene units, with z away from the player and y down."""
    return [
        round((x - scene.COLS / 2) * UNIT, 2),
        -height,
        round((scene.ROWS / 2 - y) * UNIT, 2),
    ]


def marble(state):
    # The GLB's black catch tray is 26 units below the play surface.
    radius = scene.BALL * UNIT
    return point(*state["ball"], radius - 26 if state["sunk"] else radius)


def slopes(tilt):
    return [round(scene.LEAN * float(v), 6) for v in tilt]


def center(cell):
    return tuple(v + 0.5 for v in cell)


def geometry(state, texture):
    cols, rows = scene.COLS, scene.ROWS
    holes = []
    for cell in (*state["holes"], state["goal"]):
        x, _, z = point(*center(cell))
        holes.append([x, z])
    solids = [
        {
            "kind": "box",
            "low": point(-15, rows + 15, -TABLE),
            "high": point(cols + 15, -15, -TABLE - 6),
            "color": "#6b4a2e",
            "skin": "wood",
        },
        {
            "kind": "can",
            "x": 0,
            "z": 0,
            "foot": TABLE,
            "top": 29,
            "wide": 92,
            "narrow": 24,
            "color": "#59341f",
        },
    ]
    for left, top, right, base in state["bars"]:
        solids.append(
            {
                "kind": "box",
                "low": point(left, base, scene.TALL * UNIT),
                "high": point(right, top),
                "color": "#a8743f",
                "skin": "wood",
                "motion": "board",
            }
        )
    solids.append(
        {
            "kind": "egg",
            "motion": "marble",
            "middle": marble(state),
            "radii": [scene.BALL * UNIT] * 3,
            "color": "#dfe4ea",
            "skin": "steel",
        }
    )
    return {
        "floor": TABLE,
        "wall": 900.0,
        "half": 900.0,
        "pace": 0.0,
        "turn": {"about": [0, 0, 0], "far": DISTANCE, "look": [0, -scene.RISE]},
        "board": {
            "picture": texture,
            "width": (cols + 2 * look.EDGE) * UNIT,
            "depth": (rows + 2 * look.EDGE) * UNIT,
            "holes": holes,
            "radius": scene.HOLE * UNIT,
        },
        "solids": solids,
    }


@lru_cache(maxsize=6)
def surface(start, goal, bars):
    image = look.board({"bars": bars, "goal": center(goal), "start": center(start)})
    data = BytesIO()
    image.save(data, "JPEG", quality=94)
    return data.getvalue()


def board_texture(state):
    return surface(
        tuple(state["start"]), tuple(state["goal"]), tuple(map(tuple, state["bars"]))
    )


def draw(state):
    texture = (
        "data:image/jpeg;base64," + base64.b64encode(board_texture(state)).decode()
    )
    eye = [0, DISTANCE * math.sin(scene.RISE), DISTANCE * math.cos(scene.RISE)]
    return render(
        "labyrinth",
        room=geometry(state, texture),
        position=eye,
        target=[0, 0, 0],
        width=scene.WIDTH,
        height=scene.HEIGHT,
        middle=[scene.WIDTH / 2, 318],
        focal=scene.ZOOM,
        state=slopes(state["tilt"]),
    )
