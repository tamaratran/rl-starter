"""The live wooden maze. Use the played board's own holes and walls."""

import base64
import math
from functools import lru_cache
from io import BytesIO

import numpy as np

from worlds.walkthrough import render
from . import look, scene


def geometry(state, texture):
    unit, cols, rows, edge = 60.0, look.COLS, look.ROWS, look.EDGE
    def block(left, up, right, base, low, high, color, skin, **more):
        """A box over part of the board, between two heights above it. x is to the right and z away from the player."""
        a = ((left - cols / 2) * unit, -high * unit, (rows / 2 - base) * unit)
        b = ((right - cols / 2) * unit, -low * unit, (rows / 2 - up) * unit)
        return {"kind": "box", "low": [round(v, 1) for v in a], "high": [round(v, 1) for v in b], "color": color, "skin": skin} | more

    found = [
        block(-15, -15, cols + 15, rows + 15, -0.6, -0.5, "#6b4a2e", "wood", added=True),  # a table to stand on
        block(-edge, -edge, cols + edge, rows + edge, -0.5, 0, "#5a3a22", "paint", picture=texture),
    ]
    found += [block(*bar, 0, scene.TALL, "#a8743f", "wood") for bar in state["bars"]]
    x, y = state["ball"]
    found.append({"kind": "egg", "motion": "marble", "middle": [round((x - cols / 2) * unit, 1), (0 if state["sunk"] else -scene.BALL * unit), round((rows / 2 - y) * unit, 1)], "radii": [scene.BALL * unit] * 3, "color": "#dfe4ea", "skin": "steel"})
    told = {"details": False, "floor": 0.5 * unit, "wall": 900.0, "half": 900.0, "pace": 0.0, "turn": {"about": [0.0, 0.0, 0.0], "far": 900.0, "look": [0.0, -0.95]}, "solids": found}
    return told


@lru_cache(maxsize=6)
def surface(start, goal, holes, bars):
    def center(cell):
        return tuple(v + 0.5 for v in cell)

    image = look.board(dict(bars=bars, holes=list(map(center, holes)), goal=center(goal),
                             line=np.array([center(start)]), start=center(start)))
    data = BytesIO()
    image.save(data, "JPEG", quality=94)
    return data.getvalue()


def board_texture(state):
    return surface(tuple(state["start"]), tuple(state["goal"]), tuple(map(tuple, state["holes"])),
                   tuple(map(tuple, state["bars"])))


def draw(state):
    texture = "data:image/jpeg;base64," + base64.b64encode(board_texture(state)).decode()
    distance = scene.AWAY * 60
    eye = [0, distance * math.sin(scene.RISE), distance * math.cos(scene.RISE)]
    return render("labyrinth", room=geometry(state, texture), position=eye, target=[0, 0, 0],
                  width=scene.WIDTH, height=scene.HEIGHT, middle=[scene.WIDTH / 2, 318],
                  focal=scene.ZOOM, state=list(scene.LEAN * np.asarray(state["tilt"])))
