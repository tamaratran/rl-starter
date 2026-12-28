"""Dress the walkthrough crowd for the live hall and use the visitor's lens."""

from functools import lru_cache
from math import atan2

from worlds import walkthrough

from . import COLORS, HAIR, HALL, HATS, PARDON, Concert3D
from .scene import FOCAL, HEIGHT, NEAR, SS, WIDTH

UNIT = 119.0


def facing(spot):
    # Match render_concert.people, preserving each exported actor's random offset.
    x, y = spot
    return 0.52 * atan2(x - HALL[0] / 2, HALL[1] - y)


@lru_cache(maxsize=1)
def cast():
    """Index the actors exported by render_concert.py by their original positions."""
    env = Concert3D()
    env.render = lambda: None
    env.reset(seed=0)
    return env.people


def outfits(people):
    source = cast()
    colors = list(COLORS.values())
    choices = {}
    for i, hat in enumerate(source["hat"]):
        choices.setdefault((HATS[hat], source["phone"][i]), []).append(i)
    for i, hat in enumerate(people["hat"]):
        pool = choices[HATS[hat], people["phone"][i]]
        actor = i if i in pool else pool[i % len(pool)]
        origin = source["spot"][actor]
        yield {
            "origin": origin.tolist(),
            "turn": facing(people["origin"][i]) - facing(origin),
            "scale": people["height"][i] / source["height"][actor],
            "hair": HAIR[people["hair"][i]],
            "top": colors[people["top"][i]],
            "hat": colors[people["hat_color"][i]],
        }


def draw(state):
    x, y = state["spot"]
    width, depth = state["hall"]
    people = state["people"]
    crowd = {"outfits": list(outfits(people)), "spots": people["spot"].tolist()}
    contact = state.get("contact")
    if contact and 0 <= state["clock"] - contact["start"] < PARDON:
        crowd["contact"] = contact | {"visitor": [x, y]}
    return walkthrough.render(
        "concert3d",
        width=WIDTH,
        height=HEIGHT,
        focal=FOCAL / SS,
        near=NEAR * UNIT,
        position=[(x - width / 2) * UNIT, 0, (depth / 2 - y) * UNIT],
        rotation=[0, -state["heading"], 0],
        time=state["clock"],
        state=crowd,
    )
