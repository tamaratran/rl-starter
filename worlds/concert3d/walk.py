"""Dress the walkthrough crowd for the live hall and use the visitor's lens."""

from functools import lru_cache

from worlds import walkthrough
from . import COLORS, HAIR, HATS, Concert3D
from .scene import FOCAL, HEIGHT, NEAR, SS, WIDTH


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
        yield {
            "origin": source["spot"][actor].tolist(),
            "scale": people["height"][i] / source["height"][actor],
            "hair": HAIR[people["hair"][i]],
            "top": colors[people["top"][i]],
            "hat": colors[people["hat_color"][i]],
        }


def draw(state):
    unit = 119
    x, y = state["spot"]
    width, depth = state["hall"]
    people = state["people"]
    return walkthrough.render(
        "concert3d", width=WIDTH, height=HEIGHT, focal=FOCAL / SS, near=NEAR * unit,
        position=[(x - width / 2) * unit, 0, (depth / 2 - y) * unit],
        rotation=[0, -state["heading"], 0], time=state["clock"],
        state={"outfits": list(outfits(people)), "spots": people["spot"].tolist()},
    )
