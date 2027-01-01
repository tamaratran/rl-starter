"""Shared spacewalk3d geometry for the site and the VM camera."""

from itertools import pairwise

import numpy as np

from worlds.walkthrough import render

from . import scene as space


def geometry(state, trail=None):
    """The station as the helmet sees it. With a trail, add the route flown and a marker for the page's outside view."""
    unit = 20.0

    def world(p):
        """The station has z up and y ahead; here y is down and z ahead, the same handedness."""
        x, y, z = (float(v) * unit for v in p)
        return [round(x, 1), round(-z, 1), round(y, 1)]

    def block(low, high, color, skin="paint", **more):
        a, b = np.array(world(low)), np.array(world(high))
        return {
            "kind": "box",
            "low": np.minimum(a, b).tolist(),
            "high": np.maximum(a, b).tolist(),
            "color": color,
            "skin": skin,
        } | more

    boxes, sites = space.STATIONS[state.get("station", "small")]
    found = [block(low, high, color) for low, high, color in boxes]
    broken = state.get("faults", () if state["repaired"] else (state["site"],))
    marks = [(space.AIRLOCK, 0.9, "#282e34", "#46e678")]
    marks += [
        (
            site,
            0.55,
            *(("#ffb000", "#1e1808") if k in broken else ("#768496", "#465060")),
        )
        for k, site in enumerate(sites)
    ]
    for (point, out), size, fill, edge in marks:
        point, out = np.array(point, float), np.array(out, float)
        across = (1 - np.abs(out)) * size
        found.append(block(point - across, point + across + 0.04 * out, edge))
        found.append(
            block(point - across * 0.82, point + across * 0.82 + 0.07 * out, fill)
        )
        if fill == "#ffb000":
            for end in (
                across,
                across * (-1, 1, -1) if out[2] else across * (-1, 1, 1),
            ):
                center = point + 0.09 * out
                found.append(
                    {
                        "kind": "rod",
                        "a": world(center - end * 0.78),
                        "b": world(center + end * 0.78),
                        "radius": 0.65,
                        "color": "#1e1808",
                        "skin": "paint",
                    }
                )
            found[-3]["skin"] = "pane"
        elif edge == "#46e678":
            found[-2]["skin"] = "glow"
            angles = np.linspace(0, 2 * np.pi, 33)
            ring = [
                world(point + 0.1 * out + (0.55 * np.cos(a), 0, 0.55 * np.sin(a)))
                for a in angles
            ]
            for a, b in pairwise(ring):
                found.append(
                    {
                        "kind": "rod",
                        "a": a,
                        "b": b,
                        "radius": 0.55,
                        "color": edge,
                        "skin": "glow",
                    }
                )
    at = np.asarray(state["at"], float)
    ahead, right, up = space.axes(state["yaw"], state["pitch"])
    hip = at - 0.45 * up + 0.25 * ahead + 0.2 * right
    found.append(
        {
            "kind": "rod",
            "motion": "tether",
            "a": world(hip),
            "b": world(space.AIRLOCK[0]),
            "radius": 0.8,
            "color": "#ece2be",
            "skin": "paint",
        }
    )
    # the environment draws from inside the helmet and has no astronaut to show; the page adds one
    found.append(
        {
            "kind": "egg",
            "motion": "astronaut",
            "middle": world(at - 0.35 * up),
            "radii": [7.0, 7.0, 11.0],
            "color": "#f1f0ec",
            "skin": "paint",
            "added": True,
        }
    )
    found.append(
        {
            "kind": "egg",
            "motion": "astronaut",
            "middle": world(at + 0.2 * up),
            "radii": [5.0, 5.0, 5.0],
            "color": "#c9a24a",
            "skin": "steel",
            "added": True,
        }
    )
    if trail is not None:
        # Viewer-only: the astronaut is half a metre across beside a 64 m station.
        for a, b in pairwise(trail):
            found.append(
                {
                    "kind": "rod",
                    "a": world(a),
                    "b": world(b),
                    "radius": 3.4,
                    "color": "#ff2bd6",
                    "skin": "paint",
                    "added": True,
                }
            )
        found.append(
            {
                "kind": "rod",
                "a": world(at),
                "b": world(at + 2.4 * ahead),
                "radius": 5.0,
                "color": "#ff7a3d",
                "skin": "glow",
                "added": True,
            }
        )
        found.append(
            {
                "kind": "egg",
                "middle": world(at),
                "radii": [14.0, 14.0, 14.0],
                "color": "#ff7a3d",
                "skin": "glow",
                "added": True,
            }
        )
    spots, _ = space.stars()
    stars = [
        round(float(v), 3)
        for spot in spots
        if -spot[2] < space.EARTH
        for v in (spot[0], spot[2], -spot[1])
    ]
    # The static Blue Marble texture fits the 66 degree horizon used for the stars.
    sun = space.LIGHT / np.linalg.norm(space.LIGHT)
    told = {
        "floor": 0.0,
        "wall": 0.0,
        "half": 0.0,
        "pace": 0.0,
        "turn": {
            "about": [0.0, 0.0, 0.0],
            "far": 900.0,
            "look": [2.5, -0.55],
            "sky": {
                "earth": "/rl/scenes/spacewalk3d-earth.jpg",
                "stars": stars,
                "sun": [
                    round(float(sun[0]), 3),
                    round(float(sun[2]), 3),
                    round(float(-sun[1]), 3),
                ],
            },
        },
        "solids": found,
    }
    return told


def draw(state):
    def xyz(v):
        return [float(v[0]), float(v[2]), -float(v[1])]

    at = np.asarray(state["at"])
    ahead, _, up = space.axes(state["yaw"], state["pitch"])
    image = render(
        "spacewalk3d",
        room=geometry(state),
        width=space.WIDTH,
        height=space.HEIGHT,
        position=xyz(at * 20),
        target=xyz((at + ahead) * 20),
        up=xyz(up),
        focal=space.FOCAL,
        near=space.CLOSE * 20,
    )
    return space.display(image, state)


TOWARD = np.array((0.0, 0.42, 0.91)) / np.linalg.norm((0.0, 0.42, 0.91))
SPREAD = 0.34  # tan of half the outside camera's vertical field of view


def distance(points, shape, route=(), covered=()):
    """How far back the outside camera sits to keep these points in the picture, and the route
    out from under the top corners the film covers: (side, across, down) with side -1 for left
    and 1 for right, and the free share of the half width and half height."""
    aspect = shape[0] / shape[1]

    def flat(found):
        found = np.asarray(found, float).reshape(-1, 3)
        return (
            -found[:, 0],
            found @ np.cross(np.array((1.0, 0.0, 0.0)), TOWARD),
            found @ TOWARD,
        )

    x, y, depth = flat(points)
    need = np.maximum(np.abs(x) / (SPREAD * aspect), np.abs(y) / SPREAD) * 1.12 + depth
    best = float(np.max(need, initial=0.0))
    x, y, depth = flat(route)
    for side, across, down in covered:
        clear = np.minimum(side * x / (SPREAD * aspect * across), y / (SPREAD * down))
        best = max(best, float(np.max(clear + depth, initial=0.0)))
    return best


def outside(state, trail, back, shape):
    """The page's view from outside: the whole station, the route so far and where the astronaut is."""

    def xyz(v):
        return [float(v[0]), float(v[2]), -float(v[1])]

    return render(
        "spacewalk3d",
        room=geometry(state, trail),
        width=shape[0],
        height=shape[1],
        position=xyz(TOWARD * back * 20),
        target=[0.0, 0.0, 0.0],
        up=xyz((0.0, 0.0, 1.0)),
        fov=float(np.degrees(2 * np.arctan(SPREAD))),
        near=20.0,
        state={"outside": True},
    )
