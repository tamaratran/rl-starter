"""Room geometry shared by the site and the VM camera, for the hotel room and the office."""

import random

import numpy as np
from PIL import Image

from worlds.cottagebowl3d import scene
from worlds.cottagebowl3d.walk import paint
from worlds.walkthrough import render

from . import scene as room


def geometry(state, *, visible_wall=None, models=False):
    """The room as solids. `models` is for the site's walkthrough only: it marks each thing
    so the page draws one model in its place. What a model is shown must keep the outlines
    a take is tested against, so observations and replays leave it off."""
    half, found = 640.0, []
    hotel = state.get("world", "hotelroom") == "hotelroom"
    walls = [view for view in state.get("views", room.VIEWS) if " " not in view]
    names = ("box", "rod", "egg", "can", "shadow")
    loose = {}  # the office's things that can be taken, and how each moves in a quake
    kept = {name: getattr(room, name) for name in names}

    def tools(facing):
        def world(point):
            x, z = scene.turned(
                float(point[0]), float(point[2]) - room.WALL + half, facing
            )
            return [round(x, 1), round(float(point[1]), 1), round(z, 1)]

        def sizes(radii):
            radii = [float(r) for r in radii]
            return radii[::-1] if facing % 2 else radii

        def box(c, z, low, high, color):
            low, high = (
                np.minimum(low, high).astype(float),
                np.maximum(low, high).astype(float),
            )
            if low[2] <= 1:
                return  # the side walls, floor and ceiling of this wall's own room
            if high[0] - low[0] >= 2 * room.SIDE:
                low[0], high[0] = (
                    -half,
                    half,
                )  # the wall and its skirting run on to the corners
            a, b = world(low), world(high)
            found.append(
                {
                    "kind": "box",
                    "low": np.minimum(a, b).tolist(),
                    "high": np.maximum(a, b).tolist(),
                    "color": paint(color),
                }
            )

        def rod(c, z, a, b, radius, color):
            found.append(
                {
                    "kind": "rod",
                    "a": world(a),
                    "b": world(b),
                    "radius": float(radius),
                    "color": paint(color),
                }
            )

        def egg(c, z, middle, radii, color):
            found.append(
                {
                    "kind": "egg",
                    "middle": world(middle),
                    "radii": sizes(radii),
                    "color": paint(color),
                }
            )

        def can(c, z, x, deep, foot, top, wide, narrow, color):
            x, _, deep = world((x, 0.0, deep))
            found.append(
                {
                    "kind": "can",
                    "x": x,
                    "z": deep,
                    "foot": float(foot),
                    "top": float(top),
                    "wide": float(wide),
                    "narrow": float(narrow),
                    "color": paint(color),
                }
            )

        def told(tool):
            def tagged(*given):
                before = len(found)
                tool(*given)
                if (
                    len(found) > before
                ):  # the material and the moving part a solid belongs to
                    found[-1].update(getattr(room, "TAG", {}))

            return tagged

        return {
            "box": told(box),
            "rod": told(rod),
            "egg": told(egg),
            "can": told(can),
            "shadow": lambda *a, **k: None,
        }, world

    try:
        for facing, view in enumerate(walls):
            handlers, world = tools(facing)
            for name, tool in handlers.items():
                setattr(room, name, tool)
            first = len(found)
            room.ROOMS[view](None, None)
            for part in found[first + 2 :]:
                part["wall"] = facing  # the furniture, apart from the wall and skirting
            if hotel and view in ("desk", "bed"):
                # Preserve the walls and skirting. The GLB replaces the furniture in front.
                for part in found[first + 2 :]:
                    part["standIn"] = True
            # A take only tests items belonging to the wall the guest is facing.
            if visible_wall is not None and view != visible_wall:
                continue
            for number, item in enumerate(state["items"]):
                if item["view"] == view and not item["packed"]:
                    at = room.stand(
                        view, item["x"], item["y"], room.KINDS[item["kind"]][2]
                    )
                    first = len(found)
                    for trace, *rest in room.parts(
                        item["kind"], room.COLORS[item["color"]], item["striped"], at
                    ):
                        trace(None, None, *rest)
                        # Rotate the fabric with the wall, keeping bands aligned
                        # across sleeves and the separate folds of a towel.
                        if hasattr(rest[-1], "stripes"):
                            axis, gap, start, pale = rest[-1].stripes
                            direction = [0, 1, 0]
                            if axis == 0:
                                dx, dz = scene.turned(1, 0, facing)
                                direction = [dx, 0, dz]
                            found[-1]["stripes"] = {
                                "direction": direction,
                                "start": float(start),
                                "gap": gap,
                                "pale": paint(pale),
                            }
                    # Keep each pickable object out of the static furniture mesh.
                    for part in found[first:]:
                        part["item"] = item["kind"]
                        part["anchor"] = world(at)
                        if models:
                            part["paint"] = room.COLORS[item["color"]]
                            part["striped"] = bool(item["striped"])
                            part["facing"] = facing
                        if not hotel:
                            part["motion"] = f"{view} item {number}"
                    if not hotel:
                        loose[f"{view} item {number}"] = lying(view, item, at)
        if not hotel:
            from worlds.earthquake import office

            handlers, world = tools(0)
            for name, tool in handlers.items():
                setattr(room, name, tool)
            office.overhead(None, None)
    finally:
        for name, tool in kept.items():
            setattr(room, name, tool)
    added = []

    def box(low, high, skin, color):
        low, high = (
            [min(a, b) for a, b in zip(low, high)],
            [max(a, b) for a, b in zip(low, high)],
        )
        added.append(
            {
                "kind": "box",
                "low": list(map(float, low)),
                "high": list(map(float, high)),
                "color": color,
                "skin": skin,
                "added": True,
            }
        )

    floor, top = room.FLOOR, room.CEILING
    found.insert(
        0,
        {
            "kind": "box",
            "low": [-half, floor, -half],
            "high": [half, floor + 10, half],
            "color": {"pattern": "planks", "color": "#b98f63", "size": 70}
            if hotel
            else {"pattern": "carpet", "color": "#59606a", "size": 60},
        },
    )
    trim = "#f4f2ec" if hotel else "#c9ced2"
    if hotel:  # a rug in the middle
        box((-230, floor - 3, -170), (230, floor, 170), "paint", "#8d5a4a")
        added[-1]["standIn"] = True  # the detailed room supplies a patterned rug
    # the door to the corridor, in the corner past the last wall
    box(
        (-half, -200, 395),
        (-half + 8, floor, 605),
        *(("wood", "#8f6c48") if hotel else ("paint", "#e9ebe8")),
    )
    box((-half + 8, -20, 410), (-half + 16, -12, 438), "steel", "#c9ced3")
    for z in (381, 605):
        box((-half, -214, z), (-half + 12, floor, z + 14), "paint", trim)
    box((-half, -214, 381), (-half + 12, -200, 619), "paint", trim)
    for low, high in (
        ((-half, top, half - 12), (half, top + 12, half)),
        ((-half, top, -half), (half, top + 12, -half + 12)),
        ((half - 12, top, -half), (half, top + 12, half)),
        ((-half, top, -half), (-half + 12, top + 12, half)),
    ):
        box(low, high, "paint", trim)
    # Cracks start just below the cornice. Keep the desk's central crack on the wood slats.
    rng = random.Random(31)
    cracks = [[] for _ in range(18)]
    for start in (-310, 34, 297, 565):
        x, y = float(start), -260.0
        depth = 632 if hotel and start == 34 else 639
        for i, segments in enumerate(cracks):
            nx, ny = x + rng.uniform(-19, 19), y + rng.uniform(6, 18)
            segments.append(
                [
                    round(x, 1),
                    round(y, 1),
                    round(nx, 1),
                    round(ny, 1),
                    depth,
                    round(1.5 - 0.06 * i, 2),
                ]
            )
            if i % 4 == 2:
                branch = x + rng.uniform(-40, 40)
                segments.append(
                    [
                        round(x, 1),
                        round(y, 1),
                        round(branch, 1),
                        round(y + 16, 1),
                        depth,
                        0.68,
                    ]
                )
            x, y = nx, ny
    told = {
        "floor": floor,
        "wall": half,
        "half": half,
        "pace": 360.0,
        "ceiling": top,
        "solids": found + added,
    }
    if hotel:
        told["lights"] = "hotel"
    else:  # only the office shakes, and it has no separate detail model
        from worlds.earthquake import office, quake

        props = office.PROPS | loose
        facing = {
            name: walls.index(spec["view"]) if spec["view"] in walls else 0
            for name, spec in props.items()
        }

        def axes(name, point, direction):
            x, z = scene.turned(
                float(point[0]),
                float(point[2]) - (0 if direction else room.WALL - half),
                facing[name],
            )
            return [round(x, 2), round(-float(point[1]), 2), round(-z, 2)]

        used = {part.get("motion") for part in found}
        props = {name: spec for name, spec in props.items() if name in used}
        told |= {
            "cracks": cracks,
            "details": False,
            "lights": "office",
            "poses": quake.poses(state.get("seed", 0), props, axes),
        }
        if state.get("pose") == "desk":  # the chair is pushed out of the way first
            for sample in told["poses"]["workstation chair"]["samples"]:
                sample[0] -= 250
                sample[2] += 90
    return told


def lying(view, item, at):
    """How a thing that can be taken moves in a quake: it swings, slides or drops."""
    place = room.KINDS[item["kind"]][2]
    spot = (float(at[0]), float(at[1]), float(room.WALL - at[2]))
    if place == "h":
        return {"view": view, "kind": "swing", "pivot": spot, "amp": 13}
    if at[1] >= room.FLOOR - 1:
        return {"view": view, "kind": "shift", "pivot": spot, "reach": 60}
    return {"view": view, "kind": "fall", "pivot": spot, "half": 10}


# Where your eye is on the sofa and under the desk, against that wall: x, y, distance from it.
EYES = {"sofa": (1, (0.0, 62.0, 170.0), 560.0), "desk": (0, (20.0, 146.0, 22.0), 340.0)}


def draw(state):
    turns = state.get("views", room.VIEWS).index(state["view"])
    pose = state.get("pose", "standing")
    layout = geometry(state, visible_wall=None if pose in EYES else state["view"])
    focal, middle, height = room.FOCAL, room.MIDDLE, 0.0
    if pose in EYES:  # seated or sheltering, you look out from that wall's furniture
        wall, (right, height, out), focal = EYES[pose]
        x, z = scene.turned(right, layout["half"] - out, wall)
        middle = (room.WIDTH / 2, room.ROOM / 2)
    else:
        if layout.get("lights") != "hotel":
            # You stand where the furniture of the wall behind you is, so it is left out.
            behind = (turns + 2) % 4
            layout["solids"] = [p for p in layout["solids"] if p.get("wall") != behind]
        x, z = scene.turned(0, layout["half"] - room.WALL, turns)
    slip, lift, tip, swing, roll = state.get("shake", (0.0,) * 5)
    frame = render(
        state.get("world", "hotelroom"),
        room=layout,
        position=[x + slip, lift - height, -z],
        rotation=[tip, swing - turns * np.pi / 2, roll],
        time=state.get("quake_time", 0),
        width=room.WIDTH,
        height=room.ROOM,
        focal=focal,
        middle=middle,
    )
    image = Image.new("RGB", (room.WIDTH, room.HEIGHT))
    image.paste(frame)
    return room.suitcase(image, state)
