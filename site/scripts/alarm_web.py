"""Export Last Alarm's bedroom from the Blender scene the models' photographs were rendered from.

    ALARM_ASSETS=~/polyhaven python site/scripts/alarm_web.py

Needs what worlds/alarm/build.py needs (Blender as $BLENDER or `blender`, ALARM_ASSETS) plus npx.
It writes the page's walk bounds and details/alarm.glb. The hub shows the first alarm's home
screen and the calendar its month, as in the first photograph a model is sent.
"""

import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "site/public/rl/scenes"
WORLD = ROOT / "worlds/alarm"
UNIT = 119.0  # the page's units in one metre
EYE = 1.4  # the height build.py photographs the room from
LEFT, RIGHT, NEAR, FAR, CEILING = -1.0, 5.0, 0.0, 5.0, 2.7  # build.py's walls
STAND = (2.75, 2.45)  # where build.py's room camera stands
WALK = (
    1.7,
    4.3,
    2.3,
    4.4,
)  # the clear floor past the bed: x from and to, y from and to


def bounds():
    middle = ((LEFT + RIGHT) / 2, (NEAR + FAR) / 2)
    half, across = (FAR - NEAR) / 2, (RIGHT - LEFT) / 2
    # the window wall is behind the page's forward direction, so the visitor starts turned round
    told = {
        "floor": round(EYE * UNIT, 1),
        "wall": half * UNIT,
        "half": half * UNIT,
        "across": across * UNIT,
        "pace": round((middle[1] - WALK[2]) / 1.1 * UNIT, 1),
        "ceiling": round((EYE - CEILING) * UNIT, 1),
        "start": [
            round((STAND[0] - middle[0]) * UNIT, 1),
            round((middle[1] - STAND[1]) * UNIT, 1),
        ],
        "aisle": {
            "halfWidth": round(min(middle[0] - WALK[0], WALK[1] - middle[0]) * UNIT, 1),
            "front": round((WALK[3] - middle[1]) * UNIT, 1),
        },
        "look": [2.95, -0.26],
        "fov": 50,
        "lights": "bedroom",
        "solids": [],
    }
    (SCENES / "alarm.json").write_text(json.dumps(told, separators=(",", ":")) + "\n")
    return middle


def plain(bpy):
    """glTF keeps a picture or a colour per input: drop the dust film and tint, which are node maths."""
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        t = m.node_tree
        b = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not b:
            continue
        for name in ("Base Color", "Roughness"):
            inp = b.inputs[name]
            while inp.is_linked and inp.links[0].from_node.type == "MIX":
                node = inp.links[0].from_node
                a = node.inputs["A"]
                if node.blend_type == "MULTIPLY":
                    # the dried leaves: paint the tinted grey into the picture, which glTF can carry
                    grey = a.links[0].from_node
                    shot = grey.inputs[0].links[0].from_node
                    old = shot.image
                    px = np.empty(old.size[0] * old.size[1] * 4, np.float32)
                    old.pixels.foreach_get(px)
                    px = px.reshape(-1, 4)
                    light = px[:, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
                    px[:, :3] = np.minimum(2.5 * light, 1)[:, None] * np.array(
                        node.inputs["B"].default_value[:3], np.float32
                    )
                    dry = bpy.data.images.new(old.name + "_dry", *old.size, alpha=True)
                    dry.pixels.foreach_set(px.ravel())
                    dry.pack()
                    shot.image = dry
                    t.links.remove(inp.links[0])
                    t.links.new(shot.outputs["Color"], inp)
                    break
                t.links.remove(inp.links[0])
                if a.is_linked:
                    t.links.new(a.links[0].from_socket, inp)
                else:
                    v = a.default_value
                    inp.default_value = v if name == "Base Color" else v[0]


def shared(bpy):
    """Each fallen leaf was loaded with its own copy of the same material and pictures."""
    first = {}
    for o in bpy.data.objects:
        if o.type == "MESH":
            for slot in o.material_slots:
                if slot.material:
                    slot.material = first.setdefault(
                        slot.material.name.split(".")[0], slot.material
                    )


def picture(bpy, m, path, glow):
    t = m.node_tree
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    i = t.nodes.new("ShaderNodeTexImage")
    i.image = bpy.data.images.load(path)
    for name in ("Emission Color",) if glow else ("Base Color",):
        for link in list(b.inputs[name].links):
            t.links.remove(link)
        t.links.new(i.outputs["Color"], b.inputs[name])


def export():
    import bpy

    build = runpy.run_path(str(WORLD / "build.py"), run_name="alarm_build")
    middle = bounds()
    plain(bpy)
    shared(bpy)
    for o in list(bpy.data.objects):
        names = [m.name for m in o.data.materials if m] if o.type == "MESH" else []
        # the page has its own air, ceiling and lamps; rig handles are not furniture
        if (
            o.type == "LIGHT"
            or "air" in names
            or "ceil" in names
            or (o.data and o.data.name.startswith(("wdg", "WGT")))
        ):
            bpy.data.objects.remove(o)
    # the window shows the overcast day outside; the frame's and clock's glass is clear
    for m in bpy.data.materials:
        if "glass" not in m.name:
            continue
        t = m.node_tree
        b = t.nodes["Principled BSDF"]
        for name in ("Base Color", "Roughness", "Alpha"):
            for link in list(b.inputs[name].links):
                t.links.remove(link)
        b.inputs["Roughness"].default_value = 0.1
        b.inputs["Transmission Weight"].default_value = 0
        if m.name == "glass":
            b.inputs["Base Color"].default_value = (0.75, 0.8, 0.85, 1)
            b.inputs["Emission Color"].default_value = (0.72, 0.8, 0.9, 1)
            b.inputs["Emission Strength"].default_value = 1
        else:
            b.inputs["Base Color"].default_value = (1, 1, 1, 1)
            b.inputs["Alpha"].default_value = 0.08
    picture(bpy, bpy.data.materials["screen"], os.environ["ALARM_SCREEN"], True)
    picture(bpy, bpy.data.materials["paper"], os.environ["ALARM_PAGE"], False)
    # the paper is a box: lay the page over its room-facing side, upright
    paper = next(
        o
        for o in bpy.data.objects
        if o.type == "MESH" and o.data.materials[:1] == [bpy.data.materials["paper"]]
    )
    (x0, _, z0), (x1, _, z1) = build["CAL"]
    uv = paper.data.uv_layers.active.data
    for loop in paper.data.loops:
        co = paper.matrix_world @ paper.data.vertices[loop.vertex_index].co
        uv[loop.index].uv = ((x1 - co.x) / (x1 - x0), (co.z - z0) / (z1 - z0))
    bpy.context.view_layer.update()
    for o in bpy.data.objects:
        if o.type == "MESH":
            for mod in list(o.modifiers):
                if mod.type == "COLLISION":
                    o.modifiers.remove(mod)
    root = bpy.data.objects.new("bedroom", None)
    bpy.context.scene.collection.objects.link(root)
    for o in bpy.data.objects:
        if o is not root and o.parent is None:
            o.parent = root
    root.scale = (UNIT, UNIT, UNIT)
    root.location = (-middle[0] * UNIT, -middle[1] * UNIT, -EYE * UNIT)
    bpy.ops.export_scene.gltf(
        filepath=os.environ["ALARM_GLB"],
        export_image_format="WEBP",
        export_image_quality=80,
        export_animations=False,
        export_apply=True,
        export_skins=False,
        export_copyright="Poly Haven models and textures (CC0), Whimsical Bench bedroom",
    )


def main():
    sys.path.insert(0, str(ROOT))
    from worlds.alarm import LastAlarm, room

    env = LastAlarm()
    env.reset(seed=0)
    work = Path(tempfile.mkdtemp())
    env.shown.convert("RGB").save(work / "screen.png")
    room.calendar(env.synced).save(work / "page.png")
    glb = work / "alarm.glb"
    env_ = os.environ | {
        "ALARM_SCREEN": str(work / "screen.png"),
        "ALARM_PAGE": str(work / "page.png"),
        "ALARM_GLB": str(glb),
    }
    blender = os.environ.get("BLENDER", "blender")
    subprocess.run(
        [blender, "-b", "--python-exit-code", "1", "-P", __file__], check=True, env=env_
    )
    # -noq: three r169 misplaces quantized instances
    subprocess.run(
        [
            "npx",
            "--yes",
            "gltfpack@0.22.0",
            "-i",
            str(glb),
            "-o",
            str(SCENES / "details/alarm.glb"),
            "-cc",
            "-noq",
        ],
        check=True,
    )


if __name__ == "__main__":
    export() if "ALARM_GLB" in os.environ else main()
