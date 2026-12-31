"""Export Grocery's first shop from the Blender scene the models' pictures were rendered from.

    python site/scripts/grocery_web.py

Needs what worlds/grocery3d/build.py needs (Blender 4.2 as $BLENDER or `blender`, MPFB,
MAKEHUMAN_ASSETS) plus npx. It writes the page's walk bounds and details/grocery3d.glb. The
high-detail Blender scene stays in the working directory.
"""

import collections
import json
import os
import runpy
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "site/public/rl/scenes"
WORLD = ROOT / "worlds/grocery3d"
UNIT = 119.0  # the page's units in one metre
EYE = 1.7
LEFT, RIGHT, NEAR, FAR, CEILING = (
    -8.0,
    8.0,
    -8.0,
    26.0,
    4.6,
)  # build.py's walls, either side of the tills


def first_shop():
    """The seed 0 shop, with each lane's people taken from the rendered queue the simulator shows there."""
    sys.path.insert(0, str(ROOT))
    from worlds.grocery3d import SIGNS, Grocery3D

    env = Grocery3D()
    env.reset(seed=0)
    queues = json.loads((WORLD / "queues.json").read_text())
    lanes = []
    for lane in env.state()["lanes"]:
        shop, place = map(int, lane["view"].split("-"))
        drawn = dict(queues[shop]["lanes"][place])
        assert len(drawn["queue"]) == len(lane["queue"])
        assert all(
            bool(drawn.get(k)) == bool(lane.get(k))
            for k in ("trainee", "bagger", "asleep")
        )
        lanes.append(drawn | {"kind": lane["kind"], "sign": list(SIGNS[lane["kind"]])})
    return {"lanes": lanes}


def bounds(lanes, pitch):
    right = pitch * lanes + RIGHT
    middle = ((LEFT + right) / 2, (NEAR + FAR) / 2)
    half, across = (FAR - NEAR) / 2, (right - LEFT) / 2
    told = {
        "floor": round(EYE * UNIT, 1),
        "wall": half * UNIT,
        "half": half * UNIT,
        "across": across * UNIT,
        "pace": round((half - 0.6) / 1.1 * UNIT, 1),
        "ceiling": round((EYE - CEILING) * UNIT, 1),
        # start behind the queues, facing the middle tills
        "start": [
            round((pitch * (lanes - 1) / 2 - middle[0]) * UNIT, 1),
            round((middle[1] - 1) * UNIT, 1),
        ],
        "aisle": {
            "halfWidth": round((across - 0.8) * UNIT, 1),
            "front": round((half - 1) * UNIT, 1),
        },
        "look": [0, -0.06],
        "fov": 50,
        "solids": [],
    }
    (SCENES / "grocery3d.json").write_text(
        json.dumps(told, separators=(",", ":")) + "\n"
    )
    return middle


def cut(bpy, temp, **how):
    for modifier in list(temp.modifiers):
        temp.modifiers.remove(modifier)
    modifier = temp.modifiers.new("cut", "DECIMATE")
    for key, value in how.items():
        setattr(modifier, key, value)
    temp.modifiers.new("triangles", "TRIANGULATE")
    return bpy.data.meshes.new_from_object(
        temp.evaluated_get(bpy.context.evaluated_depsgraph_get())
    )


def thin(bpy):
    """Fix the poses, then cut each mesh by how often it repeats; the page draws repeats as instances."""
    data = bpy.data
    rigged = [
        o
        for o in data.objects
        if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)
    ]
    letters = [o for o in data.objects if o.type == "FONT"]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in rigged + letters:
        obj.hide_set(False)
        obj.select_set(True)
    bpy.context.view_layer.objects.active = rigged[0]
    bpy.ops.object.convert(target="MESH")
    people = {o.data.name for o in rigged}
    bpy.context.view_layer.update()
    placed = {o: o.matrix_world.copy() for o in data.objects}
    for obj, world in placed.items():
        obj.parent = None
        obj.matrix_parent_inverse.identity()
        obj.matrix_world = world
    for obj in list(placed):
        # the page has its own ceiling and lamps
        slab = (
            obj.type == "MESH"
            and obj.dimensions.x > 30
            and obj.dimensions.y > 30
            and obj.matrix_world.translation.z > 4
        )
        if obj.type != "MESH" or slab:
            data.objects.remove(obj)
    users = collections.Counter(o.data.name for o in data.objects)
    for mesh in list(data.meshes):
        repeats = users[mesh.name]
        triangles = sum(len(p.vertices) - 2 for p in mesh.polygons)
        goal = (
            triangles * 0.3
            if mesh.name in people
            else 400
            if repeats >= 100
            else 900
            if repeats >= 20
            else 2500
        )
        if not repeats or triangles <= goal * 1.2:
            continue
        temp = data.objects.new("temp", mesh)
        bpy.context.scene.collection.objects.link(temp)

        # flat-sided packs keep their corners; scanned shapes collapse evenly
        cheap = cut(
            bpy,
            temp,
            decimate_type="DISSOLVE",
            angle_limit=0.3,
            delimit={"UV", "MATERIAL"},
        )
        if len(cheap.polygons) > goal * 1.2 or mesh.name in people:
            data.meshes.remove(cheap)
            cheap = cut(bpy, temp, ratio=max(goal / triangles, 0.004))
        data.objects.remove(temp)
        name = mesh.name
        mesh.user_remap(cheap)
        cheap.name = name


def dye(bpy):
    """glTF drops the hue node that colours each figure's clothes and hair: paint it into their pictures."""
    import numpy as np

    def linear(c):
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    def screen(c):
        c = np.clip(c, 0, 1)
        return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)

    dyed = {}
    for mat in bpy.data.materials:
        tree = mat.node_tree if mat.use_nodes else None
        for node in [n for n in tree.nodes if n.type == "HUE_SAT"] if tree else []:
            found, behind = [], [node]
            while behind:  # the picture sits behind mix nodes, beside a shading map
                for socket in behind.pop().inputs:
                    for link in socket.links:
                        if link.from_node.type == "TEX_IMAGE":
                            found.append(link.from_node)
                        else:
                            behind.append(link.from_node)
            found.sort(key=lambda n: "diffuse" not in n.image.name)
            source = found[0] if found else None
            if source is None:
                continue
            hue, sat, light = (
                round(node.inputs[k].default_value, 4)
                for k in ("Hue", "Saturation", "Value")
            )
            key = (source.image.name, hue, sat, light)
            if key not in dyed:
                image = source.image.copy()
                image.name = "-".join(map(str, key))
                width, height = image.size
                if max(width, height) > 1024:
                    image.scale(
                        width * 1024 // max(width, height),
                        height * 1024 // max(width, height),
                    )
                dots = np.empty(len(image.pixels), dtype=np.float32)
                image.pixels.foreach_get(dots)
                dots = dots.reshape(-1, 4)
                rgb = linear(dots[:, :3])
                # the node's sums, in the light the renderer works in
                top, low = rgb.max(1), rgb.min(1)
                spread = top - low
                safe = np.where(spread > 0, spread, 1)
                r, g, b = rgb.T
                turn = np.where(
                    top == r,
                    (g - b) / safe % 6,
                    np.where(top == g, (b - r) / safe + 2, (r - g) / safe + 4),
                )
                turn = (np.where(spread > 0, turn, 0) / 6 + hue + 0.5) % 1 * 6
                rich = np.clip(
                    np.where(top > 0, spread / np.where(top > 0, top, 1), 0) * sat, 0, 1
                )
                value = top * light
                band = np.floor(turn).astype(int) % 6
                part = turn - np.floor(turn)
                p, q, t = (
                    value * (1 - rich),
                    value * (1 - rich * part),
                    value * (1 - rich * (1 - part)),
                )
                picks = [
                    (value, t, p),
                    (q, value, p),
                    (p, value, t),
                    (p, q, value),
                    (t, p, value),
                    (value, p, q),
                ]
                for k in range(3):
                    dots[:, k] = screen(np.choose(band, [pick[k] for pick in picks]))
                # a new picture: a copy of a file is read from the file again on export
                dyed[key] = bpy.data.images.new(
                    image.name + "-dyed", *image.size, alpha=True
                )
                dyed[key].pixels.foreach_set(dots.ravel())
                dyed[key].pack()
                bpy.data.images.remove(image)
            source.image = dyed[key]
            for link in list(node.outputs["Color"].links):
                tree.links.new(
                    node.inputs["Color"].links[0].from_socket, link.to_socket
                )
            tree.nodes.remove(node)

    # staff clothes are one flat colour, but glTF multiplies it by the picture that cuts them out
    blank = {}
    for mat in bpy.data.materials:
        tree = mat.node_tree if mat.use_nodes else None
        shader = tree and next(
            (n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None
        )
        if not shader or shader.inputs["Base Color"].links:
            continue
        for link in shader.inputs["Alpha"].links:
            cut = link.from_node
            if cut.type != "TEX_IMAGE":
                continue
            if cut.image.name not in blank:
                dots = np.empty(len(cut.image.pixels), dtype=np.float32)
                cut.image.pixels.foreach_get(dots)
                dots.reshape(-1, 4)[:, :3] = 1
                blank[cut.image.name] = bpy.data.images.new(
                    cut.image.name + "-cut", *cut.image.size, alpha=True
                )
                blank[cut.image.name].pixels.foreach_set(dots)
                blank[cut.image.name].pack()
            cut.image = blank[cut.image.name]


def unwrap(bpy):
    """glTF has no object-space mapping: give the floor and the printed packs the same pictures as UVs."""
    from mathutils import Vector

    done = set()
    for mesh in bpy.data.meshes:
        for mat in mesh.materials:
            tree = mat.node_tree if mat and mat.use_nodes else None
            mapping = tree and next(
                (n for n in tree.nodes if n.type == "MAPPING"), None
            )
            if not mapping:
                continue
            scale, shift = (
                Vector(mapping.inputs["Scale"].default_value),
                Vector(mapping.inputs["Location"].default_value),
            )
            boxed = any(
                n.type == "TEX_IMAGE" and n.projection == "BOX" for n in tree.nodes
            )
            mat["mapped"] = True
            if mesh.name in done:
                continue
            done.add(mesh.name)
            layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
            for face in mesh.polygons:
                normal = face.normal
                axis = max(range(3), key=lambda k: abs(normal[k])) if boxed else 2
                for loop in face.loop_indices:
                    at = mesh.vertices[mesh.loops[loop].vertex_index].co
                    x, y, z = (at[k] * scale[k] + shift[k] for k in range(3))
                    if axis == 0:
                        layer.data[loop].uv = (y if normal.x > 0 else 1 - y, z)
                    elif axis == 1:
                        layer.data[loop].uv = (1 - x if normal.y > 0 else x, z)
                    else:
                        layer.data[loop].uv = (x, y)
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        tree = mat.node_tree
        for node in list(tree.nodes):
            if node.type in ("NORMAL_MAP", "BUMP") or (
                mat.get("mapped") and node.type in ("MAPPING", "TEX_COORD")
            ):
                tree.nodes.remove(node)
            elif node.type == "TEX_IMAGE":
                node.projection = "FLAT"
    for image in bpy.data.images:
        width, height = image.size
        cap = (
            1024
            if any(word in image.name for word in ("skin", "diffuse", "floor"))
            else 512
        )
        if max(width, height) > cap:
            image.scale(
                max(1, width * cap // max(width, height)),
                max(1, height * cap // max(width, height)),
            )


def cutouts(path):
    """Hair, lashes and clothes are cut out by their pictures; blending them hides what is behind."""
    raw = path.read_bytes()
    size = struct.unpack("<I", raw[12:16])[0]
    told, rest = json.loads(raw[20 : 20 + size]), raw[20 + size :]
    for mat in told["materials"]:
        if mat.get("alphaMode") == "BLEND" and "baseColorTexture" in mat.get(
            "pbrMetallicRoughness", {}
        ):
            mat |= {"alphaMode": "MASK", "alphaCutoff": 0.5}
    text = json.dumps(told, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        raw[:8]
        + struct.pack("<II", 20 + len(text) + len(rest), len(text))
        + b"JSON"
        + text
        + rest
    )


def export():
    import bpy

    state = json.loads(os.environ["GROCERY_SHOP"])
    os.chdir(WORLD)
    sys.argv = sys.argv[:1]
    build = runpy.run_path(str(WORLD / "build.py"), run_name="grocery_build")
    middle = bounds(len(state["lanes"]), build["PITCH"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build["shop"](state)
    dye(bpy)
    thin(bpy)
    unwrap(bpy)
    # the page has x across the tills and stands at the middle of the floor, eyes at zero
    root = bpy.data.objects.new("shop", None)
    bpy.context.scene.collection.objects.link(root)
    for obj in bpy.data.objects:
        if obj is not root:
            obj.parent = root
    root.scale = (UNIT, UNIT, UNIT)
    root.location = (-middle[0] * UNIT, -middle[1] * UNIT, -EYE * UNIT)
    bpy.ops.export_scene.gltf(
        filepath=os.environ["GROCERY_GLB"],
        export_image_format="WEBP",
        export_image_quality=80,
        export_animations=False,
        export_copyright="MakeHuman system assets (CC0), Poly Haven models (CC0), Whimsical Bench shop",
    )


def main():
    state = first_shop()
    glb = Path("grocery.glb").resolve()
    env = os.environ | {"GROCERY_SHOP": json.dumps(state), "GROCERY_GLB": str(glb)}
    blender = os.environ.get("BLENDER", "blender")
    subprocess.run(
        [blender, "-b", "--python-exit-code", "1", "-P", __file__], check=True, env=env
    )
    cutouts(glb)
    # -noq: three r169 misplaces quantized instances
    subprocess.run(
        [
            "npx",
            "--yes",
            "gltfpack@0.22.0",
            "-i",
            str(glb),
            "-o",
            str(SCENES / "details/grocery3d.glb"),
            "-cc",
            "-mi",
            "-noq",
        ],
        check=True,
    )


if __name__ == "__main__":
    export() if "GROCERY_SHOP" in os.environ else main()
