"""Bake posed MakeHuman actors for the page render into a local Blender library.

Use Blender 4.2 with MPFB 2 and MakeHuman's CC0 system assets in MAKEHUMAN_ASSETS.
The full Blender libraries stay local. The page uses the stills and a simplified GLB.
"""
import math
import os
from pathlib import Path

import bpy
import addon_utils
from mathutils import Vector, Matrix

addon_utils.enable("bl_ext.blender_org.mpfb", default_set=True)
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService

ASSETS = Path(os.environ["MAKEHUMAN_ASSETS"])
FACE = Path(bpy.utils.user_resource("EXTENSIONS")) / "blender_org/mpfb/data/targets/expression/units"
LOOKS = [
    ("female", "caucasian", "long01", "casualsuit02"),
    ("male", "african", "short02", "casualsuit01"),
    ("female", "asian", "ponytail01", "sportsuit01"),
    ("male", "caucasian", "short01", "casualsuit03"),
    ("female", "african", "afro01", "casualsuit01"),
    ("male", "asian", "short04", "casualsuit02"),
    ("female", "caucasian", "bob02", "sportsuit01"),
    ("male", "african", "afro01", "casualsuit04"),
    ("female", "asian", "braid01", "casualsuit02"),
    ("male", "caucasian", "short03", "casualsuit05"),
    ("female", "african", "bob01", "sportsuit01"),
    ("male", "asian", "short02", "casualsuit06"),
]


def dress(index):
    sex, skin, hair, outfit = LOOKS[index]
    macro = TargetService.get_default_macro_info_dict()
    macro.update(gender=float(sex == "male"), age=0.39 + 0.06 * (index % 5),
                 weight=0.36 + 0.09 * (index % 4), muscle=0.44,
                 race={group: float(group == skin) for group in ("caucasian", "african", "asian")})
    body = HumanService.create_human(macro_detail_dict=macro, scale=0.1)
    expression = {"mouth-corner-puller": 0.85, "mouth-open": (0.22, 0.65, 0.1, 0.95)[index % 4],
                  "eyebrows-left-up": 0.52, "eyebrows-right-up": 0.52}
    for move, weight in expression.items():
        TargetService.load_target(body, str(FACE / skin / f"{move}.target.gz"), weight=weight, name=move)
    rig = HumanService.add_builtin_rig(body, "default")
    name = f"young_{skin}_{sex}"
    HumanService.set_character_skin(str(ASSETS / "skins" / name / f"{name}.mhmat"), body, skin_type="GAMEENGINE")
    body["part"] = "skin"
    for kind, folder, name, part in (
        ("Clothes", "clothes", f"{sex}_{outfit}", "top"),
        ("Clothes", "clothes", f"shoes0{1 + index % 5}", "shoes"),
        ("Hair", "hair", hair, "hair"),
        ("Eyes", "eyes", "low-poly", "eyes"),
        ("Eyebrows", "eyebrows", f"eyebrow00{1 + index % 8}", "brows"),
        ("Teeth", "teeth", "teeth_base", "teeth"),
    ):
        obj = HumanService.add_mhclo_asset(str(ASSETS / folder / name / f"{name}.mhclo"), body,
                                          asset_type=kind, subdiv_levels=0, material_type="MAKESKIN")
        obj["part"] = part
    return rig


def bend(rig, bone, x=0, y=0, z=0):
    joint = rig.pose.bones[bone]
    joint.rotation_mode = "XYZ"
    joint.rotation_euler = tuple(map(math.radians, (x, y, z)))


def pose(rig, action, index):
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bend(rig, "neck01", x=-6 - index % 4, z=index % 5 - 2)
    bend(rig, "head", y=(index % 5 - 2) * 4)
    bpy.context.view_layer.update()

    def aim(name, direction):
        bone = rig.pose.bones[name + "." + side]
        rotation = (bone.tail - bone.head).rotation_difference(Vector(direction))
        bone.matrix = Matrix.LocRotScale(bone.head, rotation @ bone.matrix.to_quaternion(), (1, 1, 1))
        bpy.context.view_layer.update()

    for side, sign in (("R", 1), ("L", -1)):
        high = action == "hands" or (side == "R" and action in ("phone", "fist"))
        if high:
            spread = 0.32 if action == "phone" else 0.5 + index % 3 * 0.16
            aim("upperarm01", (-sign * spread, -0.78, 1))
            aim("lowerarm01", (sign * 0.25, -0.3, 1))
            aim("wrist", (0, -0.1, 1))
            if action in ("fist", "phone"):
                for finger in range(2, 6):
                    for joint in range(1, 4):
                        bend(rig, f"finger{finger}-{joint}.{side}", x=68 if action == "fist" else 30)
        elif action == "drums":
            aim("upperarm01", (-0.35 * sign, -0.66, -1))
            aim("lowerarm01", (0.24 * sign, -1, 0.7 if sign == 1 else -0.24))
            for finger in range(2, 6):
                for joint in range(1, 4):
                    bend(rig, f"finger{finger}-{joint}.{side}", x=55)
        elif action == "guitar":
            aim("upperarm01", (-sign * 0.34, -0.22, -1))
            aim("lowerarm01", (0.9, -0.85, -0.5) if side == "R" else (0.65, -1, 0.53))
            aim("wrist", (1, 0, -0.55) if side == "R" else (0.3, -0.25, 1))
            for finger in range(2, 6):
                for joint in range(1, 4):
                    bend(rig, f"finger{finger}-{joint}.{side}", x=37)
        elif action == "sing" and side == "R":
            aim("upperarm01", (-0.15, -1, -0.71))
            aim("lowerarm01", (1, -0.24, 1.7))
            aim("wrist", (0.42, 0, 1))
            for finger in range(2, 6):
                for joint in range(1, 4):
                    bend(rig, f"finger{finger}-{joint}.{side}", x=42)
        elif action == "sing":
            aim("upperarm01", (0.9, -0.55, 0.38))
            aim("lowerarm01", (0.7, -0.25, 1))
            aim("wrist", (0.25, 0, 1))
        else:
            bend(rig, "upperarm01." + side, x=4, z=sign * (39 + index % 6))
            bend(rig, "lowerarm01." + side, x=13 + index % 3 * 9)
    bpy.context.view_layer.update()


def bake(rig, index, action):
    pose(rig, action, index)
    graph = bpy.context.evaluated_depsgraph_get()
    collection = bpy.data.collections.new(f"{index}-{action}")
    for child in rig.children_recursive:
        if child.type != "MESH" or "part" not in child:
            continue
        obj = child.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(obj, depsgraph=graph)
        mesh.transform(obj.matrix_world)
        copy = bpy.data.objects.new(child["part"], mesh)
        collection.objects.link(copy)
        copy["part"] = child["part"]
        if child["part"] == "skin":
            collection["height"] = max(v.co.z for v in mesh.vertices if abs(v.co.x) < 0.11 and abs(v.co.y) < 0.16)
    collection["hand"] = tuple(rig.matrix_world @ rig.pose.bones["finger3-1.R"].head)
    collection["left"] = tuple(rig.matrix_world @ rig.pose.bones["finger3-1.L"].head)
    for side in ("L", "R"):
        wrist = rig.pose.bones["wrist." + side]
        collection["wrist" + side] = tuple(rig.matrix_world @ wrist.head)
        collection["palm" + side] = tuple(rig.matrix_world @ wrist.tail)
    collection["head"] = tuple(rig.matrix_world @ rig.pose.bones["head"].tail)
    print(collection.name, collection["height"], tuple(collection["hand"]), tuple(collection["head"]), flush=True)
    return collection


def main():
    for index in range(len(LOOKS)):
        output = Path(f"actor-{index}.blend")
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()
        bpy.ops.outliner.orphans_purge(do_recursive=True)
        rig = dress(index)
        actions = ["none", "phone", "fist", "hands"]
        if index < 4:
            actions.append(("guitar", "drums", "guitar", "sing")[index])
        variants = {bake(rig, index, action) for action in actions}
        pending = output.with_suffix(".pending.blend")
        bpy.data.libraries.write(str(pending.resolve()), variants, fake_user=True, compress=True)
        with bpy.data.libraries.load(str(pending.resolve())) as (src, _):
            assert set(src.collections) == {f"{index}-{action}" for action in actions}
        pending.replace(output)


if __name__ == "__main__":
    main()
    # Standalone bpy 4.2 with MPFB crashes in Python shutdown on macOS arm64.
    # All libraries are closed and validated by this point.
    os._exit(0)
