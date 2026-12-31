"""Render a shop's views in Blender: `blender -b -P build.py -- queues.json views/ [batch ...]`.

Needs Blender 4.2 with the MPFB extension and the MakeHuman system assets (CC0) unpacked
at $MAKEHUMAN_ASSETS. Each shopper is a clothed MakeHuman figure built from the shop's
saved state, so the same state always gives the same people.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
from mathutils import Matrix, Vector

ASSETS = Path(os.environ.get("MAKEHUMAN_ASSETS", "~/tools/mhdata")).expanduser()
PITCH, HEAD, GAP = (
    4.4,
    9.0,
    1.45,
)  # lane spacing, where the served shopper stands, queue gap
WIDTH, HEIGHT, SAMPLES = 1280, 720, 32
OUTFITS = {
    "female": (
        "female_casualsuit01",
        "female_casualsuit02",
        "female_elegantsuit01",
        "female_sportsuit01",
    ),
    "male": (
        "male_casualsuit01",
        "male_casualsuit02",
        "male_casualsuit03",
        "male_casualsuit04",
        "male_casualsuit05",
        "male_casualsuit06",
        "male_elegantsuit01",
    ),
}
HAIR = {
    "female": ("bob01", "bob02", "braid01", "long01", "ponytail01", "afro01"),
    "male": ("short01", "short02", "short03", "short04", "afro01"),
}
STAFF_RED = (0.75, 0.05, 0.05, 1)
GOODS = Path(os.environ.get("GROCERY_GOODS", "~/tools/polyhaven")).expanduser()
LABELS = Path(
    os.environ.get("GROCERY_LABELS", Path(__file__).with_name("labels"))
).expanduser()
TEXTURES = Path(
    os.environ.get("GROCERY_TEXTURES", "~/tools/polyhaven_tex")
).expanduser()
# Printed packs (width, depth, height in metres); the rest of the goods are scanned models.
PACKS = {
    "cereal1": (0.2, 0.07, 0.3),
    "cereal2": (0.2, 0.07, 0.3),
    "soap": (0.2, 0.09, 0.3),
    "chips": (0.2, 0.06, 0.3),
    "pizza": (0.28, 0.04, 0.28),
    "rolls": (0.45, 0.22, 0.3),
}
BIG = (
    "cereal1",
    "cereal2",
    "soap",
    "chips",
    "pizza",
    "plastic_bottle_gallon",
    "long_life_food_milk",
    "all_purpose_cleaner",
    "bleach_bottle",
    "wine_bottles_01_bordeaux",
    "wine_bottles_01_champagne",
    "carrot_cake",
    "bananas_bunch",
    "long_life_food_beans",
    "long_life_food_tomatoes",
    "strawberry_chocolate_cake",
)
SMALL = (
    "food_apple_01",
    "lemon",
    "food_avocado_01",
    "food_pomegranate_01",
    "yellow_onion",
    "hamburger_buns_01",
    "croissant",
    "food_lime_01",
    "sweet_potato",
)
SHELF = {}
FACE = (
    Path(bpy.utils.user_resource("EXTENSIONS"))
    / "blender_org/mpfb/data/targets/expression/units"
)
# How much of each face movement makes a mood.
MOODS = {
    "calm": {},
    "happy": {
        "mouth-corner-puller": 1.0,
        "mouth-open": 0.35,
        "eye-left-slit": 0.4,
        "eye-right-slit": 0.4,
    },
    "thrilled": {
        "mouth-corner-puller": 1.0,
        "mouth-open": 1.0,
        "eyebrows-left-up": 1.0,
        "eyebrows-right-up": 1.0,
        "eye-left-opened-up": 0.8,
        "eye-right-opened-up": 0.8,
    },
    "cross": {
        "eyebrows-left-down": 1.0,
        "eyebrows-right-down": 1.0,
        "mouth-open": 0.8,
        "mouth-depression": 1.0,
        "nose-left-elevation": 0.8,
        "nose-right-elevation": 0.8,
    },
    "fed up": {
        "eyebrows-left-down": 0.8,
        "eyebrows-right-down": 0.8,
        "mouth-depression": 1.0,
        "mouth-compression": 0.8,
        "eye-left-slit": 0.6,
        "eye-right-slit": 0.6,
    },
    "shocked": {
        "mouth-open": 1.0,
        "mouth-pursing": 0.5,
        "eyebrows-left-up": 1.0,
        "eyebrows-right-up": 1.0,
        "eye-left-opened-up": 1.0,
        "eye-right-opened-up": 1.0,
    },
    "sheepish": {
        "mouth-retraction": 0.8,
        "mouth-corner-puller": 0.5,
        "eyebrows-left-inner-up": 1.0,
        "eyebrows-right-inner-up": 1.0,
    },
    "asleep": {"eye-left-closure": 1.0, "eye-right-closure": 1.0, "mouth-open": 0.7},
}


def material(name, color, rough=0.6, alpha=1.0, emit=0.0):
    key = f"{name}{color}{alpha}{emit}"
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    mat = bpy.data.materials.new(key)
    mat.use_nodes = True
    node = mat.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value = (*color[:3], 1)
    node.inputs["Roughness"].default_value = rough
    node.inputs["Alpha"].default_value = alpha
    if emit:
        node.inputs["Emission Color"].default_value = (*color[:3], 1)
        node.inputs["Emission Strength"].default_value = emit
    return mat


def solid(kind, mat):
    """One shared unit cube or cylinder per material: adding shapes one by one is slow."""
    key = f"{kind}{mat.name}"
    if key not in bpy.data.meshes:
        if kind == "cube":
            bpy.ops.mesh.primitive_cube_add(size=1)
        else:
            bpy.ops.mesh.primitive_cylinder_add(radius=1, depth=1, vertices=20)
        first = bpy.context.object
        first.data.name = key
        first.data.materials.append(mat)
        bpy.data.objects.remove(first)
    thing = bpy.data.objects.new(kind, bpy.data.meshes[key])
    bpy.context.collection.objects.link(thing)
    return thing


def box(lo, hi, color, parent=None, **look):
    lo, hi = Vector(lo), Vector(hi)
    thing = solid("cube", material("box", color, **look))
    thing.location = (lo + hi) / 2
    thing.scale = hi - lo
    if parent:
        thing.parent = parent
    return thing


def rod(a, b, radius, color, parent=None):
    a, b = Vector(a), Vector(b)
    thing = solid("rod", material("rod", color, rough=0.3))
    thing.location = (a + b) / 2
    thing.scale = (radius, radius, (b - a).length)
    thing.rotation_mode = "QUATERNION"
    thing.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(b - a)
    if parent:
        thing.parent = parent
    return thing


def words(text, at, size, color, facing=math.pi / 2, parent=None):
    thing = bpy.data.objects.new("Text", bpy.data.curves.new("Text", "FONT"))
    bpy.context.collection.objects.link(thing)
    thing.location = at
    thing.rotation_euler = (facing, 0, 0)
    thing.data.body = text
    thing.data.size = size
    thing.data.align_x = "CENTER"
    thing.data.align_y = "CENTER"
    thing.data.extrude = 0.002
    thing.data.materials.append(material("ink", color, emit=0.6))
    if parent:
        thing.parent = parent
    return thing


def tint(thing, hue, light=1.0, sat=1.0):
    """Shift the colour of a figure's clothes or hair."""
    for slot in thing.material_slots:
        tree = slot.material.node_tree
        shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if shader is None or not shader.inputs["Base Color"].links:
            continue
        link = shader.inputs["Base Color"].links[0]
        node = tree.nodes.new("ShaderNodeHueSaturation")
        node.inputs["Hue"].default_value = hue
        node.inputs["Saturation"].default_value = sat
        node.inputs["Value"].default_value = light
        tree.links.new(link.from_socket, node.inputs["Color"])
        tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])


def paint(thing, color):
    """Give a figure's garment one flat colour."""
    for slot in thing.material_slots:
        tree = slot.material.node_tree
        shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if shader is None:
            continue
        for link in list(shader.inputs["Base Color"].links):
            tree.links.remove(link)
        shader.inputs["Base Color"].default_value = color


def bend(rig, bone, x=0, y=0, z=0):
    part = rig.pose.bones[bone]
    part.rotation_mode = "XYZ"
    part.rotation_euler = [math.radians(a) for a in (x, y, z)]


def person(who, staff=False):
    """One clothed figure from its saved look; returns the rig, standing at the origin."""
    sex = who["sex"]
    old = who["age"] == "old"
    macro = TargetService.get_default_macro_info_dict()
    macro.update(
        gender=0.0 if sex == "female" else 1.0,
        age={"child": 0.19, "young": 0.45, "middleage": 0.65, "old": 0.95}[who["age"]],
        weight=who["weight"],
        muscle=0.4,
        race={
            k: 1.0 if k == who["race"] else 0.0
            for k in ("asian", "caucasian", "african")
        },
    )
    base = HumanService.create_human(macro_detail_dict=macro, scale=0.1)
    for move, much in MOODS[who.get("mood", "calm")].items():
        TargetService.load_target(
            base, str(FACE / who["race"] / f"{move}.target.gz"), weight=much, name=move
        )
    rig = HumanService.add_builtin_rig(base, "default")
    skin_age = "young" if who["age"] == "child" else who["age"]
    skin = f"{skin_age}_{who['race']}_{sex}"
    HumanService.set_character_skin(
        str(ASSETS / "skins" / skin / f"{skin}.mhmat"), base, skin_type="GAMEENGINE"
    )
    wear = [
        ("Clothes", "clothes", OUTFITS[sex][who["outfit"] % len(OUTFITS[sex])]),
        ("Clothes", "clothes", f"shoes0{1 + who['outfit'] % 6}"),
        ("Hair", "hair", HAIR[sex][who["hair"] % len(HAIR[sex])]),
        ("Eyes", "eyes", "low-poly"),
        ("Eyebrows", "eyebrows", f"eyebrow00{1 + who['hair'] % 9}"),
    ]
    for kind, folder, name in wear:
        HumanService.add_mhclo_asset(
            str(ASSETS / folder / name / f"{name}.mhclo"),
            base,
            asset_type=kind,
            subdiv_levels=0,
            material_type="MAKESKIN",
        )
    for child in rig.children_recursive:
        label = child.name.split(".", 1)[-1]
        if label.startswith(("female_", "male_")):
            if staff:
                paint(child, STAFF_RED)
            else:
                tint(child, who["hue"], light=who["light"])
        elif label.split("0")[0] in (
            "bob",
            "braid",
            "long",
            "ponytail",
            "afro",
            "short",
        ):
            if old:
                tint(child, 0.5, light=2.6, sat=0.0)
            else:
                tint(child, 0.5, light=who["hair_light"])
    size = who["height"] / 1.667 * (0.66 if who["age"] == "child" else 1.0)
    rig.scale = (size,) * 3
    for side, sign in (("L", -1), ("R", 1)):
        bend(rig, f"upperarm01.{side}", z=sign * 42)
    return rig


def hand(rig, side):
    """Where a hand is in the shop, once the figure is posed and standing."""
    bpy.context.view_layer.update()
    return rig.matrix_world @ rig.pose.bones[f"wrist.{side}"].tail


def stock():
    """Load every product once; `put` then places copies that share its mesh."""
    if SHELF:
        return
    for path in sorted(GOODS.glob("*/*.gltf")):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(path))
        for thing in set(bpy.data.objects) - before:
            if thing.type != "MESH":
                bpy.data.objects.remove(thing)
                continue
            mesh = thing.data
            mesh.transform(thing.matrix_world)
            corners = np.array([v.co for v in mesh.vertices])
            low, high = corners.min(0), corners.max(0)
            middle = (low + high) / 2
            mesh.transform(Matrix.Translation((-middle[0], -middle[1], -low[2])))
            SHELF[thing.name] = (mesh, tuple(high - low))
            bpy.data.objects.remove(thing)
    for name, size in PACKS.items():
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5))
        thing = bpy.context.object
        mesh = thing.data
        mesh.transform(thing.matrix_world)
        mesh.transform(Matrix.Diagonal((*size, 1)))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        tree = mat.node_tree
        image = tree.nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(str(LABELS / f"{name}.jpg"))
        image.projection = "BOX"
        coords = tree.nodes.new("ShaderNodeTexCoord")
        mapping = tree.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = [1 / s for s in size]
        mapping.inputs["Location"].default_value = (0.5, 0.5, 0)
        tree.links.new(coords.outputs["Object"], mapping.inputs["Vector"])
        tree.links.new(mapping.outputs["Vector"], image.inputs["Vector"])
        shader = tree.nodes["Principled BSDF"]
        tree.links.new(image.outputs["Color"], shader.inputs["Base Color"])
        shader.inputs["Roughness"].default_value = 0.35
        mesh.materials.append(mat)
        SHELF[name] = (mesh, size)
        bpy.data.objects.remove(thing)


def put(name, at, turn=0.0, tilt=0.0, parent=None, scale=1.0):
    mesh, _ = SHELF[name]
    thing = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(thing)
    thing.location = at
    thing.rotation_euler = (tilt, 0, turn)
    thing.scale = (scale,) * 3
    if parent:
        thing.parent = parent
    return thing


def heap(rng, lo, hi, layers, parent=None, tidy=False):
    """Fill a box-shaped space with groceries, a layer at a time; returns the top."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    nx = max(1, int((hi[0] - lo[0]) / 0.24))
    ny = max(1, int((hi[1] - lo[1]) / 0.2))
    z = lo[2]
    for layer in range(layers):
        tall = 0.0
        for ix in range(nx):
            for iy in range(ny):
                cx = lo[0] + (ix + 0.5) * (hi[0] - lo[0]) / nx
                cy = lo[1] + (iy + 0.5) * (hi[1] - lo[1]) / ny
                if rng.random() < 0.7:
                    name = BIG[rng.integers(len(BIG))]
                    size = SHELF[name][1]
                    lying = size[2] > 0.26 and layer > 0 and not tidy
                    put(
                        name,
                        (cx, cy, z + (size[1] / 2 if lying else 0)),
                        turn=rng.uniform(-0.4, 0.4)
                        + (math.pi / 2 if size[0] > 0.3 else 0),
                        tilt=math.pi / 2
                        if lying
                        else rng.uniform(-0.1, 0.1) * (not tidy),
                        parent=parent,
                    )
                    tall = max(tall, size[1] if lying else min(size[2], 0.24))
                else:
                    name = SMALL[rng.integers(len(SMALL))]
                    size = SHELF[name][1]
                    for _ in range(3):
                        put(
                            name,
                            (
                                cx + rng.uniform(-0.06, 0.06),
                                cy + rng.uniform(-0.05, 0.05),
                                z + rng.uniform(0, 0.03),
                            ),
                            turn=rng.uniform(0, 6.3),
                            tilt=rng.uniform(-0.5, 0.5),
                            parent=parent,
                        )
                    tall = max(tall, size[2] + 0.03)
        z += tall * 0.8
    return z


def pose(rig, who):
    """Legs, arms and back for what the shopper is doing and how they feel about it."""
    lean = 6 + who["goods"] % 5
    for side, sign in (("L", -1), ("R", 1)):
        bend(rig, f"upperleg01.{side}", z=sign * -lean)
    load = who.get("load")
    act = who.get("act")
    if who.get("elder"):
        bend(rig, "spine03", x=16)
        bend(rig, "spine01", x=10)
        bend(rig, "lowerarm01.R", x=35)
    if load in ("half trolley", "full trolley"):
        for side in "LR":
            bend(rig, f"lowerarm01.{side}", x=62)
    if act == "facepalm":
        bend(rig, "upperarm01.L", z=-10, x=70)
        bend(rig, "lowerarm01.L", x=60)
        bend(rig, "head", x=12)
    if act == "cheer":
        bend(rig, "head", x=-8, y=10, z=8)
        for side, sign in (("L", -1), ("R", 1)):
            bend(rig, f"upperarm01.{side}", z=sign * -115)
            bend(rig, f"lowerarm01.{side}", x=-28)
    if act == "reach":  # a child stretching up for something out of reach
        bend(rig, "upperarm01.R", z=-80, x=30)
        bend(rig, "lowerarm01.R", x=20)
        bend(rig, "head", x=-18)
    if who.get("phone"):
        bend(rig, "upperarm01.R", z=12, x=30)
        bend(rig, "lowerarm01.R", x=125)
        bend(rig, "spine03", x=8)
    if who.get("coupons"):
        bend(rig, "upperarm01.L", z=17, x=21)
        bend(rig, "lowerarm01.L", x=58, y=-25)
    if who.get("coins"):
        bend(rig, "head", x=-8, y=20, z=9)
        bend(rig, "upperleg01.R", x=12, z=-1)
        bend(rig, "lowerleg01.R", x=-21)
        bend(rig, "foot.R", x=10)
        for side, sign in (("L", -1), ("R", 1)):
            bend(rig, f"upperarm01.{side}", z=sign * 55, x=12)
            bend(rig, f"lowerarm01.{side}", x=58, z=sign * 22)


def jar(rig):
    """Fit a glass jar to the gap between the shopper's palms."""
    left, right = hand(rig, "L"), hand(rig, "R")
    at = (left + right) / 2 + rig.matrix_world.to_3x3() @ Vector((0, -0.048, 0.04))
    radius = (left - right).length / 2 - 0.012
    # Revolve a cross-section including the inner wall, shoulder and heavy base.
    profile = [
        (0.89, -1.2),
        (0.98, -1.17),
        (1, -1.1),
        (1, 0.81),
        (0.96, 0.92),
        (0.8, 1.03),
        (0.8, 1.19),
        (0.76, 1.19),
        (0.76, 1),
        (0.96, 0.8),
        (0.96, -1.09),
        (0.89, -1.12),
    ]
    segments = 48
    vertices = []
    faces = []
    for row, (r, z) in enumerate(profile):
        for i in range(segments):
            angle = math.tau * i / segments
            vertices.append((r * math.cos(angle), r * math.sin(angle), z))
            if row:
                a = (row - 1) * segments + i
                b = (row - 1) * segments + (i + 1) % segments
                faces.append((a, b, b + segments, a + segments))
    faces.append(tuple(reversed(range(segments))))
    faces.append(tuple(range(len(vertices) - segments, len(vertices))))
    mesh = bpy.data.meshes.new("Change jar")
    mesh.from_pydata(vertices, [], faces)
    for polygon in mesh.polygons:
        polygon.use_smooth = len(polygon.vertices) == 4
    glass = material("glass", (0.94, 0.99, 1.0), rough=0.035)
    shader = glass.node_tree.nodes["Principled BSDF"]
    shader.inputs["Transmission Weight"].default_value = 1.0
    shader.inputs["IOR"].default_value = 1.46
    mesh.materials.append(glass)
    body = bpy.data.objects.new("Jar", mesh)
    bpy.context.collection.objects.link(body)
    body.location = at
    body.scale = (radius,) * 3
    lid = solid("rod", material("lid", (0.65, 0.025, 0.015), rough=0.3))
    lid.parent = body
    lid.scale, lid.location = (0.85, 0.85, 0.18), (0, 0, 1.19)
    metals = []
    for color in ((0.93, 0.55, 0.075), (0.8, 0.8, 0.8), (0.84, 0.32, 0.13)):
        metal = material("coin", color, rough=0.29)
        metal.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.86
        metals.append(metal)
    rng = np.random.default_rng(20)
    for distance, count in ((0, 1), (0.39, 6), (0.76, 12)):
        for i in range(count):
            angle = math.tau * i / count
            height = rng.integers(13, 23)
            for level in range(height):
                coin = solid("rod", metals[rng.integers(3)])
                coin.parent = body
                coin.scale = (0.183, 0.183, 0.055)
                coin.location = (
                    distance * math.cos(angle),
                    distance * math.sin(angle),
                    -1.08 + 0.065 * level,
                )
                if level == height - 1:
                    coin.rotation_euler = (
                        rng.uniform(-0.8, 0.8),
                        rng.uniform(-0.8, 0.8),
                        0,
                    )
                    coin.location.z += 0.08
    return metals[0]


def coupons(top):
    """Unroll a continuous strip of printed offers from the hand and along the floor."""
    colors = ((1, 0.7, 0.06), (1, 1, 0.96), (1, 0.2, 0.12), (0.22, 0.85, 0.54))
    drop = max(1, round(top.z / 0.18))
    length = top.z / drop
    for i in range(drop + 9):
        slip = bpy.data.objects.new("Voucher", None)
        bpy.context.collection.objects.link(slip)
        if i < drop:
            slip.location = (top.x, top.y, top.z - length * (i + 0.5))
            slip.rotation_euler = (math.pi / 2, 0, -math.pi * 0.66)
        else:
            run = length * (i - drop + 0.5)
            slip.location = (top.x - run, top.y + 0.075 * math.sin(3 * run), 0.004)
            slip.rotation_euler.z = -math.pi / 2 - 0.22 * math.cos(3 * run)
        box(
            (-0.086, -length / 2, -0.002),
            (0.086, length / 2, 0),
            colors[i % 4],
            parent=slip,
        )
        words(
            ("50%", "2 for 1", "25%", "FREE")[i % 4],
            (0, 0.022, 0.001),
            0.054,
            (0.03, 0.015, 0.02),
            facing=0,
            parent=slip,
        )
        for bar in range(12):
            u = 0.01 * bar - 0.06
            box(
                (u, -0.056, 0),
                (u + 0.003 + 0.002 * (bar % 3), -0.021, 0.001),
                (0.04, 0.03, 0.04),
                parent=slip,
            )


def props(rig, who, rng):
    """What the shopper carries, placed where the posed hands are."""
    if who.get("phone"):
        at = hand(rig, "R")
        phone = box(
            at - Vector((0.045, 0.008, 0.02)),
            at + Vector((0.045, 0.008, 0.13)),
            (0.01, 0.18, 0.7),
            rough=0.2,
        )
        phone.rotation_euler.z = -math.pi / 2
    if who.get("coupons"):
        coupons(hand(rig, "L"))
    if who.get(
        "coins"
    ):  # a big jar of loose change, and what has been counted out so far
        gold = jar(rig)
        for n in range(40):
            coin = solid("rod", gold)
            coin.scale = (0.014, 0.014, 0.003)
            coin.location = (
                rig.location.x + 0.62 + rng.uniform(0, 0.3),
                rig.location.y + rng.uniform(-0.25, 0.25),
                0.903 + 0.003 * (n % 6),
            )
    if who.get("elder"):
        at = hand(rig, "R")
        rod((at.x, at.y, 0), (at.x, at.y, at.z + 0.06), 0.013, (0.3, 0.16, 0.07))
        rod(
            (at.x - 0.06, at.y, at.z + 0.06),
            (at.x + 0.06, at.y, at.z + 0.06),
            0.016,
            (0.3, 0.16, 0.07),
        )
    if who.get("load") == "basket":
        side = "L" if who.get("elder") or who.get("phone") else "R"
        if who.get("coins"):
            return
        at = hand(rig, side)
        frame = bpy.data.objects.new("basket", None)
        bpy.context.collection.objects.link(frame)
        red = (0.75, 0.06, 0.06)
        box((-0.21, -0.15, -0.44), (0.21, 0.15, -0.43), red, parent=frame)
        for n in range(4):
            z = -0.43 + 0.07 * (n + 1)
            for sy in (-0.15, 0.15):
                rod((-0.21, sy, z), (0.21, sy, z), 0.008, red, parent=frame)
            for sx in (-0.21, 0.21):
                rod((sx, -0.15, z), (sx, 0.15, z), 0.008, red, parent=frame)
        for sx in np.linspace(-0.21, 0.21, 7):
            for sy in (-0.15, 0.15):
                rod((sx, sy, -0.43), (sx, sy, -0.15), 0.005, red, parent=frame)
        for sx in (-0.21, 0.21):
            rod((sx, 0, -0.15), (0, 0, 0), 0.008, (0.1, 0.1, 0.1), parent=frame)
        heap(rng, (-0.19, -0.13, -0.43), (0.19, 0.13, -0.2), 1, parent=frame)
        frame.location = at
        frame.rotation_euler = (0, 0, rig.rotation_euler.z + math.pi / 2)


def trolley(x, y, turn, who, rng):
    """A wire trolley ahead of its shopper, with the goods you can see in it."""
    cart = bpy.data.objects.new("trolley", None)
    bpy.context.collection.objects.link(cart)
    steel = (0.75, 0.77, 0.8)
    w, lo, hi, front, back = 0.27, 0.45, 0.95, 0.95, 0.1
    for z in (lo, hi):
        for sx in (-w, w):
            rod((sx, back, z), (sx, front, z), 0.012, steel, parent=cart)
        for sy in (back, front):
            rod((-w, sy, z), (w, sy, z), 0.012, steel, parent=cart)
    for n in range(15):
        sy = back + (front - back) * n / 14
        for sx in (-w, w):
            rod((sx, sy, lo), (sx, sy, hi), 0.004, steel, parent=cart)
        rod((-w, sy, lo), (w, sy, lo), 0.004, steel, parent=cart)
    for n in range(9):
        sx = -w + 2 * w * n / 8
        for sy in (back, front):
            rod((sx, sy, lo), (sx, sy, hi), 0.004, steel, parent=cart)
    for z in (0.62, 0.78):
        for sx in (-w, w):
            rod((sx, back, z), (sx, front, z), 0.004, steel, parent=cart)
    rod(
        (-w, back - 0.05, hi + 0.05),
        (w, back - 0.05, hi + 0.05),
        0.016,
        (0.8, 0.1, 0.1),
        parent=cart,
    )
    for sx in (-w, w):
        rod((sx, back, lo), (sx, back, 0.12), 0.012, steel, parent=cart)
        rod((sx, front, lo), (sx, front, 0.12), 0.012, steel, parent=cart)
        rod((sx, back, 0.14), (sx, front, 0.14), 0.012, steel, parent=cart)
        for sy in (back, front):
            rod(
                (sx - 0.02, sy, 0.06),
                (sx + 0.02, sy, 0.06),
                0.06,
                (0.05, 0.05, 0.05),
                parent=cart,
            )
    full = who["load"] == "full trolley"
    riding = who.get("child")
    top = heap(
        rng,
        (-w + 0.02, back + 0.03, lo),
        (w - 0.02, front - (0.33 if riding else 0.03), hi),
        4 if full else 1,
        parent=cart,
    )
    if full:  # the pile is crowned with packs of toilet roll
        for n in range(2):
            put(
                "rolls",
                (rng.uniform(-0.03, 0.03), 0.32 if riding else 0.6, top + 0.31 * n),
                turn=rng.uniform(-0.3, 0.3),
                parent=cart,
            )
    cart.location = (x, y, 0)
    cart.rotation_euler = (0, 0, turn)
    return cart


def stand(rig, x, y, turn, z=0.0):
    rig.location = (x, y, z)
    rig.rotation_euler = (0, 0, turn + math.pi)  # figures are built facing -y


def textured(name, repeat):
    """A photographed surface; `repeat` is how many tiles of it cross the object each way."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    coords = tree.nodes.new("ShaderNodeTexCoord")
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (*repeat, 1)
    tree.links.new(coords.outputs["Object"], mapping.inputs["Vector"])
    for kind, socket in (
        ("Diffuse", "Base Color"),
        ("Rough", "Roughness"),
        ("nor_gl", "Normal"),
    ):
        image = tree.nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(str(TEXTURES / f"{name}_{kind}.jpg"))
        tree.links.new(mapping.outputs["Vector"], image.inputs["Vector"])
        if kind == "Diffuse":
            tree.links.new(image.outputs["Color"], shader.inputs[socket])
            continue
        image.image.colorspace_settings.name = "Non-Color"
        if kind == "Rough":
            tree.links.new(image.outputs["Color"], shader.inputs[socket])
        else:
            bump = tree.nodes.new("ShaderNodeNormalMap")
            tree.links.new(image.outputs["Color"], bump.inputs["Color"])
            tree.links.new(bump.outputs["Normal"], shader.inputs[socket])
    return mat


def gondola(x, y, rng, flip=False):
    """A 1.2 m bay of shelving, stocked on the side facing the tills."""
    if flip:  # build it facing the other way, around its own middle
        before = set(bpy.data.objects)
        gondola(-x - 1.2, -y - 0.5, rng)
        pivot = bpy.data.objects.new("bay", None)
        bpy.context.collection.objects.link(pivot)
        for thing in set(bpy.data.objects) - before:
            if thing is not pivot:
                thing.parent = pivot
        pivot.rotation_euler = (0, 0, math.pi)
        return
    white = (0.86, 0.87, 0.88)
    box((x, y, 0), (x + 1.2, y + 0.5, 0.15), (0.2, 0.2, 0.22))
    box((x, y + 0.46, 0), (x + 1.2, y + 0.5, 2.0), white)
    for level in range(5):
        z = 0.15 + 0.37 * level
        box((x, y, z), (x + 1.2, y + 0.46, z + 0.025), white)
        box((x, y - 0.005, z - 0.02), (x + 1.2, y, z + 0.025), (0.95, 0.8, 0.1))
        pool = BIG if level < 4 else SMALL + BIG[:3]
        name = pool[rng.integers(len(pool))]
        size = SHELF[name][1]
        if size[2] > 0.33:
            name, size = "long_life_food_beans", SHELF["long_life_food_beans"][1]
        step = max(size[0], 0.07) + 0.015
        for n in range(int(1.16 / step)):
            for deep in range(2):
                put(
                    name,
                    (x + 0.03 + step * (n + 0.5), y + 0.1 + 0.2 * deep, z + 0.025),
                    turn=math.pi + rng.uniform(-0.05, 0.05),
                )


def shop(state):
    stock()
    lanes = state["lanes"]
    wide = PITCH * len(lanes)
    floor = box((-8, -8, -0.1), (wide + 8, 26, 0), (1, 1, 1))
    floor.data = floor.data.copy()
    floor.data.materials[0] = textured("floor_tiles_06", ((wide + 16) / 2, 17))
    cream, trim = (0.93, 0.9, 0.82), (0.1, 0.42, 0.25)
    box((-8, 26, 0), (wide + 8, 26.2, 5), cream)
    box((-8, -8.2, 0), (wide + 8, -8, 5), cream)
    box((-8, -7.98, 3.2), (wide + 8, -8, 3.9), trim)
    box((-8.2, -8, 0), (-8, 26, 5), cream)
    box((wide + 8, -8, 0), (wide + 8.2, 26, 5), cream)
    box((-8, 25.98, 3.2), (wide + 8, 26, 3.9), trim)
    box((wide + 7.98, -8, 3.2), (wide + 8, 26, 3.9), trim)
    box((-8, -8, 4.6), (wide + 8, 26, 4.7), (0.95, 0.95, 0.93))
    for gx in np.arange(-4, wide + 6, 4.0):
        for gy in np.arange(-4, 24, 4.5):
            bpy.ops.object.light_add(type="AREA", location=(gx, gy, 4.55))
            lamp = bpy.context.object.data
            lamp.energy, lamp.size, lamp.size_y, lamp.shape = 75, 2.4, 0.5, "RECTANGLE"
            lamp.color = (1.0, 0.96, 0.9)
            box(
                (gx - 1.2, gy - 0.25, 4.56),
                (gx + 1.2, gy + 0.25, 4.6),
                (1, 1, 1),
                emit=2,
            )
    world = bpy.data.worlds.new("shop")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.1
    bpy.context.scene.world = world
    for i, lane in enumerate(lanes):
        x = PITCH * i
        # the till: belt, bagging end and register, to the right of the queue
        box((x + 0.45, HEAD - 2.2, 0), (x + 1.05, HEAD + 1.6, 0.86), (0.82, 0.83, 0.85))
        box((x + 0.44, HEAD - 2.21, 0.3), (x + 1.06, HEAD + 1.61, 0.42), trim)
        box(
            (x + 0.47, HEAD - 2.1, 0.86),
            (x + 1.03, HEAD + 0.1, 0.9),
            (0.04, 0.04, 0.045),
            rough=0.5,
        )
        box(
            (x + 0.45, HEAD + 0.1, 0.86),
            (x + 1.05, HEAD + 1.6, 0.9),
            (0.6, 0.62, 0.65),
            rough=0.25,
        )
        put(
            "CashRegister_01_body",
            (x + 1.0, HEAD + 1.0, 0.9),
            turn=-math.pi / 2,
            scale=0.8,
        )
        rod(
            (x + 0.75, HEAD + 1.5, 0.9),
            (x + 0.75, HEAD + 1.5, 3.0),
            0.03,
            (0.3, 0.3, 0.3),
        )
        box((x - 0.5, HEAD + 1.45, 2.75), (x + 1.3, HEAD + 1.5, 3.6), trim)
        title, small = lane["sign"]
        words(str(i + 1), (x - 0.2, HEAD + 1.44, 3.18), 0.7, (1, 1, 1))
        words(title, (x + 0.62, HEAD + 1.44, 3.38 if small else 3.18), 0.21, (1, 1, 1))
        if small:
            box(
                (x + 0.0, HEAD + 1.43, 2.82),
                (x + 1.25, HEAD + 1.45, 3.14),
                (1, 0.93, 0.7),
            )
            words(small, (x + 0.62, HEAD + 1.42, 2.98), 0.15, (0.05, 0.05, 0.05))
        if lane.get("trainee"):
            box(
                (x - 0.3, HEAD + 1.43, 2.3),
                (x + 1.1, HEAD + 1.47, 2.7),
                (1, 0.82, 0.05),
            )
            words(
                "TRAINEE ON TILL", (x + 0.4, HEAD + 1.42, 2.5), 0.15, (0.05, 0.05, 0.05)
            )
        box(
            (x + 0.65, HEAD + 1.4, 3.65),
            (x + 0.85, HEAD + 1.5, 3.85),
            (0.1, 0.9, 0.3),
            emit=3,
        )
        asleep = lane.get("asleep")
        if lane["kind"] == "closed":
            continue
        if lane["kind"] == "self":
            # A touchscreen faces the customer instead of a staffed till.
            box((x + 0.68, HEAD - 0.1, 0.9), (x + 0.75, HEAD, 1.3), (0.05, 0.06, 0.08))
            box(
                (x + 0.64, HEAD - 0.29, 1.15),
                (x + 0.78, HEAD + 0.18, 1.52),
                (0.04, 0.04, 0.05),
            )
            box(
                (x + 0.63, HEAD - 0.26, 1.18),
                (x + 0.64, HEAD + 0.15, 1.49),
                (0.08, 0.5, 0.7),
            )
        else:
            staff = person(
                dict(lane["cashier"], mood="asleep" if asleep else "calm"), staff=True
            )
            stand(staff, x + 1.5, HEAD + 0.2, math.radians(100))
        if asleep:
            staff.location.x -= 0.19
            staff.location.z -= 0.18
            for bone, lean in (
                ("spine05", 18),
                ("spine03", 25),
                ("spine01", 25),
                ("neck01", 20),
            ):
                bend(staff, bone, x=lean)
            for side, sign in (("L", -1), ("R", 1)):
                bend(staff, f"upperarm01.{side}", x=24, z=sign * 42)
                bend(staff, f"lowerarm01.{side}", x=82, z=sign * 23)
            for n, size in enumerate((0.25, 0.36, 0.5)):
                letter = words(
                    "Z",
                    (x + 1.08 + 0.12 * n, HEAD + 0.08 * n, 1.43 + 0.32 * n),
                    size,
                    (0.02, 0.12, 0.95),
                )
                letter.rotation_euler = (math.pi / 2, 0.3, math.radians(215))
                letter.data.extrude = 0.02
        elif lane["kind"] != "self":
            bend(staff, "lowerarm01.R", x=70)
        if lane.get("bagger"):
            helper = person(lane["bagger_look"], staff=True)
            stand(helper, x + 1.36, HEAD + 0.92, math.radians(100))
            for side in "LR":
                bend(helper, f"lowerarm01.{side}", x=75)
            put("plastic_crate_01", (x + 0.75, HEAD + 1.15, 0.9))
        for place, who in enumerate(lane["queue"]):
            y = HEAD - 0.7 - GAP * place + (0.29 if who.get("coins") else 0)
            rng = np.random.default_rng(who["goods"])
            if place == 0:  # the shopper being served has goods on the belt
                heap(
                    rng,
                    (x + 0.5, HEAD - 2.0, 0.9),
                    (x + 1.0, HEAD - 1.1, 1.1),
                    1,
                    tidy=True,
                )
            ahead = lane["queue"][place - 1] if place else {}
            slow = asleep or any(ahead.get(k) for k in ("coins", "coupons", "elder"))
            busy = any(who.get(k) for k in ("coins", "coupons", "phone", "elder"))
            who = dict(who)
            who["mood"] = (
                "sheepish"
                if who.get("coins")
                else "cross"
                if who.get("coupons")
                else "happy"
                if who.get("phone")
                else "calm"
                if busy
                else ("fed up", "shocked")[who["goods"] % 2]
                if slow
                else ("calm", "happy")[who["goods"] % 2]
            )
            if slow and not busy and who["load"] == "basket":
                who["act"] = "facepalm"
            rig = person(who)
            turn = math.radians(who["turn"])
            pushing = who["load"] != "basket"
            stand(rig, x, y, 0 if pushing else turn)
            pose(rig, who)
            props(rig, who, rng)
            if pushing:
                trolley(x, y + 0.28, 0, who, rng)
                bend(rig, "neck01", z=who["turn"] * 0.5)
                if who.get("coupons"):
                    bend(rig, "head", x=-3, y=32, z=-12)
                elif who.get("child") and not busy:
                    bend(rig, "head", x=12, y=32, z=5)
                    bend(rig, "upperarm01.L", x=-5, z=-34)
                    bend(rig, "lowerarm01.L", x=40)
                elif not busy:
                    bend(rig, "head", x=-8, y=44, z=0)
            if who.get("child"):
                kid = person(
                    dict(who["child_look"], mood="thrilled" if pushing else "happy")
                )
                kid_who = {
                    "goods": who["goods"],
                    "act": "cheer" if pushing else "reach",
                }
                if pushing:  # riding in the trolley, arms in the air
                    stand(kid, x - 0.08, y + 1.06, math.radians(43), z=0.46)
                    pose(kid, kid_who)
                else:
                    stand(
                        kid, x - 0.55, y + 0.1, math.radians(who["child_look"]["turn"])
                    )
                    pose(kid, kid_who)

    # MPFB updates the scene repeatedly. Add the thousands of shelf items last.
    rng = np.random.default_rng(7)
    for row in range(3):  # aisles of shelving beyond the tills
        y = HEAD + 5.5 + 3.0 * row
        for n in range(int((wide + 10) / 1.2)):
            if n % 6 != 5:
                gondola(-5 + 1.2 * n, y, rng)
                if row < 2:
                    gondola(-5 + 1.2 * n, HEAD - 9.5 - 3.0 * row, rng, flip=True)


def view(state, at, path):
    x = PITCH * at  # stand beside the till, looking back down the queue at the faces
    bpy.ops.object.camera_add(location=(x - 2.64, HEAD + 0.46, 1.85))
    eye = bpy.context.object
    aim = Vector((x + 0.17, HEAD - 1.28, 1.12)) - eye.location
    eye.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()
    eye.data.lens = 21
    eye.data.dof.use_dof = True
    eye.data.dof.focus_distance = (Vector((x, HEAD - 0.8, 1.3)) - eye.location).length
    eye.data.dof.aperture_fstop = 1.4
    scene = bpy.context.scene
    scene.camera = eye
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("VIEW", at, round(time.time() - START), flush=True)
    bpy.data.objects.remove(eye)


START = time.time()


def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    shops = json.loads(Path(args[0]).read_text())
    out = Path(args[1])
    wanted = [int(a) for a in args[2:]] or range(len(shops))
    # GROCERY_JOINED=1 renders one lane (GROCERY_VIEWS) after its `joiner` has arrived.
    mark = "j" if os.environ.get("GROCERY_JOINED") else ""
    for number in wanted:
        state = shops[number]
        if mark:
            (at,) = (int(s) for s in os.environ["GROCERY_VIEWS"].split(","))
            lane = state["lanes"][at]
            lane["queue"] = [*lane["queue"], lane["joiner"]]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.use_persistent_data = True
        scene.render.engine = "CYCLES"
        scene.cycles.samples = int(os.environ.get("GROCERY_SAMPLES", str(SAMPLES)))
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 9
        scene.cycles.transmission_bounces = 8
        card = os.environ.get(
            "GROCERY_GPU"
        )  # OPTIX or CUDA; leave unset to render on the CPU
        if card:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = card
            prefs.get_devices()
            for device in prefs.devices:
                device.use = device.type == card
            scene.cycles.device = "GPU"
        scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
        scene.render.resolution_percentage = int(os.environ.get("GROCERY_SCALE", "100"))
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.quality = 96
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = -0.22
        SHELF.clear()
        shop(state)
        seen = {}
        for image in list(
            bpy.data.images
        ):  # every figure loads its own copy of a texture
            first = seen.setdefault(image.filepath, image)
            if first is not image:
                image.user_remap(first)
                bpy.data.images.remove(image)
        scene.render.use_simplify = True
        scene.cycles.texture_limit_render = "1024"
        print(
            "BUILT",
            len(bpy.data.objects),
            "objects",
            len(bpy.data.images),
            "images",
            flush=True,
        )
        if os.environ.get("GROCERY_KEEP"):
            bpy.ops.wm.save_as_mainfile(filepath=os.environ["GROCERY_KEEP"])
        spots = os.environ.get("GROCERY_VIEWS")
        for at in (
            [int(s) for s in spots.split(",")]
            if spots
            else state.get("views", range(len(state["lanes"])))
        ):
            view(state, at, out / f"{number:02d}-{at}{mark}.jpg")


if __name__ == "__main__":
    main()
