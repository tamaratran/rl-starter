"""Render Concert's seed-zero hall for the page with Blender Cycles.

Run with the bpy wheel in the directory of libraries produced by cast.py.
Pass stage or crowd, image width, and samples. See concert_web.py for the live scene.
"""
from functools import lru_cache
from math import cos, pi, sin, radians
from pathlib import Path
import random
import sys
from unittest.mock import patch

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from worlds.concert3d import Concert3D, HALL, scene

WIDE, DEEP = HALL
EDGE = DEEP - scene.STAGE
METAL = "#727180"
BLACK = "#111019"
WHITE = "#ffeddb"
GOLD = "#e6b561"
BAND = [0, 3, 1, 2]


def color(hexcode):
    return tuple((v / 255) ** 2.2 for v in bytes.fromhex(hexcode[1:]))


@lru_cache(None)
def surface(paint, glow=0, metal=0):
    mat = bpy.data.materials.new(paint)
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    rgb = (*color(paint), 1)
    shader.inputs["Base Color"].default_value = rgb
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = 0.28 if metal else 0.52
    if glow:
        shader.inputs["Base Color"].default_value = (0, 0, 0, 1)
        shader.inputs["Specular IOR Level"].default_value = 0
        shader.inputs["Emission Color"].default_value = rgb
        shader.inputs["Emission Strength"].default_value = glow
        mat.cycles.emission_sampling = "NONE"
    return mat


@lru_cache(None)
def shape(kind, material):
    mesh = bpy.data.meshes.new(kind)
    model = bmesh.new()
    if kind == "box":
        bmesh.ops.create_cube(model, size=1)
    elif kind == "ball":
        bmesh.ops.create_uvsphere(model, u_segments=24, v_segments=14, radius=1)
    else:
        bmesh.ops.create_cone(model, cap_ends=True, segments=24, radius1=1, radius2=1, depth=1)
    model.to_mesh(mesh)
    model.free()
    for face in mesh.polygons:
        face.use_smooth = kind == "ball" or (kind == "rod" and len(face.vertices) == 4)
    mesh.materials.append(material)
    return mesh


def place(mesh, transform):
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = transform
    return obj


def solid(kind, center, scale, paint, glow=0, metal=0, transform=Matrix.Identity(4), rotation=None):
    mesh = shape(kind, surface(paint, glow, metal))
    return place(mesh, transform @ Matrix.LocRotScale(Vector(center), rotation, Vector(scale)))


def box(center, scale, paint, **look):
    return solid("box", center, scale, paint, **look)


def ball(center, scale, paint, **look):
    return solid("ball", center, scale, paint, **look)


def rod(start, end, radius, paint, **look):
    delta = Vector(end) - Vector(start)
    return solid("rod", Vector(start) + delta / 2, (radius, radius, delta.length), paint,
                 rotation=delta.to_track_quat("Z", "Y"), **look)


def light(kind, start, target, paint, power, size):
    lamp = bpy.data.lights.new(kind, kind)
    lamp.energy = power
    lamp.color = color(paint)
    if kind == "AREA":
        lamp.shape = "DISK"
        lamp.size = size
    if kind == "SPOT":
        lamp.spot_size = radians(size)
        lamp.spot_blend = 0.38
        lamp.shadow_soft_size = 0.04
    return place(lamp, Matrix.LocRotScale(start, (Vector(target) - Vector(start)).to_track_quat("-Z", "Y"), None))


def tint(mesh):
    """Keep the fabric detail but let each instance pick its own colour."""
    mat = mesh.materials[0]
    if mat.get("tinted"):
        return
    mat["tinted"] = True
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    base = shader.inputs["Base Color"]
    if not base.links:
        return
    info = tree.nodes.new("ShaderNodeObjectInfo")
    luminance = tree.nodes.new("ShaderNodeRGBToBW")
    tree.links.new(base.links[0].from_socket, luminance.inputs[0])
    multiply = tree.nodes.new("ShaderNodeVectorMath")
    multiply.operation = "SCALE"
    tree.links.new(info.outputs["Color"], multiply.inputs[0])
    bright = tree.nodes.new("ShaderNodeMath")
    bright.operation = "MULTIPLY_ADD"
    bright.inputs[1].default_value = 1.7
    bright.inputs[2].default_value = 0.17
    tree.links.new(luminance.outputs[0], bright.inputs[0])
    tree.links.new(bright.outputs[0], multiply.inputs["Scale"])
    tree.links.new(multiply.outputs[0], base)


def cast():
    actors = {}
    for index in range(12):
        with bpy.data.libraries.load(str(Path(f"actor-{index}.blend").resolve())) as (src, dst):
            dst.collections = src.collections
        for group in dst.collections:
            actors[group.name] = group
            for obj in group.objects:
                if obj["part"] in ("top", "hair"):
                    tint(obj.data)
    return actors


def hat(kind, paint, at, transform):
    x, y, z = at
    cap = kind == "cap"
    crown = 0.085 if cap else 0.112
    ball((x, y, z - 0.027), (0.099, 0.123, crown), paint, transform=transform)
    if cap:
        ball((x, y - 0.126, z - 0.045), (0.106, 0.1, 0.012), paint, transform=transform)
        ball((x, y, z + 0.058), (0.012, 0.012, 0.008), paint, transform=transform)
    else:
        solid("rod", (x, y, z - 0.04), (0.105, 0.129, 0.048), paint, transform=transform)
        box((x, y + 0.129, z - 0.04), (0.036, 0.004, 0.021), "#e5dcca", transform=transform)


def phone(hand, transform):
    frame = transform @ Matrix.Translation(Vector(hand) + Vector((0.022, -0.015, 0.034)))
    box((0, 0, 0), (0.084, 0.015, 0.163), BLACK, transform=frame)
    box((0, 0.008, 0), (0.076, 0.002, 0.146), "#293358", glow=1.1, transform=frame)
    for j, stripe in enumerate(scene.SCREEN):
        box((0, 0.010, j * 0.01 - 0.012), (0.071, 0.002, 0.01), stripe, glow=2, transform=frame)
    for x in (-0.024, 0, 0.025):
        ball((x, 0.012, -0.009), (0.006, 0.002, 0.014), BLACK, transform=frame)
    ball((0, 0.011, -0.05), (0.009, 0.002, 0.009), "#ef3d30", glow=3, transform=frame)
    ball((-0.023, -0.009, 0.06), (0.011, 0.004, 0.011), "#302e39", metal=0.6, transform=frame)


def guitar(transform, paint):
    frame = transform @ Matrix.Translation((0, -0.138, 0.879)) @ Matrix.Rotation(-0.61, 4, "Y")
    for x, radius in ((-0.12, 0.2), (0.07, 0.15)):
        ball((x, 0, 0), (radius, 0.055, radius), paint, metal=0.25, transform=frame)
    box((0.41, 0, 0), (0.85, 0.054, 0.069), "#72412a", transform=frame)
    box((0.85, 0, 0), (0.16, 0.055, 0.10), paint, transform=frame)
    for x in (0.8, 0.85, 0.9):
        for sign in (-1, 1):
            rod((x, 0, 0), (x, 0, sign * 0.069), 0.009, METAL, metal=0.8, transform=frame)
            ball((x, 0, sign * 0.069), (0.017, 0.01, 0.009), WHITE, transform=frame)
    for j in range(15):
        box((0.19 + j * 0.038, -0.029, 0), (0.004, 0.008, 0.07), METAL, metal=0.8, transform=frame)
    for x in (-0.12, 0, 0.09):
        box((x, -0.056, 0), (0.038, 0.02, 0.105), BLACK, transform=frame)
    for k in range(-2, 3):
        rod((-0.14, -0.065, k * 0.009), (0.88, -0.036, k * 0.009), 0.0015, WHITE, transform=frame)
    rod((-0.14, -0.14, 0.85), (-0.11, -0.055, 1.22), 0.019, BLACK, transform=transform)


def people(env, web=False):
    actors = cast()
    rng = random.Random(77)
    band_count = 0
    crowd_count = 0

    def figure(draw, camera, at, who, base=0, facing=None):
        nonlocal band_count, crowd_count
        if base:
            index = BAND[band_count]
            pose = ("guitar", "sing", "drums", "guitar")[band_count]
            angle = (0.29, -0.07, -0.42, -0.28)[band_count]
            band_count += 1
        else:
            crowd_count += 1
            long = who["style"] in ("tail", "bun", "long")
            index = rng.randrange(6) * 2 + int(not long)
            pose = "hands" if who["pose"] == "clap" else who["pose"]
            angle = pi + 0.52 * np.arctan2(at[0] - 12, DEEP - at[1]) + rng.uniform(-0.24, 0.24)
        group = actors[f"{index}-{pose}"]
        scale = who["height"] / group["height"]
        transform = Matrix.LocRotScale((*at, base), Matrix.Rotation(angle, 3, "Z"), (scale,) * 3)
        if web and not base:
            root = bpy.data.objects.new("Fan", None)
            bpy.context.scene.collection.objects.link(root)
            root.matrix_world = transform
            root["fan"] = True
            first = len(bpy.context.scene.collection.objects)
            transform = Matrix.Identity(4)
        for part in group.objects:
            obj = place(part.data, transform)
            if web:
                obj["part"] = part["part"]
            if part["part"] in ("top", "hair"):
                obj.color = (*color(who[part["part"]]), 1)
                if web:
                    obj["tint"] = who[part["part"]]
        if who["hat"] != "none":
            hat(who["hat"], who["hat_color"], group["head"], transform)
        if pose == "phone":
            phone(group["hand"], transform)
        if pose in ("phone", "hands", "fist"):
            for side in ("R", "L") if pose == "hands" else ("R",):
                wrist = Vector(group["wrist" + side])
                axis = Vector(group["palm" + side]) - wrist
                rod(wrist - axis * 0.55, wrist, 0.032, "#31e7ba" if index % 2 else "#ff8a3d",
                    glow=0.8, transform=transform)
        if pose == "drums":
            for hand, offset in (("hand", (-0.18, -0.24, 0.26)), ("left", (0.13, -0.26, -0.16))):
                start = Vector(group[hand])
                rod(start - Vector(offset) * 0.25, start + Vector(offset), 0.009, GOLD, transform=transform)
        if pose == "guitar":
            guitar(transform, GOLD if index == BAND[0] else WHITE)
        if pose == "sing":
            hand = Vector(group["hand"])
            grille = hand + Vector((0.027, 0.083, 0.029))
            rod(hand - Vector((0.047, 0.16, 0.078)), grille, 0.018, BLACK, transform=transform)
            ball(grille, (0.034,) * 3, METAL, metal=0.7, transform=transform)
        if web and not base:
            for obj in list(bpy.context.scene.collection.objects)[first:]:
                obj.parent = root

    # From beyond the back wall all 330 people pass the environment's camera test.
    with patch.object(scene, "person", figure):
        scene.draw(env.state() | {"spot": np.array([WIDE / 2, -100.0]), "heading": 0.0})
    assert band_count == 4
    assert crowd_count == len(env.people["spot"]) == 330


def hall():
    box((12, 10, -0.06), (24, 20, 0.12), "#332d3a", metal=0.32)
    box((12, 10, 7.06), (24, 20, 0.12), BLACK)
    for y in (-0.05, 20.05):
        box((12, y, 3.5), (24, 0.1, 7), "#171421")
    for x in (0, WIDE):
        box((x, 10, 3.5), (0.1, 20, 7), "#2c263b")
        box((x, 10, 2.9), (0.28, 20, 0.12), METAL, metal=0.75)
        for y in range(2, 20, 3):
            box((x, y, 3.5), (0.45, 0.32, 7), "#181520")
        for y in range(3, 20, 6):
            box((x, y, 1.1), (0.3, 1.2, 2.2), BLACK)
            box((x, y, 2.5), (0.32, 0.55, 0.23), "#32eb9a", glow=4)
            box((x, y + 2.9, 3.4), (0.35, 0.21, 0.43), "#ffae53", glow=8)
    for y in range(2, 20, 4):
        box((12, y, 6.88), (24, 0.3, 0.24), "#302939")
        for x in range(3, 24, 6):
            box((x, y, 6.75), (0.6, 0.25, 0.05), "#9892ff", glow=3)
    box((12, 0.12, 2.5), (0.8, 0.06, 0.25), "#32eb9a", glow=3)
    for x in range(24):
        box((x + 0.5, 0.1, 4.45), (0.74, 0.16, 3.2), "#262239")
        box((x + 0.5, 0.2, 4.05), (0.052, 0.04, 1.45 + 0.65 * sin(x)), "#be72ff", glow=3.5)
    for x in range(2, 23, 4):
        light("AREA", (x, 0.7, 3.6), (x, 5, 1.6), "#8f51fc", 125, 2)
    # Bar and merchandise on opposite sides of the hall.
    box((0.17, 7.5, 0.55), (0.34, 2.2, 1.1), BLACK)
    box((0.17, 7.5, 1.1), (0.37, 2.2, 0.06), GOLD)
    for z in (1.25, 1.6, 1.95):
        box((0.13, 7.5, z), (0.21, 2, 0.034), "#f6b567", glow=2)
        for j in range(11):
            y = 6.6 + j * 0.18
            paint = ("#7fd0a0", GOLD, "#d9655a", "#9fc2e8")[j % 4]
            rod((0.15, y, z), (0.15, y, z + 0.22), 0.04, paint)
            rod((0.15, y, z + 0.22), (0.15, y, z + 0.29), 0.019, paint)
    box((0.13, 7.5, 2.55), (0.15, 1.2, 0.24), "#fa51b1", glow=3)
    for j, paint in enumerate((WHITE, BLACK, "#6a5a8a")):
        box((23.85, 6.85 + j * 0.7, 2.9), (0.055, 0.44, 0.65), paint)
        box((23.85, 6.85 + j * 0.7, 3.12), (0.055, 0.65, 0.21), paint)
    box((15.5, 0.2, 0.65), (3, 0.4, 1.3), BLACK)
    for k in range(12):
        box((14.2 + k * 0.22, 0.3, 1.32), (0.08, 0.16, 0.03), scene.SCREEN[k % 5], glow=2)


def stage():
    box((12, 19.25, 0.65), (24, 1.5, 1.3), "#16141d")
    box((12, 18.48, 1.25), (24, 0.05, 0.045), "#ffad78", glow=4)
    for row, paint in enumerate(scene.SCREEN):
        box((12, 19.97, 2.6 + row * 0.8), (14, 0.05, 0.798), paint, glow=1.8)
    for x in np.arange(5, 19, 0.25):
        box((x, 19.94, 4.2), (0.006, 0.006, 4), BLACK)
    for z in np.arange(2.2, 6.2, 0.125):
        box((12, 19.94, z), (14, 0.006, 0.007), BLACK)
    for radius in (0.5, 1.05, 1.6):
        ring = [(12 + radius * 1.5 * cos(a), 19.9, 4.2 + radius * sin(a)) for a in np.linspace(0, 2 * pi, 85)]
        for p, q in zip(ring, ring[1:]):
            rod(p, q, 0.036, "#ffd9f0", glow=5)
    for x in (1.1, 22.9):
        for z in (1.85, 2.85):
            box((x, 19, z), (1.4, 0.9, 0.985), "#211f2a")
            rod((x, 18.55, z), (x, 18.51, z), 0.39, BLACK)
            ball((x, 18.52, z), (0.2, 0.06, 0.2), "#34323c")
    for x in (2.25, 21.75):
        box((x, 19.96, 4), (2.5, 0.06, 2.8), "#7d6cf0", glow=1.5)
        box((x, 19.91, 3.15), (1.3, 0.04, 1.1), "#2c2456")
        ball((x, 19.91, 4.2), (0.42, 0.04, 0.55), "#2c2456")
    for x in (3.8, 20.2):
        for z in np.arange(4.15, 6.3, 0.38):
            box((x, 18.25, z), (0.81, 0.5, 0.358), BLACK)
            box((x, 17.98, z), (0.72, 0.05, 0.29), "#2a2832", metal=0.5)
            box((x, 17.95, z - 0.09), (0.082, 0.01, 0.035), GOLD)
    for x in (7.05, 9.45, 15.05, 17.45):
        box((x, 19.7, 1.8), (0.90, 0.4, 1), BLACK)
        box((x, 19.49, 1.74), (0.8, 0.03, 0.74), "#44414c", metal=0.45)
        box((x, 19.49, 2.2), (0.84, 0.03, 0.11), GOLD, metal=0.8)
        for offset in range(8):
            ball((x - 0.33 + offset * 0.08, 19.46, 2.2), (0.022,) * 3, BLACK)
        ball((x + 0.35, 19.46, 2.2), (0.02,) * 3, "#ff5020", glow=6)
    for x in (7.55, 10.55, 14.15, 17.15):
        box((x, 18.74, 1.48), (0.70, 0.36, 0.285), BLACK, rotation=Matrix.Rotation(0.37, 3, "X"))
        box((x, 18.51, 1.5), (0.12, 0.02, 0.03), METAL, metal=0.65)
    box((12, 19.60, 1.475), (2.8, 0.72, 0.35), BLACK)
    rod((13.23, 19.12, 2.02), (13.23, 19.42, 2.02), 0.36, METAL, metal=0.65)
    rod((13.23, 19.1, 2.02), (13.23, 19.12, 2.02), 0.33, BLACK)
    for x in (12.72, 13.08, 13.94):
        rod((x, 19.36, 1.65), (x, 19.36, 2.95), 0.014, METAL, metal=0.85)
        if x != 13.08:
            ball((x, 19.36, 2.83), (0.29, 0.29, 0.025), GOLD, metal=0.8)
        rod((x, 19.36, 2.14), (x, 19.36, 2.32), 0.2, "#932d2a", metal=0.33)
        for z in (2.14, 2.32):
            rod((x, 19.36, z), (x, 19.36, z + 0.02), 0.205, METAL, metal=0.8)
    for z in (0.45, 1.07):
        rod((0, 18.46, z), (24, 18.46, z), 0.042, METAL, metal=0.78)
    for x in np.arange(0, 24, 0.5):
        rod((x, 18.46, 0), (x, 18.46, 1.07), 0.027, METAL, metal=0.8)


def rigging():
    for z in (6.52, 6.9):
        for y in (18.25, 18.7):
            rod((0, y, z), (24, y, z), 0.043, METAL, metal=0.8)
    for i in range(60):
        for y in (18.25, 18.7):
            rod((0.4 * i, y, 6.52 + 0.38 * (i % 2)), (0.4 * i + 0.4, y, 6.9 - 0.38 * (i % 2)), 0.021, METAL, metal=0.8)
    for start, target, rgb in scene.lamps(0, HALL):
        paint = "#%02x%02x%02x" % tuple(rgb)
        lamp = Vector(start)
        front = lamp + (Vector((*target, 0)) - lamp).normalized() * 0.34
        rod(lamp, front, 0.23, BLACK)
        ball(front, (0.19,) * 3, paint, glow=22)
        light("SPOT", front + (front - lamp) * 0.6, (*target, 0), paint, 4500, 23)
    for x in np.arange(1.25, 24, 1.5):
        for dx in (-0.12, 0.12):
            for z in (6.58, 6.82):
                ball((x + dx, 18.17, z), (0.085,) * 3, "#ffc993", glow=12)
    for x in (5.25, 6.1, 9.85, 14.15, 17.9, 18.75):
        box((x, 19.27, 1.47), (0.36, 0.46, 0.32), BLACK)
        paint = "#6cefff" if x < 12 else "#ff5084"
        ball((x, 19.23, 1.74), (0.16,) * 3, paint, glow=14)
        light("SPOT", (x, 19.14, 1.91), (24 - x, 14, 7), paint, 2600, 11)
    for x in (8, 11.45, 13.5, 15.55):
        light("AREA", (x - 1, 16.15, 4.7), (x, 19, 2.7), "#ffddbd", 280, 1.7)
        light("AREA", (x, 19.74, 3.85), (x, 17, 2.35), "#fa489d", 215, 1.25)
    for y in (4, 10, 16):
        light("AREA", (8, y, 5.8), (12, y, 1.7), "#518cff", 720, 3)
        light("AREA", (16, y, 5.8), (12, y, 1.7), "#ff3779", 650, 3)
        light("AREA", (12, y + 1.7, 4.5), (12, y, 1.5), "#ffe0c5", 270, 2.7)


def render(view, width, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    room = bpy.context.scene
    room.world = bpy.data.worlds.new("Night")
    room.world.color = (0.007, 0.004, 0.02)
    room.render.engine = "CYCLES"
    room.cycles.samples = samples
    room.cycles.use_denoising = True
    room.cycles.max_bounces = 2
    room.cycles.transparent_max_bounces = 12
    room.cycles.sample_clamp_indirect = 3
    room.render.resolution_x = width
    room.render.resolution_y = width * 9 // 16
    room.render.resolution_percentage = 100
    room.view_settings.look = "AgX - Medium High Contrast"
    room.view_settings.exposure = -1
    room.render.use_simplify = True
    room.cycles.texture_limit_render = "1024"
    env = Concert3D()
    env.reset(seed=0)
    people(env)
    hall()
    stage()
    rigging()
    fog = box((12, 10, 3.5), (24, 20, 7), "#010101")
    nodes = fog.data.materials[0].node_tree
    nodes.nodes.remove(nodes.nodes["Principled BSDF"])
    scatter = nodes.nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Density"].default_value = 0.011
    scatter.inputs["Anisotropy"].default_value = 0.44
    nodes.links.new(scatter.outputs[0], nodes.nodes["Material Output"].inputs["Volume"])
    start, end, lens = {
        "stage": ((13.7, 10.69, 1.94), (12.15, 19, 3.48), 23),
        "crowd": ((15.01, 18.60, 2.27), (13.98, 14, 1.08), 41),
    }[view]
    camera = bpy.data.cameras.new(view)
    camera.lens = lens
    camera.dof.use_dof = True
    camera.dof.focus_distance = {"stage": 5.1, "crowd": 2.7}[view]
    camera.dof.aperture_fstop = 5.6 if view == "stage" else 3.8
    room.camera = place(camera, Matrix.LocRotScale(start, (Vector(end) - Vector(start)).to_track_quat("-Z", "Y"), None))
    room.use_nodes = True
    tree = room.node_tree
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.size = 7 if width < 1300 else 8
    glare.threshold = 1.25
    tree.links.new(tree.nodes["Render Layers"].outputs["Image"], glare.inputs[0])
    tree.links.new(glare.outputs[0], tree.nodes["Composite"].inputs[0])
    room.render.filepath = str(Path(f"{view}-{width}.png").resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
