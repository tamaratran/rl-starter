"""Render the page's seed 0 room and a mid-quake illustration with bpy 4.2.

Run from a scratch directory with the site assets checked out:
    python /path/to/render_hotel.py 1920 32
    python /path/to/render_hotel.py web
    cwebp -q 92 room-1920.png -o /path/to/site/public/rl/scenes/hotelquake/room.webp
    cwebp -q 92 quake-1920.png -o /path/to/site/public/rl/scenes/hotelquake/quake.webp
"""

import json
import math
import os
import random
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import bpy
from mathutils import Vector

SCENES = Path(__file__).resolve().parents[1] / "public/rl/scenes"
ROOM = json.loads((SCENES / "hotelquake.json").read_text())
SCALE = 119


def point(x, y, z):
    # Page coordinates run down from eye level, and forward toward the desk.
    return Vector((x, z, ROOM["floor"] - y)) / SCALE


def rgb(color):
    return [((int(color[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (1, 3, 5)]


MAPS = Path(__file__).parent / "hotel"


@lru_cache(None)
def surface(color, kind="", light=0):
    mat = bpy.data.materials.new(kind + color)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    rgba = (*rgb(color), 1)
    shader.inputs["Base Color"].default_value = rgba
    shader.inputs["Roughness"].default_value = 0.54
    if kind == "metal":
        shader.inputs["Metallic"].default_value = 0.85
        shader.inputs["Roughness"].default_value = 0.21
    if kind == "glass":
        shader.inputs["Roughness"].default_value = 0.12
    if light:
        shader.inputs["Emission Color"].default_value = rgba
        shader.inputs["Emission Strength"].default_value = light
    if kind.startswith("picture"):
        image = nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(str(MAPS / (kind + ".jpg")))
        links.new(image.outputs[0], shader.inputs["Base Color"])
        links.new(image.outputs[0], shader.inputs["Emission Color"])
    if kind in ("wood", "plaster", "floor", "tile", "cloth", "wool"):
        coord = nodes.new("ShaderNodeTexCoord")
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        scale.inputs["Scale"].default_value = 0.5 if kind == "floor" else 0.86
        links.new(coord.outputs["Object"], scale.inputs[0])
        tex = nodes.new("ShaderNodeTexImage")
        names = {"wood": "walnut", "cloth": "linen", "wool": "wool"}
        path = (
            MAPS / (names[kind] + ".jpg") if kind in names else SCENES / "materials" / (kind + "-color.jpg")
        )
        tex.image = bpy.data.images.load(str(path), check_existing=True)
        tex.projection = "BOX"
        if kind in ("cloth", "wool"):
            scale.inputs["Scale"].default_value = 1.8 if kind == "cloth" else 1.2
            shader.inputs["Sheen Weight"].default_value = 0.14
            shader.inputs["Roughness"].default_value = 0.84
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1
        mix.inputs[7].default_value = rgba
        links.new(tex.outputs[0], mix.inputs[6])
        links.new(mix.outputs[2], shader.inputs["Base Color"])
        links.new(scale.outputs[0], tex.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.003 if kind == "cloth" else 0.012
        bump.inputs["Strength"].default_value = 0.45
        links.new(tex.outputs[0], bump.inputs["Height"])
        links.new(bump.outputs[0], shader.inputs["Normal"])
    return mat


def finish(mat, bevel=0):
    obj = bpy.context.object
    obj.data.materials.append(mat)
    if bevel:
        edge = obj.modifiers.new("Rounded edges", "BEVEL")
        edge.width = bevel / SCALE
        edge.segments = 4
        edge.harden_normals = True
    else:
        for face in obj.data.polygons:
            face.use_smooth = True
    return obj


def box(low, high, mat, bevel=1.2):
    a, b = point(*low), point(*high)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(a + b) / 2)
    obj = bpy.context.object
    obj.dimensions = [abs(x) for x in b - a]
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(mat, bevel)


def oval(at, radii, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=18, radius=1, location=at)
    bpy.context.object.scale = Vector(radii) / SCALE
    return finish(mat)


def rod(a, b, radius, mat):
    if (a - b).length > 1e-4:
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=24, radius=radius / SCALE, depth=(b - a).length, location=(a + b) / 2
        )
        finish(mat, 0.2).rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        oval(b, (radius,) * 3, mat)
    oval(a, (radius,) * 3, mat)


def light(at, energy, color, size, target=None):
    bpy.ops.object.light_add(type="AREA" if target else "POINT", location=point(*at))
    obj = bpy.context.object
    obj.data.energy = energy
    obj.data.color = rgb(color)
    if target:
        obj.data.size = size
        obj.rotation_euler = (point(*target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    else:
        obj.data.shadow_soft_size = size


def picture(index, at, width, height, rotation, glow=0):
    bpy.ops.mesh.primitive_plane_add(size=1, location=point(*at), rotation=rotation)
    obj = bpy.context.object
    obj.scale = (width / SCALE, height / SCALE, 1)
    obj.data.materials.append(surface("#ffffff", f"picture-{index}", glow))


def furnish(*, live=False):
    wood = {"#9a6b43", "#7d5535", "#8a5f3b", "#a87a4e", "#5a4630", "#8a6a44", "#8f6c48"}
    dryers = set()
    for part in ROOM["solids"]:
        shell = not part.get("standIn")
        if shell:
            initial = set(bpy.context.scene.objects)
        item = part.get("item")
        if live and item:
            continue
        if item == "hair dryer":
            anchor = tuple(part["anchor"])
            if anchor not in dryers:
                dryer(anchor)
                dryers.add(anchor)
            continue
        if part.get("standIn") and not item:
            if part["color"] in ("#5c6f88", "#6c82a0", "#33302c", "#8a8172", "#d9b24a", "#5a4630"):
                continue
            if part["kind"] == "can" and part["x"] == 616:
                continue
        # Centre the landscape print in the gap above the headboard.
        if part.get("color") in ("#8a6a44", "#e9e3d2") and part.get("standIn"):
            part = part.copy()
            for field in ("low", "high"):
                part[field] = Vector(part[field]) - Vector((0, 41, 0))
        if item:
            size = {
                "umbrella": 0.66,
                "phone": 0.45,
                "slippers": 0.62,
                "sunglasses": 0.46,
                "book": 0.82,
                "wallet": 0.57,
                "remote": 0.51,
                "mug": 0.5,
                "charger": 0.64,
            }.get(item, 1)
            origin = Vector(part["anchor"])
            part = part.copy()
            for field in ("low", "high", "middle", "a", "b"):
                if field in part:
                    part[field] = origin.lerp(Vector(part[field]), size)
            if "radius" in part:
                part["radius"] *= size
            if "radii" in part:
                part["radii"] = Vector(part["radii"]) * size
            if part["kind"] == "can":
                for field, center in [
                    ("x", origin.x),
                    ("z", origin.z),
                    ("foot", origin.y),
                    ("top", origin.y),
                    ("wide", 0),
                    ("narrow", 0),
                ]:
                    part[field] = center + (part[field] - center) * size
        color = part["color"]
        if isinstance(color, dict):
            kind = "floor" if color["pattern"] == "planks" else "tile"
            color = "#ffffff"
        elif color in wood:
            kind = "wood"
            color = "#ffffff"
        elif color in ("#cfd6cf", "#d9cdb8"):
            kind = "plaster"
        elif color in ("#d9b24a", "#b9bec4", "#8a8172"):
            kind = "metal"
        elif color in ("#232a35", "#1c2733"):
            kind = "glass"
        else:
            kind = ""
        mat = surface(color, kind, 5 if color == "#f6e6b4" else 0)
        if part["kind"] == "box":
            if color in ("#7c8fa8", "#8d5a4a"):
                continue
            box(part["low"], part["high"], mat, 6 if color == "#f6f4ee" else 1.3)
        elif part["kind"] == "rod":
            if color not in ("#ffffff", "#8b5d6b", "#b9a36a"):
                rod(point(*part["a"]), point(*part["b"]), part["radius"], mat)
        elif part["kind"] == "can":
            if color == "#7fa58a":
                continue
            a, b = [point(part["x"], part[k], part["z"]) for k in ("foot", "top")]
            bpy.ops.mesh.primitive_cone_add(
                vertices=48,
                radius1=part["wide"] / SCALE,
                radius2=part["narrow"] / SCALE,
                depth=(a - b).length,
                location=(a + b) / 2,
            )
            finish(mat, 0.5)
        elif part["kind"] == "egg":
            x, y, z = part["radii"]
            oval(point(*part["middle"]), (x, z, y), mat)
        if shell:
            for obj in set(bpy.context.scene.objects) - initial:
                obj["shell"] = True
    box((-640, -280, -640), (640, -270, 640), surface("#fff9f1", "plaster"))
    bpy.context.object["shell"] = True
    for i in range(2):
        picture(i, (-412 + i * 55, -70, 636), 55, 240, (math.pi / 2, 0, 0), 1.0)
        picture(2 + i, (629, -177, 43 - i * 86), 86, 96, (math.pi / 2, 0, -math.pi / 2))
    # The slatted desk wall, framed prints and potted plant echo the live detail layer.
    for x in range(-300, 260, 10):
        box((x, -239, 634), (x + 7, 158, 640), surface("#faf4e8", "wood"), 0.65)
    for index, x in enumerate((357, 499)):
        initial = set(bpy.context.scene.objects)
        box((x - 55, -127, 631), (x + 55, 41, 640), surface("#97634a", "wood"))
        box((x - 51, -123, 629), (x + 51, 37, 631), surface("#fcf4e8"))
        picture(index + 2, (x, -43, 628), 92, 134, (math.pi / 2, 0, 0))
        hang("frame" + str(x), initial, point(x, -126, 628))
    bpy.ops.mesh.primitive_cone_add(
        vertices=48, radius1=0.2, radius2=0.27, depth=0.42, location=point(505, 165, 524)
    )
    finish(surface("#ae522f"), 1)
    rng = random.Random(2)
    for i in range(24):
        angle = i * math.pi * 0.76
        reach = rng.uniform(22, 70)
        end = point(505 + reach * math.cos(angle), rng.uniform(-8, 43) + reach, 524 + reach * math.sin(angle))
        start = point(505, 139, 524)
        rod(start, end, 0.9, surface("#4b5829"))
        leaf = oval(end, (12, 3, 29), surface(rng.choice(("#335627", "#658039", "#41612c"))))
        leaf.rotation_euler = (end - start).to_track_quat("Z", "Y").to_euler()
    furniture()
    initial = set(bpy.context.scene.objects)
    brass = surface("#c7934b", "metal")
    rod(point(-140, -270, 390), point(-140, -146, 390), 1.9, surface("#27221e"))
    for i in range(10):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=(18 + i * 3.5) / SCALE,
            minor_radius=2.7 / SCALE,
            location=point(-140, -151 + 4.7 * i, 390),
        )
        finish(brass if i == 9 else surface("#b88755", "wood"))
    oval(point(-140, -109, 390), (45, 45, 5), surface("#ffdf9c", light=4))
    hang("pendant", initial, point(-140, -270, 390))
    light((-140, -91, 390), 65, "#ffcb86", 0.32)
    light((-20, 51, 592), 44, "#ffc068", 0.14)
    light((-380, -90, 593), 610, "#d2e3ff", 1.1, (305, 110, -80))
    light((-450, -78, 570), 730, "#fff2d5", 0.32, (490, 108, -90))
    light((25, -245, 0), 90, "#ffe6cd", 4.2, (0, 160, 0))
    light((-320, -244, -260), 145, "#f1f6ff", 2.8, (0, 90, -420))


def hang(name, initial, pivot):
    objects = set(bpy.context.scene.objects) - initial
    bpy.ops.object.empty_add(location=pivot)
    parent = bpy.context.object
    parent.name = name
    for obj in objects:
        obj.parent = parent
        obj.location -= pivot


def fabric(name, rows, cols, position, mat, thickness=1):
    mesh = bpy.data.meshes.new(name)
    vertices = [point(*position(i / rows, j / cols)) for i in range(rows + 1) for j in range(cols + 1)]
    faces = []
    for i in range(rows):
        for j in range(cols):
            n = i * (cols + 1) + j
            faces.append((n, n + cols + 1, n + cols + 2, n + 1))
    mesh.from_pydata(vertices, [], faces)
    for face in mesh.polygons:
        face.use_smooth = True
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.modifiers.new("Hem", "SOLIDIFY").thickness = thickness / SCALE


def pillow(x, y, z, width, height, color, tilt):
    """Two bulging cloth panels joined at a piped seam."""

    def edge(u, v, face):
        a, b = 2 * u - 1, 2 * v - 1
        puff = max(0, (1 - a * a) * (1 - b * b)) ** 0.38
        wrinkle = 0.52 * (1 - puff) * (math.sin(36 * a + b * 3) + math.cos(18 * b - a * 5))
        return (
            x + tilt * b + face * (21 * puff + wrinkle + 1),
            y - height * b * (0.94 + 0.06 * a * a) + wrinkle,
            z + width * a * (0.94 + 0.06 * b * b) + 2 * math.sin(b * 3),
        )

    for side in (1, -1):
        fabric("Pillow", 42, 24, lambda u, v, side=side: edge(u, v, side), surface(color, "cloth"))


def textiles():
    for left in (-493, -336):

        def drape(u, v, left=left):
            return (
                left + u * (54 + v * 9),
                -229 + v * 414 + 1.6 * math.sin(u * 22),
                615 + 8 * math.sin(u * 35 + v),
            )

        fabric("Drape", 80, 20, drape, surface("#705d52", "cloth"))
    rod(point(-500, -231, 613), point(-256, -231, 613), 2, surface("#ad8a58", "metal"))

    # Keep the layers apart around the mattress corners, with a folded top edge.
    def blanket(u, v, throw):
        # Wrap the foot of both layers around the end of the mattress.
        run = u * 166 - 52 if throw else u * 303 - 43
        foot = max(0, -run)
        x = 311 + max(0, run) - (30 if throw else 21) * math.tanh(foot / 20)
        z = 640 * (v - 0.5)
        fall = max(0, abs(z) - 250)
        wave = math.sin(x / 13 + math.sin(z / 43)) + math.cos(z / 18 + x / 25)
        crease = math.sin(x / 3 + z / 21) * 0.4 + math.sin(z / 5 + x / 31) * 0.6
        edge = 24 if throw else 17
        turn = math.tanh(fall / 20)
        across = min(250, abs(z)) + turn * (edge + wave * 2)
        depth = math.hypot(fall - turn * 14, foot - 10 * math.tanh(foot / 20))
        lift = 7 * math.exp(-(((u - 0.92) / 0.055) ** 2)) if not throw else 0
        y = (123 if throw else 132) + depth + wave * 1.25 + crease - lift
        return x + 1.7 * math.sin(z / 37), y, math.copysign(across, z)

    fabric("Duvet", 84, 136, lambda u, v: blanket(u, v, False), surface("#fffdf6", "cloth"), 6)
    fabric("Throw", 56, 136, lambda u, v: blanket(u, v, True), surface("#295052", "wool"), 4)
    for u in (0.045, 0.09, 0.91, 0.955):

        def stripe(s, v, u=u):
            x, y, z = blanket(u + s * 0.016, v, True)
            return x - (0.8 if u < 0.2 else 0), y - 0.8, z + math.copysign(0.8, z)

        fabric("Woven border", 1, 136, stripe, surface("#d1b485", "cloth"))
    for sign in (-1, 1):
        pillow(572, 82, 122 * sign, 109, 59, "#fffdf6", 12)
        pillow(529, 91, 118 * sign, 98, 48, "#f7f0e6", 14)
        pillow(485, 93, 128 * sign, 51, 44, "#366262", 14)
    pillow(463, 107, 0, 80, 30, "#b97240", 5)


def furniture():
    gold = surface("#c79557", "metal")
    dark = surface("#262220", "metal")
    walnut = surface("#ffffff", "wood")
    # Recessed headboard, oak battens and warm indirect light above the upholstery.
    box((630, -106, -506), (639, 177, 506), walnut)
    for side in (-1, 1):
        for i in range(18):
            z = side * (272 + 13 * i)
            box((624, -105, z - 4.5), (631, 170, z + 4.5), walnut)
        box((623, -104, side * 257 - 1), (632, 159, side * 257 + 1), gold)
    for z in range(-225, 226, 50):
        box((605, -70, z - 24.7), (626, 135, z + 24.7), surface("#b89b7c", "wool"), 7)
    box((611, -73, -248), (620, -71, 248), surface("#ffbd74", light=6))
    box((610, -76, -250), (614, -68, 250), gold)
    for z in (-370, 370):
        # Brass brackets, glowing linen shades, trim and inset drawer fronts.
        box((614, -26, z - 9), (625, 21, z + 9), gold)
        rod(point(616, -3, z), point(582, -3, z), 2.3, gold)
        for y, radius, mat in [(-40, 25, gold), (-38, 24, surface("#ffe3b0", light=3)), (3, 25, gold)]:
            h = 41 if y == -38 else 2
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=48, radius=radius / SCALE, depth=h / SCALE, location=point(582, y + h / 2, z)
            )
            finish(mat, 0.5)
        for y in (108, 146):
            box((526, y, z - 75), (531, y + 35, z + 75), walnut)
            box((523, y + 15, z - 19), (527, y + 18, z + 19), gold)
        box((525, 98, z - 82), (633, 102, z + 82), surface("#d9cfc0", "plaster"))
        light((580, 11, z), 46, "#ffbf71", 0.27)
        light((580, -50, z), 32, "#ffbf71", 0.22, (625, -136, z))
    box((300, 157, -265), (623, 181, 265), surface("#786457", "wool"), 6)
    box((312, 180, -253), (615, 189, 253), dark)
    box((305, 181, -246), (311, 182, 246), surface("#ffb860", light=4))
    for z in (-180, 0, 180):
        light((620, -79, z), 16, "#ffba66", 0.95, (631, -112, z))
    # Deep upholstered seat with a curved shell.
    box((-74, 130, 391), (43, 152, 478), surface("#955330", "wool"), 10)
    for radius, mat, depth in [(62, walnut, 4), (56, surface("#98552f", "wool"), 8)]:

        def back(u, v, radius=radius):
            a = (u - 0.5) * 2.8
            return (
                -15 + radius * math.sin(a),
                138 - v * (42 + 19 * math.cos(a)),
                434 - (radius + 4 * v) * math.cos(a),
            )

        fabric("Chair back", 36, 12, back, mat, depth)
    for x in (-62, 32):
        for z in (401, 462):
            rod(point(x, 145, z), point(x + math.copysign(5, x), 187, z), 3.4, dark)
            rod(point(x + math.copysign(5, x), 183, z), point(x + math.copysign(5, x), 188, z), 2.9, gold)
    # Desk detailing: under-shelf lighting, drawer, keyboard and stationery.
    box((-276, -40, 547), (235, -38, 551), surface("#ffcc88", light=6))
    box((84, 109, 491), (241, 146, 496), walnut)
    box((139, 118, 486), (187, 122, 492), gold)
    box((-155, 84, 533), (-46, 87, 565), dark)
    for i in range(12):
        for j in range(4):
            box((-152 + 8.8 * i, 82, 536 + 7 * j), (-144 + 8.8 * i, 84, 542 + 7 * j), surface("#544e49"), 0.6)
    box((84, 85, 512), (165, 88, 570), surface("#553424", "cloth"))
    box((89, 84, 515), (162, 85, 567), surface("#fff7dc"))
    rod(point(144, 82, 523), point(110, 82, 552), 1, gold)
    for x in (-215, 0, 180):
        light((x, -35, 571), 20, "#ffca88", 1, (x, 60, 627))
    for x in (-276, 235):
        rod(point(x, -40, 542), point(x, 3, 630), 1.7, gold)
    # A woven rug extends around the foot of the bed.
    box((-225, 187, -251), (275, 190, 240), surface("#c6b299", "wool"))
    for inset in (9, 14, 25):
        for z in (-251 + inset, 240 - inset):
            box((-225 + inset, 186, z), (275 - inset, 187, z + 1.5), surface("#795438", "cloth"))
        for x in (-225 + inset, 275 - inset):
            box((x, 186, -251 + inset), (x + 1.5, 187, 240 - inset), surface("#795438", "cloth"))


def dryer(anchor):
    # Lay the travel dryer on its side, with a tapered nozzle and a coiled cord.
    x, y, z = anchor
    y -= 9
    black = surface("#242527")
    bronze = surface("#be8642", "metal")
    for offset, length, r1, r2, mat in [
        (-12, 5, 7, 8, black),
        (0, 19, 8, 7, bronze),
        (10, 2, 7, 7, black),
        (16, 10, 7, 4, black),
    ]:
        bpy.ops.mesh.primitive_cone_add(
            vertices=32,
            radius1=r1 / SCALE,
            radius2=r2 / SCALE,
            depth=length / SCALE,
            location=point(x + offset, y, z),
        )
        finish(mat, 0.6).rotation_euler.y = math.pi / 2
    rod(point(x - 5, y, z - 4), point(x, y + 5, z - 22), 3.6, bronze)
    for i in range(3):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=9 / SCALE,
            minor_radius=0.65 / SCALE,
            major_segments=28,
            minor_segments=6,
            location=point(x + 10 + i * 2, y + 8 - i, z - 28),
        )
        finish(black)


def damage():
    rng = random.Random(17)
    fissure = surface("#362b25")
    for segments in ROOM["cracks"]:
        for x, y, nx, ny, depth, radius in segments:
            rod(point(x, y, depth), point(nx, ny, depth), radius, fissure)
    for i in range(210):
        x, z = rng.uniform(-440, 440), rng.uniform(230, 480)
        y = rng.uniform(-255, 170) if i < 128 else 188
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1, radius=rng.uniform(0.8, 7.5) / SCALE, location=point(x, y, z)
        )
        chip = finish(surface("#d8c7b2"))
        for face in chip.data.polygons:
            face.use_smooth = False
        chip.scale.z = 0.33
        chip.rotation_euler = (rng.random() if i < 128 else 0, 0, rng.random() * 6)


def project_texture(obj):
    """Convert Cycles box projection to UVs before the glTF export."""
    mat = obj.data.materials[0]
    nodes = mat.node_tree.nodes
    scale = nodes.get("Vector Math")
    if not scale:
        return
    repeat = scale.inputs["Scale"].default_value
    mesh = obj.data
    uv = mesh.uv_layers.active or mesh.uv_layers.new()
    for face in mesh.polygons:
        axes = sorted(range(3), key=lambda axis: abs(face.normal[axis]))[:2]
        u, v = sorted(axes)
        for corner in face.loop_indices:
            p = mesh.vertices[mesh.loops[corner].vertex_index].co
            uv.data[corner].uv = (p[u] * repeat, p[v] * repeat)
    tex = nodes["Image Texture"]
    tex.projection = "FLAT"
    for link in list(tex.inputs["Vector"].links):
        mat.node_tree.links.remove(link)
    bump = nodes.get("Bump")
    if bump:
        nodes.remove(bump)


def export_web():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    furnish(live=True)
    textiles()
    scene = bpy.context.scene
    # glTF converts Blender Z-up to Y-up. The viewer puts the origin at eye level.
    bpy.ops.object.empty_add(location=(0, 0, -ROOM["floor"]))
    root = bpy.context.object
    root.scale = (SCALE,) * 3
    for obj in list(scene.objects):
        if obj == root:
            continue
        if obj.get("shell") or obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        if not obj.parent:
            obj.parent = root
        if obj.type == "MESH":
            project_texture(obj)
            for modifier in obj.modifiers:
                if modifier.type == "BEVEL":
                    modifier.segments = 2

    # Join static meshes to batch the furniture by material, leaving the three pivots free.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in scene.objects:
        if obj.type == "MESH" and obj.parent == root:
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    scene.frame_start = 0
    scene.frame_end = 8 * scene.render.fps
    for name, amplitude, frequency in [("pendant", 0.2, 5), ("frame357", -0.066, 8), ("frame499", 0.086, 8)]:
        obj = scene.objects[name]
        for frame in range(0, scene.frame_end + 1, 2):
            t = frame / scene.render.fps - 1.6
            swing = max(0, min(1, t * 2, (5.9 - t) / 3))
            obj.rotation_euler.y = amplitude * swing * math.sin(frequency * t)
            obj.keyframe_insert(data_path="rotation_euler", frame=frame)
    bpy.ops.export_scene.gltf(
        filepath=str(Path("hotel.glb").resolve()),
        export_apply=True,
        export_image_format="WEBP",
        export_image_quality=82,
        export_animation_mode="SCENE",
    )
    subprocess.run(
        [
            "npx",
            "--yes",
            "gltfpack@0.22.0",
            "-i",
            "hotel.glb",
            "-o",
            str(SCENES / "details/hotelquake.glb"),
            "-cc",
            "-vp",
            "20",
            "-si",
            "0.45",
        ],
        check=True,
    )


def render(width, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.sample_clamp_indirect = 5
    scene.render.resolution_x = width
    scene.render.resolution_y = width * 9 // 16
    scene.render.resolution_percentage = 100
    scene.view_settings.exposure = -0.62
    scene.view_settings.look = "AgX - Medium High Contrast"
    furnish()
    textiles()
    bpy.ops.object.camera_add()
    camera = scene.camera = bpy.context.object
    for view, at, aim, lens in [
        ("room", (-313, 6, -272), (505, 24, 124), 25),
        ("quake", (200, 15, -161), (0, -3, 570), 26),
    ]:
        camera.location = point(*at)
        camera.rotation_euler = (point(*aim) - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.lens = lens
        if view == "quake":
            bpy.data.objects["pendant"].rotation_euler.y = 0.17
            bpy.data.objects["frame499"].rotation_euler.y = 0.085
            bpy.data.objects["frame357"].rotation_euler.y = -0.065
            damage()
            camera.rotation_euler.rotate_axis("Z", 0.041)
        scene.render.filepath = str(Path(f"{view}-{width}.png").resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    if sys.argv[1] == "web":
        export_web()
    else:
        render(int(sys.argv[1]), int(sys.argv[2]))
    os._exit(0)
