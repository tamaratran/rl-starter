"""Render the bedroom the hub sits in. Blender is only needed to rebuild the pictures in art/.

ALARM_ASSETS=~/polyhaven blender -b --python-exit-code 1 -P build.py -- art

ALARM_ASSETS holds Poly Haven models as <name>/<name>.blend and textures as tex/<name>_<map>.jpg.
Each camera is rendered twice, with the hub's screen white and black; room.py mixes the two by
whatever the screen shows, and prints the month on the blank calendar.
"""

import json
import math
import os
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

random.seed(0)
GOODS = Path(os.environ["ALARM_ASSETS"]).expanduser()
TEX = GOODS / "tex"
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene


def asset(name, at, turn=0, scale=1, only=None, tilt=0):
    with bpy.data.libraries.load(str(GOODS / name / f"{name}.blend")) as (src, dst):
        dst.objects = [
            n
            for n in src.objects
            if not n.startswith("wdg") and (only is None or n in only)
        ]
    root = bpy.data.objects.new(name, None)
    S.collection.objects.link(root)
    objs = [o for o in dst.objects if o.type in ("MESH", "ARMATURE")]
    for o in dst.objects:
        if o not in objs:
            bpy.data.objects.remove(o)
    for o in objs:
        S.collection.objects.link(o)
        if o.parent is None:
            o.parent = root
    bpy.context.view_layer.update()
    lo = Vector((1e9,) * 3)
    hi = Vector((-1e9,) * 3)
    for o in objs:
        if o.type == "MESH":
            for c in o.bound_box:
                w = o.matrix_world @ Vector(c)
                lo = Vector(map(min, lo, w))
                hi = Vector(map(max, hi, w))
    mid = (lo + hi) / 2
    for o in objs:
        if o.parent is root:
            o.location -= Vector((mid.x, mid.y, lo.z))
    root.scale = (scale,) * 3
    root.rotation_euler = (tilt, 0, turn)
    root.location = at
    root["objs"] = [o.name for o in objs]
    return root, (hi - lo) * scale, objs


def mat(name, color, rough=0.5, metal=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def tex(name, repeat):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    b = t.nodes["Principled BSDF"]
    co = t.nodes.new("ShaderNodeTexCoord")
    mp = t.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (*repeat, 1)
    t.links.new(co.outputs["UV"], mp.inputs["Vector"])
    for k, s in (
        ("Diffuse", "Base Color"),
        ("Rough", "Roughness"),
        ("nor_gl", "Normal"),
    ):
        i = t.nodes.new("ShaderNodeTexImage")
        i.image = bpy.data.images.load(str(TEX / f"{name}_{k}.jpg"))
        t.links.new(mp.outputs["Vector"], i.inputs["Vector"])
        if k != "Diffuse":
            i.image.colorspace_settings.name = "Non-Color"
        if k == "nor_gl":
            n = t.nodes.new("ShaderNodeNormalMap")
            t.links.new(i.outputs["Color"], n.inputs["Color"])
            t.links.new(n.outputs["Normal"], b.inputs[s])
        else:
            t.links.new(i.outputs["Color"], b.inputs[s])
    return m


def dusty(m, amount=0.6):
    """Grey film on whatever faces up."""
    if not m or not m.use_nodes or m.get("dusty"):
        return
    m["dusty"] = 1
    t = m.node_tree
    b = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not b:
        return
    geo = t.nodes.new("ShaderNodeNewGeometry")
    sep = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(geo.outputs["Normal"], sep.inputs[0])
    ramp = t.nodes.new("ShaderNodeMapRange")
    ramp.inputs[1].default_value = 0.35
    ramp.inputs[2].default_value = 0.95
    t.links.new(sep.outputs["Z"], ramp.inputs[0])
    noise = t.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18
    noise.inputs["Detail"].default_value = 6
    nr = t.nodes.new("ShaderNodeMapRange")
    nr.inputs[1].default_value = 0.3
    nr.inputs[2].default_value = 0.7
    nr.inputs[3].default_value = 0.55
    nr.inputs[4].default_value = 1
    t.links.new(noise.outputs["Fac"], nr.inputs[0])
    mul = t.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    t.links.new(ramp.outputs[0], mul.inputs[0])
    t.links.new(nr.outputs[0], mul.inputs[1])
    mul2 = t.nodes.new("ShaderNodeMath")
    mul2.operation = "MULTIPLY"
    mul2.inputs[1].default_value = amount
    t.links.new(mul.outputs[0], mul2.inputs[0])
    for sock, dust in (
        ("Base Color", (0.6, 0.57, 0.52, 1)),
        ("Roughness", (1, 1, 1, 1)),
    ):
        mix = t.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        t.links.new(mul2.outputs[0], mix.inputs["Factor"])
        inp = b.inputs[sock]
        if inp.is_linked:
            t.links.new(inp.links[0].from_socket, mix.inputs["A"])
        else:
            v = inp.default_value
            mix.inputs["A"].default_value = (
                tuple(v) if sock == "Base Color" else (v, v, v, 1)
            )
        mix.inputs["B"].default_value = dust
        t.links.new(mix.outputs["Result"], inp)


def dust_all(objs, amount=0.6):
    for o in objs:
        if o.type == "MESH":
            for m in o.data.materials:
                dusty(m, amount)


def box(lo, hi, m, bevel=0):
    bpy.ops.mesh.primitive_cube_add()
    o = bpy.context.object
    o.scale = [(h - l) / 2 for l, h in zip(lo, hi)]
    o.location = [(h + l) / 2 for l, h in zip(lo, hi)]
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width = bevel
        b.segments = 6
        bpy.ops.object.shade_smooth()
    o.data.materials.append(m)
    return o


floorm = tex("laminate_floor_02", (4, 4))
dusty(floorm, 0.45)
box((-1, -0.1, -0.1), (5, 5, 0), floorm)
wall = tex("painted_plaster_wall", (5, 3))
WX0, WX1, WZ0, WZ1 = 1.9, 3.1, 0.95, 2.25
box((-1, -0.2, 0), (WX0, 0, 2.7), wall)
box((WX1, -0.2, 0), (5, 0, 2.7), wall)
box((WX0, -0.2, 0), (WX1, 0, WZ0), wall)
box((WX0, -0.2, WZ1), (WX1, 0, 2.7), wall)
box((-1.2, -0.2, 0), (-1, 5, 2.7), wall)
box((-1, -0.2, 2.7), (5, 5, 2.8), mat("ceil", (0.9, 0.9, 0.88), 0.9))
box((5, -0.2, 0), (5.2, 5, 2.7), wall)
box((-1, 5, 0), (5, 5.2, 2.7), wall)
white = mat("frame", (0.85, 0.84, 0.8), 0.4)
dusty(white, 0.7)
for x in (WX0 - 0.04, WX1, (WX0 + WX1) / 2 - 0.02):
    box((x, -0.14, WZ0), (x + 0.04, -0.08, WZ1), white)
box((WX0, -0.14, WZ0 - 0.04), (WX1, -0.08, WZ0), white)
box((WX0, -0.14, WZ1), (WX1, -0.08, WZ1 + 0.04), white)
box((WX0 - 0.1, -0.02, WZ0 - 0.05), (WX1 + 0.1, 0.06, WZ0 - 0.01), white)
# grimy glass
glass = bpy.data.materials.new("glass")
glass.use_nodes = True
t = glass.node_tree
g = t.nodes["Principled BSDF"]
g.inputs["Transmission Weight"].default_value = 1
n = t.nodes.new("ShaderNodeTexNoise")
n.inputs["Scale"].default_value = 7
n.inputs["Detail"].default_value = 8
r = t.nodes.new("ShaderNodeMapRange")
r.inputs[1].default_value = 0.35
r.inputs[2].default_value = 0.75
r.inputs[3].default_value = 0.05
r.inputs[4].default_value = 0.5
t.links.new(n.outputs["Fac"], r.inputs[0])
t.links.new(r.outputs[0], g.inputs["Roughness"])
box((WX0, -0.115, WZ0), (WX1, -0.105, WZ1), glass)
cur = mat("curtain", (0.5, 0.45, 0.38), 0.95)
for x0, x1 in ((WX0 - 0.35, WX0 + 0.12), (WX1 - 0.05, WX1 + 0.4)):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=60, y_subdivisions=2)
    c = bpy.context.object
    c.rotation_euler = (math.pi / 2, 0, 0)
    c.scale = ((x1 - x0) / 2, (2.45 - 0.2) / 2, 1)
    c.location = ((x0 + x1) / 2, 0.13, (2.45 + 0.2) / 2)
    bpy.ops.object.transform_apply(rotation=True, scale=True)
    for v in c.data.vertices:
        v.co.y += 0.03 * math.sin(v.co.x * 55)
    bpy.ops.object.shade_smooth()
    c.data.materials.append(cur)
box(
    (WX0 - 0.45, 0.11, 2.45),
    (WX1 + 0.45, 0.15, 2.48),
    mat("rod", (0.2, 0.18, 0.15), 0.4, 1),
)
# furniture (the camera looks toward the window, so +x is on its left)
bed, bs, o = asset("GothicBed_01", (0.6, 1.05, 0), turn=math.pi / 2)
dust_all(o, 0.35)
bpy.context.view_layer.update()
hit, where, *_ = S.ray_cast(
    bpy.context.view_layer.depsgraph, (1.0, 1.1, 2.5), (0, 0, -1)
)
MAT = where.z
pil, _, o = asset(
    "throw_pillows_01",
    (1.25, 1.45, MAT - 0.02),
    turn=2.2,
    only=["throw_pillows_01_pillow01"],
)
dust_all(o, 0.3)
# a duvet thrown back, left where it fell
for ob in S.objects:
    if ob.name.startswith("GothicBed") and ob.type == "MESH":
        c = ob.modifiers.new("c", "COLLISION")
        ob.collision.thickness_outer = 0.02
        ob.collision.cloth_friction = 30
bpy.ops.mesh.primitive_grid_add(
    x_subdivisions=55, y_subdivisions=55, size=1, location=(1.2, 1.0, MAT + 0.25)
)
duvet = bpy.context.object
duvet.scale = (1.0, 1.25, 1)
duvet.rotation_euler = (0.2, 0.25, 0.3)
bpy.ops.object.transform_apply(rotation=True, scale=True)
for v in duvet.data.vertices:
    v.co.z += (
        0.09 * math.sin(v.co.x * 9 + v.co.y * 5) * math.cos(v.co.y * 11 - v.co.x * 3)
    )
cl = duvet.modifiers.new("cloth", "CLOTH")
cl.settings.quality = 10
cl.settings.mass = 0.3
cl.settings.bending_stiffness = 2
cl.settings.tension_stiffness = 20
cl.settings.compression_stiffness = 20
cl.settings.air_damping = 3
cl.collision_settings.use_self_collision = True
cl.collision_settings.distance_min = 0.015
cl.collision_settings.self_distance_min = 0.015
S.frame_start, S.frame_end = 1, 70
cl.point_cache.frame_end = 70
for f in range(1, 71):
    S.frame_set(f)
bpy.context.view_layer.objects.active = duvet
bpy.ops.object.modifier_apply(modifier="cloth")
so = duvet.modifiers.new("s", "SOLIDIFY")
so.thickness = 0.03
sub = duvet.modifiers.new("ss", "SUBSURF")
sub.levels = 1
sub.render_levels = 1
bpy.ops.object.shade_smooth()
dm = mat("duvet", (0.62, 0.6, 0.56), 0.95)
dusty(dm, 0.3)
duvet.data.materials.append(dm)
ns, nsz, o = asset("ClassicNightstand_01", (2.05, 0.42, 0), turn=math.pi)
dust_all(o, 0.75)
top = nsz.z
plant, _, o = asset("potted_plant_02", (3.25, 0.5, 0))
for ob in o:
    if "leaves" in ob.name:
        ob.scale = (1.2, 1.2, 0.38)
        for m in ob.data.materials:
            t = m.node_tree
            b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
            inp = b.inputs["Base Color"]
            hs = t.nodes.new("ShaderNodeMix")
            hs.data_type = "RGBA"
            hs.blend_type = "MULTIPLY"
            hs.inputs["Factor"].default_value = 1
            src = inp.links[0].from_socket
            bw = t.nodes.new("ShaderNodeRGBToBW")
            t.links.new(src, bw.inputs[0])
            t.links.new(bw.outputs[0], hs.inputs["A"])
            hs.inputs["B"].default_value = (0.5, 0.2, 0.06, 1)
            for l in [l for l in src.links if l.to_node not in (bw,)]:
                t.links.new(hs.outputs["Result"], l.to_socket)
            for nm in ("Subsurface Weight", "Transmission Weight"):
                b.inputs[nm].default_value = 0
for k in range(14):
    name = random.choice(["dry_quiver_leaf_a_LOD1", "dry_quiver_leaf_b_LOD1"])
    lf, _, _ = asset(
        "dry_quiver_leaf",
        (3.25 + random.uniform(-0.6, 0.5), 0.5 + random.uniform(-0.25, 0.7), 0.004),
        turn=random.uniform(0, 6.3),
        scale=random.uniform(0.35, 0.6),
        only=[name],
    )
frame, _, o = asset("standing_picture_frame_01", (2.3, 0.27, top), turn=math.pi - 0.3)
dust_all(o, 0.6)
clock, _, o = asset("alarm_clock_01", (1.83, 0.5, top), turn=math.pi - 0.45)
dust_all(o, 0.5)
CAL = ((1.05, 0.004, 1.3), (1.4, 0.004, 1.75))
box(
    (CAL[0][0], 0, CAL[0][2]),
    (CAL[1][0], 0.004, CAL[1][2]),
    mat("paper", (0.9, 0.88, 0.82), 0.8),
)
# the hub
HX, HY = 2.06, 0.47
W, H = 0.25, 0.156
tilt = math.radians(14)
bez = mat("bezel", (0.015, 0.015, 0.017), 0.25)
dusty(bez, 0.8)
body = box(
    (-W / 2 - 0.012, -0.012, -0.012),
    (W / 2 + 0.012, 0.012, H + 0.012),
    bez,
    bevel=0.008,
)
sm = bpy.data.materials.new("screen")
sm.use_nodes = True
t = sm.node_tree
b = t.nodes["Principled BSDF"]
i = t.nodes.new("ShaderNodeRGB")
glow = i.outputs[0]
n = t.nodes.new("ShaderNodeTexNoise")
n.inputs["Scale"].default_value = 30
n.inputs["Detail"].default_value = 8
r = t.nodes.new("ShaderNodeMapRange")
r.inputs[1].default_value = 0.35
r.inputs[2].default_value = 0.8
r.inputs[3].default_value = 0.03
r.inputs[4].default_value = 0.16
t.links.new(n.outputs["Fac"], r.inputs[0])
mx = t.nodes.new("ShaderNodeMix")
mx.data_type = "RGBA"
t.links.new(r.outputs[0], mx.inputs["Factor"])
t.links.new(i.outputs["Color"], mx.inputs["A"])
mx.inputs["B"].default_value = (0.5, 0.48, 0.44, 1)
t.links.new(mx.outputs["Result"], b.inputs["Emission Color"])
b.inputs["Emission Strength"].default_value = 1.0
b.inputs["Base Color"].default_value = (0.02, 0.02, 0.02, 1)
b.inputs["Roughness"].default_value = 0.2
bpy.ops.mesh.primitive_plane_add()
p = bpy.context.object
p.scale = (-W / 2, H / 2, 1)
p.rotation_euler = (math.pi / 2, 0, 0)
p.location = (0, 0.0125, H / 2)
bpy.ops.object.transform_apply(rotation=True, scale=True)
p.data.materials.append(sm)
hub = bpy.data.objects.new("hub", None)
S.collection.objects.link(hub)
body.parent = hub
p.parent = hub
hub.rotation_euler = (-tilt, 0, 0)
hub.location = (HX, HY, top + 0.03)
fab = mat("fabric", (0.22, 0.23, 0.25), 1)
dusty(fab, 0.8)
bpy.ops.mesh.primitive_cylinder_add(
    radius=0.07, depth=0.05, vertices=64, location=(HX, HY - 0.07, top + 0.025)
)
base = bpy.context.object
base.scale = (1.25, 0.75, 1)
base.data.materials.append(fab)
bpy.ops.object.shade_smooth()
# a mug left behind
mug = mat("mug", (0.78, 0.76, 0.7), 0.3)
dusty(mug, 0.7)
bpy.ops.mesh.primitive_cylinder_add(
    radius=0.038,
    depth=0.095,
    vertices=48,
    end_fill_type="NOTHING",
    location=(2.29, 0.47, top + 0.05),
)
gl = bpy.context.object
gl.data.materials.append(mug)
bpy.ops.object.shade_smooth()
so = gl.modifiers.new("s", "SOLIDIFY")
so.thickness = 0.004
bpy.ops.mesh.primitive_cylinder_add(
    radius=0.037, depth=0.03, vertices=48, location=(2.29, 0.47, top + 0.017)
)
bpy.context.object.data.materials.append(mat("dregs", (0.12, 0.08, 0.05), 0.9))
# hazy air
bpy.ops.mesh.primitive_cube_add(size=1, location=(2, 2.4, 1.35))
air = bpy.context.object
air.scale = (5.8, 4.9, 2.6)
am = bpy.data.materials.new("air")
am.use_nodes = True
t = am.node_tree
t.nodes.remove(t.nodes["Principled BSDF"])
v = t.nodes.new("ShaderNodeVolumeScatter")
v.inputs["Density"].default_value = 0.035
v.inputs["Anisotropy"].default_value = 0.4
t.links.new(v.outputs[0], t.nodes["Material Output"].inputs["Volume"])
air.data.materials.append(am)
w = bpy.data.worlds.new("w")
S.world = w
w.use_nodes = True
t = w.node_tree
bg = t.nodes["Background"]
e = t.nodes.new("ShaderNodeTexEnvironment")
e.image = bpy.data.images.load(str(TEX / "overcast_soil_puresky.hdr"))
t.links.new(e.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 2.2
bpy.ops.object.light_add(type="AREA", location=((WX0 + WX1) / 2, -0.4, (WZ0 + WZ1) / 2))
L = bpy.context.object
L.rotation_euler = (-math.pi / 2, 0, 0)
L.data.shape = "RECTANGLE"
L.data.size = 1.2
L.data.size_y = 1.3
L.data.energy = 900
L.data.color = (0.82, 0.9, 1)
bpy.ops.object.light_add(type="AREA", location=(2.2, 3.5, 2.3))
F = bpy.context.object
F.data.size = 2
F.data.energy = 200
F.data.color = (1, 0.93, 0.85)
F.rotation_euler = (math.radians(55), 0, 0)
if (
    __name__ == "__main__"
):  # site/scripts/alarm_web.py builds the room without rendering it
    out = Path(sys.argv[sys.argv.index("--") + 1])
    S.render.engine = "CYCLES"
    S.cycles.device = "GPU"
    S.cycles.samples = 120
    S.cycles.use_denoising = True
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "OPTIX"
    pr.get_devices()
    for d in pr.devices:
        d.use = d.type != "CPU"
    S.render.resolution_x, S.render.resolution_y = 1600, 1000
    S.view_settings.view_transform = "AgX"
    S.view_settings.look = "AgX - Medium High Contrast"
    S.render.image_settings.file_format = "JPEG"
    S.render.image_settings.quality = 93

    def corners(cam, points):
        """Where four world points land in the picture, as fractions from the top left."""
        return [
            [round(v.x, 5), round(1 - v.y, 5)]
            for v in (world_to_camera_view(S, cam, Vector(p)) for p in points)
        ]

    bpy.context.view_layer.update()
    m = p.matrix_world
    quad = [
        m @ Vector(c)
        for c in (
            (W / 2, 0.0125, H),
            (-W / 2, 0.0125, H),
            (-W / 2, 0.0125, 0),
            (W / 2, 0.0125, 0),
        )
    ]
    (x0, y0, z0), (x1, _, z1) = CAL
    page = [(x1, y0, z1), (x0, y0, z1), (x0, y0, z0), (x1, y0, z0)]
    where = {}
    for tag, at, aim, lens in (
        ("room", (2.75, 2.45, 1.4), (2.05, 0.3, 0.8), 24),
        ("close", (2.0, 0.98, top + 0.17), (HX + 0.03, HY, top + 0.1), 29),
    ):
        bpy.ops.object.camera_add(location=at)
        cam = bpy.context.object
        S.camera = cam
        aim = Vector(aim)
        cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = lens
        bpy.context.view_layer.update()
        where[tag] = {"screen": corners(cam, quad), "calendar": corners(cam, page)}
        for name, shade in (("lit", 1), ("dark", 0)):
            glow.default_value = (shade, shade, shade, 1)
            S.render.filepath = str(out / f"{tag}-{name}.jpg")
            bpy.ops.render.render(write_still=True)
    (out / "room.json").write_text(json.dumps(where, indent=1) + "\n")
