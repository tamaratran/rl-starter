"""Export the live Concert scene from the same seed, actors and props as the stills.

Use Python 3.11 with bpy 4.2.0, gymnasium, numpy 1.x and Pillow. In an empty
directory run cast.py with MPFB 2.0.18 in BLENDER_USER_EXTENSIONS/blender_org/mpfb
and the CC0 MakeHuman system assets in MAKEHUMAN_ASSETS. Then run:

    python render_concert.py stage 1920 28
    python render_concert.py crowd 1920 28
    python concert_web.py

The site ships the compressed glTF and two WebPs. The high-detail Blender
libraries, intermediate GLB and textures stay in the working directory.
"""
from pathlib import Path
import os
import subprocess

import bpy
import bmesh
from PIL import Image, ImageOps

import render_concert as concert

OUT = Path(__file__).resolve().parents[1] / "public/rl/scenes/concert3d"


def simplify():
    # One decimation per unique mesh, even when dozens of fans wear it.
    budget = {"skin": 3100, "top": 1300, "hair": 750, "shoes": 240, "teeth": 100}
    copies = {}
    textures = {}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        part = obj.get("part")
        if not part:
            continue
        del obj["part"]
        if mesh in copies:
            obj.data = copies[mesh]
            continue
        if part in budget:
            modifier = obj.modifiers.new("Mobile", "DECIMATE")
            modifier.ratio = min(1, budget[part] / len(mesh.loop_triangles))
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            obj.data = bpy.data.meshes.new_from_object(evaluated)
            obj.modifiers.remove(modifier)
        copies[mesh] = obj.data
        original = mesh.materials[0]
        if original not in textures:
            image = next(n.image for n in original.node_tree.nodes if n.type == "TEX_IMAGE")
            path = Path(f"texture-{len(textures)}.png").resolve()
            picture = Image.open(image.filepath).convert("RGBA")
            size = 512 if part in ("skin", "top") else 256
            picture.thumbnail((size, size), Image.Resampling.LANCZOS)
            if part in ("top", "hair"):
                # The GLB stores fabric shading. The concert supplies each fan's colour.
                shade = ImageOps.grayscale(picture).point(lambda v: min(255, 100 + v))
                picture = Image.merge("RGBA", (shade, shade, shade, picture.getchannel("A")))
            picture.save(path)
            material = bpy.data.materials.new(part)
            material.use_nodes = True
            tree = material.node_tree
            sampler = tree.nodes.new("ShaderNodeTexImage")
            sampler.image = bpy.data.images.load(str(path))
            shader = tree.nodes["Principled BSDF"]
            shader.inputs["Roughness"].default_value = 0.8
            tree.links.new(sampler.outputs["Color"], shader.inputs["Base Color"])
            if part in ("hair", "brows"):
                material.blend_method = "CLIP"
                tree.links.new(sampler.outputs["Alpha"], shader.inputs["Alpha"])
            textures[original] = material
        obj.data.materials[0] = textures[original]


def batch_stage():
    """Combine stationary scenery by finish, keeping fans independently movable."""
    batches = {}
    for obj in list(bpy.context.scene.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
        elif obj.type == "MESH" and not obj.parent:
            key = (obj.data.materials[0], obj.get("tint"))
            if key not in batches:
                batches[key] = bmesh.new()
            model = batches[key]
            part = obj.data.copy()
            part.transform(obj.matrix_world)
            model.from_mesh(part)
            bpy.data.meshes.remove(part)
            bpy.data.objects.remove(obj, do_unlink=True)
    for (material, tint), model in batches.items():
        mesh = bpy.data.meshes.new("Stage")
        model.to_mesh(mesh)
        model.free()
        mesh.materials.append(material)
        prop = concert.place(mesh, concert.Matrix.Identity(4))
        if tint:
            prop["tint"] = tint


def main():
    OUT.mkdir(exist_ok=True)
    for view in ("stage", "crowd"):
        with Image.open(f"{view}-1920.png") as still:
            still.save(OUT / f"{view}.webp", quality=91)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    env = concert.Concert3D()
    env.reset(seed=0)
    concert.people(env, web=True)
    simplify()
    concert.hall()
    concert.stage()
    concert.rigging()
    bpy.context.view_layer.update()
    batch_stage()
    bpy.ops.export_scene.gltf(
        filepath=str(Path("concert.glb").resolve()), export_extras=True,
        export_image_format="WEBP", export_image_quality=84, export_animations=False,
        export_copyright="MakeHuman system assets (CC0), Whimsical Bench stage and props",
    )
    details = OUT.parent / "details"
    details.mkdir(exist_ok=True)
    subprocess.run(["npx", "--yes", "gltfpack@0.22.0", "-i", "concert.glb", "-o",
                    str(details / "concert3d.glb"), "-cc", "-kn", "-ke"], check=True)


if __name__ == "__main__":
    main()
    # The bpy wheel can crash on macOS during Python teardown after exporting.
    os._exit(0)
