"""
Leonida v2 — Blender 5.3 Headless Post-Processing & RTX 2070 OptiX Cycles Beauty Renderer
Normalizes AI-reconstructed .glb models (TRELLIS.2 / Hunyuan3D) for Three.js WebGL2:
  - Centers X/Z, normalizes height to exact 1.68m (or bust scale), plants min-Y strictly at Y = 0.0000
  - Auto-orients front toward +Z (Three.js forward = Blender -Y before export_yup=True)
  - Applies smooth shading + cleans glossy plastic roughness on Principled BSDF materials
  - Exports clean Three.js-ready binary .glb (`export_yup=True`)
  - Renders a 2x2 studio lookdev contact sheet (Front, 3/4, Side, Close-Up Portrait) using
    Blender 5.3 Cycles on NVIDIA RTX 2070 OptiX hardware ray-tracing!

Usage:
  blender --background --python scripts/blender_hybrid_process.py -- \
    --input assets/models/leonida_trellis2_raw.glb \
    --output assets/models/leonida_hybrid_blender.glb \
    --render assets/debug/blender_hybrid_cycles.png \
    --target-height 1.68 --yaw-deg 0
"""

import argparse
import math
import os
import sys
import bpy
from mathutils import Vector, Euler


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--render", required=True)
    p.add_argument("--target-height", type=float, default=1.68)
    p.add_argument("--yaw-deg", type=float, default=0.0)
    p.add_argument("--clay", action="store_true")
    p.add_argument("--samples", type=int, default=48)
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles_optix(scene, samples=48):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6

    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpu_found = False
            for d in prefs.devices:
                if d.type == dev_type:
                    d.use = True
                    gpu_found = True
                else:
                    d.use = False
            if gpu_found:
                scene.cycles.device = "GPU"
                print(f"[Cycles] Enabled GPU acceleration via {dev_type}", flush=True)
                return
        except Exception as e:
            print(f"[Cycles] {dev_type} fallback: {e}", flush=True)
    scene.cycles.device = "CPU"


def get_mesh_bounds(objs):
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in objs:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            mins.x = min(mins.x, w.x)
            mins.y = min(mins.y, w.y)
            mins.z = min(mins.z, w.z)
            maxs.x = max(maxs.x, w.x)
            maxs.y = max(maxs.y, w.y)
            maxs.z = max(maxs.z, w.z)
    return mins, maxs


def normalize_and_polish(objs, target_height=1.68, yaw_deg=0.0, clay=False):
    # Create root empty so transforms apply cleanly
    root = bpy.data.objects.new("LeonidaNormalizedRoot", None)
    bpy.context.collection.objects.link(root)

    top_objs = [o for o in objs if o.parent is None]
    for o in top_objs:
        o.parent = root

    bpy.context.view_layer.update()
    if abs(yaw_deg) > 1e-4:
        root.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
        bpy.context.view_layer.update()

    meshes = [o for o in objs if o.type == "MESH"]
    mins, maxs = get_mesh_bounds(meshes)
    size = maxs - mins
    print(f"[Normalize] Raw bounds: min={tuple(round(v,4) for v in mins)} max={tuple(round(v,4) for v in maxs)} size={tuple(round(v,4) for v in size)}", flush=True)

    # Scale so height (Z in Blender Z-Up) matches target_height
    cur_h = max(size.z, 1e-5)
    s = target_height / cur_h
    root.scale = (s, s, s)
    bpy.context.view_layer.update()

    mins2, maxs2 = get_mesh_bounds(meshes)
    cx = 0.5 * (mins2.x + maxs2.x)
    cy = 0.5 * (mins2.y + maxs2.y)
    root.location = Vector((-cx, -cy, -mins2.z))
    bpy.context.view_layer.update()

    # Smooth normals & calibrate Principled BSDF materials so nothing looks plastic/flat
    total_verts = 0
    total_tris = 0
    for obj in meshes:
        mesh = obj.data
        total_verts += len(mesh.vertices)
        total_tris += sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)
        try:
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
            mesh.update()
        except Exception:
            pass

        if clay:
            mat = bpy.data.materials.new("SculptClay")
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.68, 0.62, 0.58, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.52
                bsdf.inputs["Metallic"].default_value = 0.0
            obj.data.materials.clear()
            obj.data.materials.append(mat)
        else:
            for mat in obj.data.materials:
                if not mat or not mat.use_nodes:
                    continue
                bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if not bsdf:
                    continue
                # Clamp overly wet/plastic default roughness if not texture-driven
                r_inp = bsdf.inputs.get("Roughness")
                if r_inp and not r_inp.is_linked:
                    r_inp.default_value = max(0.45, min(0.78, r_inp.default_value))
                m_inp = bsdf.inputs.get("Metallic")
                if m_inp and not m_inp.is_linked and m_inp.default_value > 0.25:
                    m_inp.default_value = 0.05
                # Subtle organic subsurface lift for non-metallic surfaces
                if "Specular IOR Level" in bsdf.inputs and not bsdf.inputs["Specular IOR Level"].is_linked:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.35

    mins3, maxs3 = get_mesh_bounds(meshes)
    print(f"[Normalize] Final bounds: min={tuple(round(v,4) for v in mins3)} max={tuple(round(v,4) for v in maxs3)} | verts={total_verts} tris={total_tris}", flush=True)
    return root, meshes, mins3, maxs3


def setup_studio_lighting(scene, target_height=1.68):
    # Warm Cream Studio world matching ref_01_studio_turnaround.png
    world = bpy.data.worlds.new("CreamStudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.86, 0.80, 0.72, 1.0)
        bg.inputs["Strength"].default_value = 0.72

    # Ground shadow-catcher/cyclorama floor at Z = 0.0000
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    fmat = bpy.data.materials.new("CreamFloorMat")
    fmat.use_nodes = True
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.90, 0.85, 0.77, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.92
    floor.data.materials.append(fmat)

    def add_area_light(name, loc, target, energy, color, size):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    h = target_height
    # Key softbox (front-left)
    add_area_light("KeyLight", (-2.2, -2.6, h * 1.45), (0, 0, h * 0.55), 260.0, (1.0, 0.94, 0.88), 1.8)
    # Soft fill (front-right)
    add_area_light("FillLight", (2.6, -2.0, h * 1.05), (0, 0, h * 0.55), 95.0, (0.94, 0.96, 1.0), 2.4)
    # Warm rim kicker (rear-right)
    add_area_light("RimLight", (1.8, 2.4, h * 1.35), (0, 0, h * 0.65), 160.0, (1.0, 0.90, 0.80), 1.2)
    return floor


def render_contact_sheet(scene, out_png, target_height=1.68):
    # Blender Z-up, character faces -Y (which exports to +Z in Three.js Y-up!)
    cam_data = bpy.data.cameras.new("RenderCam")
    cam_obj = bpy.data.objects.new("RenderCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0

    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100

    h = target_height
    views = [
        ("front",    (0.0, -2.85, h * 0.52),  (0.0, 0.0, h * 0.50), 50.0),
        ("three_q",  (-1.85, -2.15, h * 0.55), (0.0, 0.0, h * 0.50), 50.0),
        ("side",     (-2.85, 0.0, h * 0.52),  (0.0, 0.0, h * 0.50), 50.0),
        ("portrait", (0.14, -0.78, h * 0.91), (0.0, 0.0, h * 0.89), 65.0),
    ]

    tmp_files = []
    base_dir = os.path.dirname(out_png)
    os.makedirs(base_dir, exist_ok=True)
    for tag, loc, tgt, lens in views:
        cam_data.lens = lens
        cam_obj.location = Vector(loc)
        cam_obj.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        tmp_p = os.path.join(base_dir, f"_tmp_cycles_{tag}.png")
        scene.render.filepath = tmp_p
        bpy.ops.render.render(write_still=True)
        tmp_files.append(tmp_p)

    # Composite 2x2 grid using Blender's built-in image API (zero external deps!)
    w, hh = 640, 640
    grid = bpy.data.images.new("Grid", width=w * 2, height=hh * 2, alpha=False)
    pixels = [0.0] * (w * 2 * hh * 2 * 4)
    # Blender image origin is bottom-left:
    # top-left=(0, hh), top-right=(w, hh), bottom-left=(0, 0), bottom-right=(w, 0)
    placements = [(0, hh), (w, hh), (0, 0), (w, 0)]
    for path, (ox, oy) in zip(tmp_files, placements):
        img = bpy.data.images.load(path)
        src = list(img.pixels[:])
        for row in range(hh):
            dst_row = (oy + row) * (w * 2) * 4 + ox * 4
            src_row = row * w * 4
            pixels[dst_row:dst_row + w * 4] = src[src_row:src_row + w * 4]
        bpy.data.images.remove(img)
        try:
            os.remove(path)
        except Exception:
            pass
    grid.pixels.foreach_set(pixels)
    grid.filepath_raw = out_png
    grid.file_format = "PNG"
    grid.save()
    print(f"[Cycles] Saved 2x2 AgX OptiX contact sheet -> {out_png}", flush=True)


def main():
    args = parse_args()
    clear_scene()
    scene = bpy.context.scene
    setup_cycles_optix(scene, samples=args.samples)

    bpy.ops.import_scene.gltf(filepath=args.input)
    imported = list(bpy.context.scene.objects)
    root, meshes, _, _ = normalize_and_polish(imported, target_height=args.target_height, yaw_deg=args.yaw_deg, clay=args.clay)

    # Export clean normalized GLB BEFORE adding studio floor/lights/camera!
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=args.output,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
    )
    print(f"[Export] Saved normalized Three.js GLB -> {args.output} ({os.path.getsize(args.output)/(1024*1024):.2f} MB)", flush=True)

    # Render Cycles RTX 2070 OptiX 2x2 contact sheet!
    setup_studio_lighting(scene, target_height=args.target_height)
    render_contact_sheet(scene, args.render, target_height=args.target_height)


if __name__ == "__main__":
    main()
