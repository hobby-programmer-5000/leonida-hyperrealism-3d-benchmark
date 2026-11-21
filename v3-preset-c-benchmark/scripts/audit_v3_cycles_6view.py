"""
Leonida V3 — Standardized Gate 5.5 6-View 360° OptiX Cycles AgX Audit Renderer
Renders an identical 3x2 contact sheet (1920x1280) for ANY V3 character scene:
  Top Row:    [1] Front Full (0°)      | [2] 3/4 Front (35°)      | [3] Portrait Macro (0°)
  Bottom Row: [4] Side Profile (90°)   | [5] 180° Back Neck/Hair  | [6] 180° Back Hips/Jeans

Can be imported (`import audit_v3_cycles_6view as audit6; audit6.render_audit_6view(scene, out_path)`)
OR run standalone on any .glb:
    python scripts/run_blender_locked.py scripts/audit_v3_cycles_6view.py -- <input.glb> <output.png>
"""

import math
import os
import sys
import numpy as np
import bpy
from mathutils import Vector


def setup_optix_agx_studio(scene, target_height=1.68, samples=40):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            ok = False
            for d in prefs.devices:
                if d.type == dev_type:
                    d.use = True
                    ok = True
                else:
                    d.use = False
            if ok:
                scene.cycles.device = "GPU"
                break
        except Exception:
            pass

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    scene.view_settings.exposure = 0.05

    # Clean warm-neutral studio cyclorama world
    world = bpy.data.worlds.new("V3StudioWorld")
    scene.world = world
    world.use_nodes = True
    wn = world.node_tree.nodes
    wn.clear()
    wout = wn.new("ShaderNodeOutputWorld")
    wbg = wn.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.48, 0.45, 0.42, 1.0)
    wbg.inputs["Strength"].default_value = 0.85
    world.node_tree.links.new(wbg.outputs["Background"], wout.inputs["Surface"])

    # Remove old studio lights/floor if re-running
    for o in list(bpy.context.scene.objects):
        if o.name.startswith("_V3Audit"):
            bpy.data.objects.remove(o, do_unlink=True)

    # Seamless studio floor
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "_V3AuditFloor"
    fmat = bpy.data.materials.new("_V3AuditFloorMat")
    fmat.use_nodes = True
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if fbsdf:
        fbsdf.inputs["Base Color"].default_value = (0.72, 0.68, 0.63, 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.88
    floor.data.materials.append(fmat)

    def add_area(name, loc, target, energy, size, color):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        d = Vector(target) - lo.location
        lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return lo

    # Balanced 4-point beauty lighting (front key + soft fill + rear 180° rim/audit fill so rear views are crisp!)
    add_area("_V3AuditKey",  (1.55, -2.10, 2.25), (0.0, 0.0, 1.05), 145.0, 1.4, (1.00, 0.96, 0.90))
    add_area("_V3AuditFill", (-1.85, -1.75, 1.65), (0.0, 0.0, 1.00), 75.0, 1.8, (0.90, 0.94, 1.00))
    add_area("_V3AuditRimL", (-1.40,  2.20, 2.15), (0.0, 0.0, 1.05), 95.0, 1.5, (1.00, 0.94, 0.88))
    add_area("_V3AuditRimR", ( 1.40,  2.20, 1.65), (0.0, 0.0, 0.95), 85.0, 1.6, (0.92, 0.95, 1.00))


def render_audit_6view(scene, out_path, target_height=1.68, tile_size=640):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cam_data = bpy.data.cameras.new("_V3AuditCam")
    cam_obj = bpy.data.objects.new("_V3AuditCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.resolution_x = tile_size
    scene.render.resolution_y = tile_size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Blender Z-Up character faces -Y!
    views = [
        ("front_full", (0.00, -3.10, 0.94), (0.00, 0.00, 0.86), 55.0),
        ("front_34",   (1.55, -2.68, 0.96), (0.00, 0.00, 0.86), 55.0),
        ("port_macro", (0.00, -0.78, 1.54), (0.00, 0.00, 1.53), 72.0),
        ("side_90",    (2.95,  0.00, 0.94), (0.00, 0.00, 0.86), 55.0),
        ("back_neck",  (0.00,  0.96, 1.44), (0.00, 0.00, 1.42), 62.0),
        ("back_hips",  (0.00,  1.22, 0.92), (0.00, 0.00, 0.90), 58.0),
    ]

    tmp_dir = os.path.dirname(os.path.abspath(out_path))
    tiles = []
    for tag, loc, tgt, lens in views:
        cam_obj.location = Vector(loc)
        cam_data.lens = lens
        d = Vector(tgt) - cam_obj.location
        cam_obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        p = os.path.join(tmp_dir, f"_tmp_v3a6_{tag}.png")
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(p, check_existing=False)
        arr = np.empty(tile_size * tile_size * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        tiles.append(arr.reshape((tile_size, tile_size, 4)).copy())
        bpy.data.images.remove(img)
        try:
            os.remove(p)
        except OSError:
            pass

    # Assemble 3x2 contact sheet (Blender bottom-up: row 0 = bottom row [3,4,5], row 1 = top row [0,1,2])
    top_row = np.concatenate([tiles[0], tiles[1], tiles[2]], axis=1)
    bot_row = np.concatenate([tiles[3], tiles[4], tiles[5]], axis=1)
    sheet = np.concatenate([bot_row, top_row], axis=0)
    sh, sw, _ = sheet.shape
    out_img = bpy.data.images.new("_V3AuditSheet", width=sw, height=sh, alpha=False)
    out_img.pixels.foreach_set(np.clip(sheet, 0.0, 1.0).ravel())
    out_img.filepath_raw = out_path
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    print(f"[V3Audit6] Saved standardized 3x2 360-deg OptiX Cycles sheet -> {out_path} ({sw}x{sh})", flush=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        print("Usage: blender --background --python audit_v3_cycles_6view.py -- <input.glb> <output.png>")
        sys.exit(1)
    in_glb, out_png = argv[0], argv[1]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=in_glb)
    setup_optix_agx_studio(bpy.context.scene, samples=36)
    render_audit_6view(bpy.context.scene, out_png, tile_size=640)
