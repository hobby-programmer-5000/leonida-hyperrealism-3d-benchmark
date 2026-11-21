"""
Leonida v2 — 6-View RTX 2070 OptiX Cycles AgX Visual Audit Renderer
Captures Front, 3/4, Back Upper/Collar/Hair, Back Hips/Jeans, Front Portrait+Neck, and 3/4 Portrait
into a crisp 3x2 contact sheet so EVERY 360-deg angle (front, back, hips, neck, hairline) is verified!
"""

import os
import math
import numpy as np
import bpy
from mathutils import Vector


def render_audit_6view(scene, out_path, target_height=1.68, tile_size=640):
    scene.render.resolution_x = tile_size
    scene.render.resolution_y = tile_size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    cam_data = bpy.data.cameras.new("AuditCam6")
    cam_data.lens = 58
    cam_obj = bpy.data.objects.new("AuditCam6", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    views = [
        # (name, cam_pos, target, lens)
        ("front_full",  (0.0, -3.15, target_height * 0.52),  (0.0, 0.0, target_height * 0.50),  55),
        ("three_q",     (1.55, -2.70, target_height * 0.54), (0.0, 0.0, target_height * 0.50),  55),
        ("back_neck",   (0.0,  1.20, target_height * 0.84),  (0.0, 0.0, target_height * 0.83),  65),
        ("back_hips",   (0.0,  1.35, target_height * 0.54),  (0.0, 0.0, target_height * 0.54),  62),
        ("port_front",  (0.0, -0.92, target_height * 0.89),  (0.0, 0.0, target_height * 0.875), 75),
        ("port_34",     (0.46, -0.82, target_height * 0.90), (0.0, 0.0, target_height * 0.885), 75),
    ]

    tiles = []
    tmp_dir = os.path.dirname(out_path)
    for name, loc, tgt, lens in views:
        cam_data.lens = lens
        cam_obj.location = Vector(loc)
        direction = Vector(tgt) - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        tmp_p = os.path.join(tmp_dir, f"_tmp_a6_{name}.png")
        scene.render.filepath = tmp_p
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(tmp_p, check_existing=False)
        arr = np.empty(tile_size * tile_size * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        tiles.append(arr.reshape((tile_size, tile_size, 4)))
        bpy.data.images.remove(img)

    # Assemble 3 columns x 2 rows (1920 x 1280) — bottom-up in Blender image buffer!
    grid = np.zeros((tile_size * 2, tile_size * 3, 4), dtype=np.float32)
    # Top row (rows tile_size..2*tile_size): front_full, three_q, port_front
    grid[tile_size:, 0:tile_size]               = tiles[0]
    grid[tile_size:, tile_size:2*tile_size]     = tiles[1]
    grid[tile_size:, 2*tile_size:3*tile_size]   = tiles[4]
    # Bottom row (rows 0..tile_size): back_neck, back_hips, port_34
    grid[0:tile_size, 0:tile_size]              = tiles[2]
    grid[0:tile_size, tile_size:2*tile_size]    = tiles[3]
    grid[0:tile_size, 2*tile_size:3*tile_size]  = tiles[5]

    out_img = bpy.data.images.new("Audit6Sheet", width=tile_size * 3, height=tile_size * 2, alpha=True)
    out_img.pixels.foreach_set(grid.ravel())
    out_img.filepath_raw = out_path
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    print(f"[Audit6] Saved 3x2 360-deg OptiX Cycles sheet -> {out_path}", flush=True)
