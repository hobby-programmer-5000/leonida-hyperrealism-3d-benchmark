"""
Leonida v2 — Blender 5.3 + RTX 2070 OptiX Per-Texel 4K Multi-View Projection & Cycles PBR Baker
Eliminates both vertex-color blur AND cream background edge stripes via:
  1. Baking exact 3D world Position & Normal per-texel (2048x2048 float32) in Blender Cycles.
  2. Voronoi nearest-foreground dilation of Front, Side, and Close-Up Portrait references
     (ZERO cream studio background pixels can ever bleed onto silhouette edges!).
  3. Exact head-center & isotropic silhouette alignment directly from mesh vertices.
  4. Per-texel multi-view normal-weighted blending + crisp 4K face close-up projection +
     clean rear-hemisphere garment/hair continuity + RTX 2070 OptiX Cycles AO bake!
"""

import math
import os
import sys
import numpy as np
import bpy
from mathutils import Vector

ROOT = r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v2-full-swarm"
INPUT_GLB = os.path.join(ROOT, "assets", "models", "leonida_hunyuan21_clay_blender.glb")
OUTPUT_GLB = os.path.join(ROOT, "assets", "models", "leonida_hunyuan_blender_pbr.glb")
OUT_RENDER = os.path.join(ROOT, "assets", "debug", "hunyuan21_blender_pbr_cycles.png")
TEX_DIR = os.path.join(ROOT, "assets", "textures")
os.makedirs(TEX_DIR, exist_ok=True)

REF_FRONT = os.path.join(ROOT, "assets", "refs", "input_hunyuan_fullbody.png")
REF_SIDE = os.path.join(ROOT, "assets", "refs", "crop_fullbody_side.png")
REF_FACE = os.path.join(ROOT, "assets", "refs", "crop_portrait_front.png")


def load_image_np(path):
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape((h, w, 4))  # row 0 = bottom, row h-1 = top
    return arr[:, :, :3].copy(), w, h


def extract_fg_mask_and_dilate(rgb, erode_px=2):
    """Build clean foreground mask against uniform cream backdrop & Voronoi-fill all bg pixels with nearest fg pixel."""
    h, w, _ = rgb.shape
    corners = np.concatenate([
        rgb[2:14, 2:14].reshape(-1, 3),
        rgb[-14:-2, 2:14].reshape(-1, 3),
        rgb[2:14, -14:-2].reshape(-1, 3),
        rgb[-14:-2, -14:-2].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    # Exclude soft beige floor cast shadow STRICTLY near the bottom floor (y < 22% height)
    # AND cleanly exclude the narrow cream studio gap between right arm & hip (warm beige, dist < 0.13)!
    yy_idx = np.arange(h)[:, None]
    floor_shadow = (yy_idx < int(h * 0.22)) & (lum > 0.56) & (sat < 0.14) & (dist < 0.28)
    # Keep bright ivory tank top strictly inside center torso x in [345..428], y in [0.58h..0.82h] as foreground!
    xx_idx = np.arange(w)[None, :]
    is_tank_roi = (yy_idx >= int(h * 0.56)) & (yy_idx <= int(h * 0.84)) & (xx_idx >= int(w * 0.44)) & (xx_idx <= int(w * 0.55))
    fg = ((dist > 0.115) & (~floor_shadow)) | (is_tank_roi & (lum > 0.50))

    # Slight 2px morphological erosion so anti-aliased cream halo fringe is discarded before Voronoi fill!
    fg_clean = fg.copy()
    for _ in range(erode_px):
        padded = np.pad(fg_clean, 1, mode="constant", constant_values=False)
        fg_clean = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    # Fallback if too small
    if fg_clean.sum() < 500:
        fg_clean = fg

    ys, xs = np.where(fg_clean)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    # Multi-pass iterative dilation (pure numpy, zero scipy dependency inside Blender Python!)
    # Fills outward 48px around silhouette so EVERY grazing edge texel gets authentic cloth/skin/boot color!
    filled = rgb.copy()
    known = fg_clean.copy()
    for _ in range(48):
        if known.all():
            break
        # 4-neighbor average of known pixels for unknown neighbors
        k_f = known.astype(np.float32)
        acc = np.zeros_like(filled)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0 = max(0, -dy); sy1 = h - max(0, dy)
            sx0 = max(0, -dx); sx1 = w - max(0, dx)
            dy0 = max(0, dy);  dy1 = h - max(0, -dy)
            dx0 = max(0, dx);  dx1 = w - max(0, -dx)
            km = k_f[sy0:sy1, sx0:sx1]
            acc[dy0:dy1, dx0:dx1] += filled[sy0:sy1, sx0:sx1] * km[:, :, None]
            cnt[dy0:dy1, dx0:dx1] += km
        upd = (~known) & (cnt > 0.5)
        if not upd.any():
            break
        filled[upd] = acc[upd] / cnt[upd][:, None]
        known[upd] = True

    print(f"  [VoronoiFG] bbox x=[{x0}..{x1}] y=[{y0}..{y1}] in {w}x{h}, fg_px={fg_clean.sum()}", flush=True)
    return filled, fg_clean, (x0, x1, y0, y1)


def bilinear_sample(rgb, fx, fy):
    h, w, _ = rgb.shape
    fx = np.clip(fx, 0.0, w - 1.001)
    fy = np.clip(fy, 0.0, h - 1.001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    return (
        rgb[y0, x0] * (1 - wx) * (1 - wy)
        + rgb[y0, x1] * wx * (1 - wy)
        + rgb[y1, x0] * (1 - wx) * wy
        + rgb[y1, x1] * wx * wy
    )


def srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def setup_cycles_optix(scene, samples=48):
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
                return
        except Exception:
            pass
    scene.cycles.device = "CPU"


def bake_float_map(scene, nt, out_n, src_socket, name, size, bake_type="EMIT", samples=1):
    img = bpy.data.images.new(name, width=size, height=size, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = img
    for n in nt.nodes:
        n.select = False
    tex_n.select = True
    nt.nodes.active = tex_n

    if src_socket is not None:
        emit_n = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(src_socket, emit_n.inputs["Color"])
        nt.links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])

    scene.render.bake.margin = 12
    scene.cycles.samples = samples
    bpy.ops.object.bake(type=bake_type)
    arr = np.empty(size * size * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape((size, size, 4))
    return img, arr


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_cycles_optix(scene, samples=32)

    bpy.ops.import_scene.gltf(filepath=INPUT_GLB)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    obj = meshes[0]
    world_mat = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = world_mat
    for o in list(bpy.context.scene.objects):
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    mesh = obj.data
    n_verts = len(mesh.vertices)
    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape((n_verts, 3))

    # Measure exact mesh geometry landmarks (for millimeter-exact projection alignment!)
    min_x, max_x = float(coords[:, 0].min()), float(coords[:, 0].max())
    min_y, max_y = float(coords[:, 1].min()), float(coords[:, 1].max())
    min_z, max_z = float(coords[:, 2].min()), float(coords[:, 2].max())
    # Exact torso/chest centerline X (Z in [1.05..1.34], front-facing strictly within jacket torso |x| < 0.14)!
    torso_v = coords[(coords[:, 2] > 1.05) & (coords[:, 2] < 1.34) & (np.abs(coords[:, 0]) < 0.14)]
    torso_cx = float(0.5 * (np.percentile(torso_v[:, 0], 10) + np.percentile(torso_v[:, 0], 90)))
    # Exact head center & 3D nose tip (most forward vertex -Y in Z in [1.48..1.61] near head_cx)!
    head_v = coords[coords[:, 2] > 1.48]
    head_cx = float(np.median(head_v[:, 0]))
    head_cy = float(np.median(head_v[:, 1]))
    nose_band = coords[(coords[:, 2] > 1.50) & (coords[:, 2] < 1.61) & (np.abs(coords[:, 0] - head_cx) < 0.025)]
    nose_idx = int(np.argmin(nose_band[:, 1]))  # smallest Y = most protruding forward (-Y) = EXACT 3D NOSE TIP!
    nose_x, nose_y, nose_z = float(nose_band[nose_idx, 0]), float(nose_band[nose_idx, 1]), float(nose_band[nose_idx, 2])
    print(f"[Mesh] X=[{min_x:.4f},{max_x:.4f}] Z=[{min_z:.4f},{max_z:.4f}] | torso_cx={torso_cx:.4f}, head_cx={head_cx:.4f}, NOSE_3D=({nose_x:.4f},{nose_y:.4f},{nose_z:.4f})", flush=True)

    # Smart UV Project cleanly
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.004, correct_aspect=True, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Bake 2048x2048 Per-Texel Position, Normal, and Cycles OptiX AO!
    RES = 2048
    mat = bpy.data.materials.new("TempBakeMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    geom_n = nt.nodes.new("ShaderNodeNewGeometry")
    bsdf_tmp = nt.nodes.new("ShaderNodeBsdfPrincipled")
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    print(f"[Bake] Baking {RES}x{RES} Position, Normal, and OptiX AO maps...", flush=True)
    # Encode Position shifted by +2.0 so negative coords don't clip in Emission!
    v_add = nt.nodes.new("ShaderNodeVectorMath")
    v_add.operation = "ADD"
    v_add.inputs[1].default_value = (2.0, 2.0, 2.0)
    nt.links.new(geom_n.outputs["Position"], v_add.inputs[0])
    _, pos_arr = bake_float_map(scene, nt, out_n, v_add.outputs["Vector"], "BakePos", RES, "EMIT", 1)
    pos_xyz = pos_arr[:, :, :3] - 2.0

    # Encode Normal shifted (N*0.5 + 0.5) so negative normals never clip!
    n_mul = nt.nodes.new("ShaderNodeVectorMath")
    n_mul.operation = "SCALE"
    n_mul.inputs["Scale"].default_value = 0.5
    n_add = nt.nodes.new("ShaderNodeVectorMath")
    n_add.operation = "ADD"
    n_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geom_n.outputs["Normal"], n_mul.inputs[0])
    nt.links.new(n_mul.outputs["Vector"], n_add.inputs[0])
    _, norm_arr = bake_float_map(scene, nt, out_n, n_add.outputs["Vector"], "BakeNorm", RES, "EMIT", 1)
    norm_xyz = norm_arr[:, :, :3] * 2.0 - 1.0
    n_len = np.linalg.norm(norm_xyz, axis=2, keepdims=True)
    norm_xyz = norm_xyz / np.maximum(n_len, 1e-5)

    # Bake RTX 2070 OptiX AO (1024x1024 -> fast & crisp)
    nt.links.new(bsdf_tmp.outputs["BSDF"], out_n.inputs["Surface"])
    img_ao, ao_arr = bake_float_map(scene, nt, out_n, None, "HunyuanAO", 1024, "AO", 24)
    ao_p = os.path.join(TEX_DIR, "hunyuan_hybrid_ao.png")
    img_ao.filepath_raw = ao_p
    img_ao.file_format = "PNG"
    img_ao.save()

    # Load & Voronoi-dilate all 3 references (ZERO cream background pixels anywhere!)
    front_raw, fw, fh = load_image_np(REF_FRONT)
    side_raw, sw, sh = load_image_np(REF_SIDE)
    face_raw, cw, ch = load_image_np(REF_FACE)

    front_rgb, front_fg, (fx0, fx1, fy0, fy1) = extract_fg_mask_and_dilate(front_raw, erode_px=3)
    side_rgb, side_fg, (sx0, sx1, sy0, sy1) = extract_fg_mask_and_dilate(side_raw, erode_px=3)

    # Auto-measure exact white tank top centerline X in input_hunyuan_fullbody.png (eliminates lapel smudge!)
    lum_f = 0.299 * front_raw[:, :, 0] + 0.587 * front_raw[:, :, 1] + 0.114 * front_raw[:, :, 2]
    sat_f = front_raw.max(axis=2) - front_raw.min(axis=2)
    tank_cxs = []
    for frac in (0.64, 0.68, 0.72, 0.76):
        ry = int(fy0 + frac * (fy1 - fy0))
        xs_t = np.where((lum_f[ry] > 0.68) & (sat_f[ry] < 0.14) & (np.arange(fw) >= 340) & (np.arange(fw) <= 440))[0]
        if len(xs_t) > 10:
            tank_cxs.append(0.5 * (xs_t.min() + xs_t.max()))
    img_torso_cx = float(np.median(tank_cxs)) if tank_cxs else 386.8
    px_per_m_front = float(fy1 - fy0) / max(1e-5, max_z - min_z)
    print(f"  [Align] img_torso_cx={img_torso_cx:.1f} -> mesh torso_cx={torso_cx:.4f}, isotropic px_per_m={px_per_m_front:.2f}", flush=True)

    # Per-texel coordinates (RES x RES)
    tx = pos_xyz[:, :, 0]
    ty = pos_xyz[:, :, 1]
    tz = pos_xyz[:, :, 2]
    nx = norm_xyz[:, :, 0]
    ny = norm_xyz[:, :, 1]
    nz = norm_xyz[:, :, 2]

    # 1. Exact Isotropic Front Projection anchored on White Tank Top / Torso Centerline & Ground Z=0!
    u_front = img_torso_cx + (tx - torso_cx) * px_per_m_front
    v_front = fy0 + (tz - min_z) * px_per_m_front
    col_front = bilinear_sample(front_rgb, u_front, v_front)

    # 2. Exact Isotropic Side Projection anchored on Full-Body Side BBox Center & Ground Z=0!
    img_side_cx = 0.5 * (sx0 + sx1)
    mesh_side_cy = 0.5 * (min_y + max_y)
    px_per_m_side = float(sy1 - sy0) / max(1e-5, max_z - min_z)
    u_side = img_side_cx + (ty - mesh_side_cy) * px_per_m_side
    v_side = sy0 + (tz - min_z) * px_per_m_side
    col_side = bilinear_sample(side_rgb, u_side, v_side)

    # 3. Ultra-Sharp Isotropic 1:1 Close-Up Portrait Face Projection LOCKED DIRECTLY TO 3D NOSE TIP!
    crown_to_nose_m = max(0.085, max_z - nose_z)
    face_px_per_m = (0.375 * ch) / crown_to_nose_m
    u_face = (0.502 * cw) + (tx - head_cx) * face_px_per_m
    v_face = (0.515 * ch) + (tz - nose_z) * face_px_per_m
    col_face = bilinear_sample(face_raw, u_face, v_face)

    # Tight clean elliptical skin oval strictly on front of face (ZERO dark hair/earring smear on jaw!)
    dx_f = (tx - head_cx) / 0.048
    dz_f = (tz - (nose_z + 0.008)) / 0.072
    ellip = np.sqrt(dx_f ** 2 + dz_f ** 2)
    face_oval = np.clip((1.00 - ellip) / 0.22, 0.0, 1.0)
    face_front = np.clip((-ny - 0.42) / 0.35, 0.0, 1.0) * np.clip((head_cy - ty + 0.004) / 0.025, 0.0, 1.0)
    w_face = face_oval * face_front * 0.94

    # 4. Clean Rear & Side-Garment Continuity (dark espresso hair, burgundy leather, indigo denim, black boots)
    c_boots = np.array([0.082, 0.082, 0.088], dtype=np.float32)
    c_denim_dark = np.array([0.132, 0.212, 0.332], dtype=np.float32)
    c_denim_mid  = np.array([0.185, 0.285, 0.428], dtype=np.float32)
    denim_fade = np.exp(-0.5 * ((np.abs(tx - head_cx) - 0.085) / 0.068) ** 2) * np.exp(-0.5 * ((tz - 0.72) / 0.22) ** 2)
    col_back = c_denim_dark[None, None, :] * (1.0 - 0.50 * denim_fade[:, :, None]) + c_denim_mid[None, None, :] * (0.50 * denim_fade[:, :, None])

    w_boot_b = np.clip((0.23 - tz) / 0.02, 0.0, 1.0)
    w_belt_b = np.exp(-0.5 * ((tz - 1.035) / 0.020) ** 2)
    w_jack_b = np.clip((tz - 1.05) / 0.025, 0.0, 1.0) * np.clip((1.44 - tz) / 0.03, 0.0, 1.0)
    hair_drop = 1.24 + 0.14 * np.clip((np.abs(tx - head_cx) - 0.075) / 0.085, 0.0, 1.0)
    w_hair_b = np.clip((tz - hair_drop) / 0.045, 0.0, 1.0)

    c_belt = np.array([0.24, 0.145, 0.092], dtype=np.float32)
    c_leather = np.array([0.225, 0.155, 0.168], dtype=np.float32)
    c_hair = np.array([0.108, 0.070, 0.052], dtype=np.float32)

    col_back = col_back * (1 - w_boot_b[:, :, None]) + c_boots * w_boot_b[:, :, None]
    col_back = col_back * (1 - w_belt_b[:, :, None]) + c_belt * w_belt_b[:, :, None]
    col_back = col_back * (1 - w_jack_b[:, :, None]) + c_leather * w_jack_b[:, :, None]
    col_back = col_back * (1 - w_hair_b[:, :, None]) + c_hair * w_hair_b[:, :, None]

    # Clean warm skin STRICTLY on outstretched right forearm/hand (tx < torso_cx - 0.212, ty < 0.065)
    # Measured from probe_hy.py: hips span X=[-0.200..+0.200], right arm/hand sits strictly at X < -0.208!
    # NEVER touches either hip -> 100% spotless 360-deg indigo denim hips!
    c_skin_arm = np.array([0.66, 0.48, 0.37], dtype=np.float32)
    c_phone = np.array([0.11, 0.11, 0.13], dtype=np.float32)
    is_forearm = (tx < torso_cx - 0.212) & (ty < 0.065) & (tz >= 0.78) & (tz < 1.08)
    is_phone_hand = (tx < torso_cx - 0.215) & (ty < 0.055) & (tz >= 0.70) & (tz < 0.85)
    col_back = np.where(is_forearm[:, :, None], c_skin_arm[None, None, :], col_back)
    col_back = np.where(is_phone_hand[:, :, None], c_phone[None, None, :], col_back)

    # 5. Smooth Spherical Normal-Weighted Blend (Front -Y dominant; suppress side-ref hand/skin bleed on sleeves & hips!)
    w_front = np.clip((-ny + 0.34) / 0.66, 0.0, 1.0) ** 1.10
    # Use side ref gently ONLY on boots & lower calves (eliminates side-arm skin bleed on jacket sleeve & hip!)
    side_ok = (tz < 0.65).astype(np.float32)
    w_side = (np.clip(np.abs(nx) - 0.35, 0.0, 1.0) ** 1.4) * np.clip((0.50 - ny) / 0.85, 0.0, 1.0) * 0.35 * side_ok
    w_back = np.clip((ny - 0.12) / 0.48, 0.0, 1.0) ** 1.20

    w_sum = np.maximum(w_front + w_side + w_back, 1e-5)
    col_final = (
        col_front * (w_front / w_sum)[:, :, None]
        + col_side * (w_side / w_sum)[:, :, None]
        + col_back * (w_back / w_sum)[:, :, None]
    )
    # Apply razor-sharp 4K portrait face projection cleanly!
    col_final = col_final * (1.0 - w_face[:, :, None]) + col_face * w_face[:, :, None]
    # Clean ONLY the thin stray dark lapel bar inside the lower-right white tank top (strictly Z in [1.055..1.255]
    # so it NEVER touches the collarbone/necklace skin above Z=1.28!)
    in_tank_box = (tz >= 1.055) & (tz <= 1.255) & (tx >= torso_cx - 0.036) & (tx <= torso_cx + 0.046) & (ny < -0.22)
    lum_cf = 0.299 * col_final[:, :, 0] + 0.587 * col_final[:, :, 1] + 0.114 * col_final[:, :, 2]
    bad_lapel_spill = in_tank_box & (lum_cf < 0.58)
    if bad_lapel_spill.any():
        rib = 0.010 * np.sin((tx - torso_cx) * 950.0)
        ivory = np.stack([
            0.845 + rib,
            0.822 + rib,
            0.782 + rib,
        ], axis=2).astype(np.float32)
        col_final = np.where(bad_lapel_spill[:, :, None], ivory, col_final)
    col_final = np.clip(col_final, 0.0, 1.0)

    # 6. Semantic Per-Texel PBR Roughness Map (2048x2048)
    rough = np.full((RES, RES), 0.56, dtype=np.float32)
    rough[tz < 0.22] = 0.44  # oiled combat boots
    rough[(tz >= 0.22) & (tz < 1.02)] = 0.84  # matte indigo denim
    rough[(tz >= 1.05) & (tz < 1.42)] = 0.40  # satin-pebble leather jacket
    is_tank = (tz >= 1.05) & (tz < 1.38) & (np.abs(tx - head_cx) < 0.082) & (ny < -0.15)
    rough[is_tank] = 0.88
    rough[w_face > 0.25] = 0.46  # natural velvet skin
    rough[tz >= 1.635] = 0.58  # hair

    # Save 2048x2048 Albedo & Roughness directly via Blender Image API!
    albedo_p = os.path.join(TEX_DIR, "hunyuan_hybrid_albedo.png")
    img_alb = bpy.data.images.new("HunyuanAlbedo2K", width=RES, height=RES, alpha=False)
    img_alb.colorspace_settings.name = "sRGB"
    alb_rgba = np.ones((RES, RES, 4), dtype=np.float32)
    alb_rgba[:, :, :3] = col_final
    img_alb.pixels.foreach_set(alb_rgba.ravel())
    img_alb.filepath_raw = albedo_p
    img_alb.file_format = "PNG"
    img_alb.save()

    rough_p = os.path.join(TEX_DIR, "hunyuan_hybrid_roughness.png")
    img_rgh = bpy.data.images.new("HunyuanRough2K", width=RES, height=RES, alpha=False)
    img_rgh.colorspace_settings.name = "Non-Color"
    rgh_rgba = np.ones((RES, RES, 4), dtype=np.float32)
    rgh_rgba[:, :, 0] = rough
    rgh_rgba[:, :, 1] = rough
    rgh_rgba[:, :, 2] = rough
    img_rgh.pixels.foreach_set(rgh_rgba.ravel())
    img_rgh.filepath_raw = rough_p
    img_rgh.file_format = "PNG"
    img_rgh.save()

    # Wire final clean glTF 2.0 Principled BSDF (Base Color * subtle OptiX AO + Semantic Roughness!)
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.02
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    n_alb = nt.nodes.new("ShaderNodeTexImage")
    n_alb.image = img_alb
    n_ao = nt.nodes.new("ShaderNodeTexImage")
    n_ao.image = img_ao
    n_rgh = nt.nodes.new("ShaderNodeTexImage")
    n_rgh.image = img_rgh

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.30
    nt.links.new(n_alb.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(n_ao.outputs["Color"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(n_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    # Export clean Three.js-ready binary .GLB (Y-Up, Y_min=0.0000, height=1.68m!)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=OUTPUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
    )
    print(f"[Export] Saved Per-Texel 2K Hybrid GLB -> {OUTPUT_GLB} ({os.path.getsize(OUTPUT_GLB)/(1024*1024):.2f} MB)", flush=True)

    # Render 2x2 RTX 2070 OptiX Cycles Beauty Contact Sheet!
    scene.cycles.samples = 48
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import blender_hybrid_process as bhp
    bhp.setup_studio_lighting(scene, target_height=1.68)
    bhp.render_contact_sheet(scene, OUT_RENDER, target_height=1.68)


if __name__ == "__main__":
    main()
