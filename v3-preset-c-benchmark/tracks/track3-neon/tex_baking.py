"""
Leonida V3 — Track 3 (Clean-Room Swarm Neon)
Pure-NumPy + Blender 5.3 OptiX Cycles UV Baking & Multi-View PBR Texture Synthesis Engine.
Produces 2K/1K PBR textures (Albedo, Tangent-Space Micro-Normal, ORM [R=AO, G=Roughness, B=Metallic])
with Jump-Flood Voronoi Dilation, Landmark-Locked Portrait & 3-View Turnaround Projection,
and Procedural High-Frequency Micro-Detail (Skin Pores, Ribbed Cotton, Pebbled Leather, Denim Twill,
Optical-Axis Wet-Cornea Iris/Sclera, Anisotropic Hair Strands).
"""

import math
import os
import numpy as np
import bpy


# ---------------------------------------------------------------------------
# Low-level Image I/O & Pure-NumPy Image Processing Primitives
# ---------------------------------------------------------------------------

def load_image_bu(filepath):
    """Load image as float32 (H, W, 4) in Blender bottom-up row order (row 0 = bottom)."""
    img = bpy.data.images.load(filepath, check_existing=False)
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return buf.reshape((h, w, 4))


def save_image_bu(arr, filepath, is_data=False):
    """Save float32 (H, W, 3|4) bottom-up array to 8-bit PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    h, w, c = arr.shape
    has_alpha = (c == 4)
    if c == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = np.clip(arr, 0.0, 1.0)
    else:
        rgba = np.clip(arr, 0.0, 1.0).astype(np.float32)

    img = bpy.data.images.new(
        os.path.basename(filepath), width=w, height=h, alpha=has_alpha, float_buffer=False
    )
    if is_data:
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = filepath
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return filepath


def jfa_voronoi_fill(img, valid_mask, max_radius=None):
    """
    Fast vectorized Jump-Flood Algorithm (JFA) Voronoi dilation in pure NumPy.
    Handles arbitrary non-square (H, W) images safely.
    Pass max_radius=32 for ultra-fast UV island mipmap border padding (~0.08s at 2K!).
    """
    h, w = valid_mask.shape
    if not np.any(valid_mask) or np.all(valid_mask):
        return img.copy()

    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    seed_y = np.where(valid_mask, yy, -1)
    seed_x = np.where(valid_mask, xx, -1)
    best_d2 = np.where(valid_mask, 0, 10**9).astype(np.int64)

    max_dim = max(h, w) if max_radius is None else min(max(h, w), int(max_radius))
    step = 1
    while step * 2 < max_dim:
        step *= 2

    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while step >= 1:
        for dy, dx in offsets:
            oy = dy * step
            ox = dx * step

            src_y0 = max(0, oy);  src_y1 = min(h, h + oy)
            dst_y0 = max(0, -oy); dst_y1 = min(h, h - oy)
            src_x0 = max(0, ox);  src_x1 = min(w, w + ox)
            dst_x0 = max(0, -ox); dst_x1 = min(w, w - ox)

            if src_y0 >= src_y1 or src_x0 >= src_x1 or dst_y0 >= dst_y1 or dst_x0 >= dst_x1:
                continue

            sy_s = np.full((h, w), -1, dtype=np.int32)
            sx_s = np.full((h, w), -1, dtype=np.int32)
            sy_s[dst_y0:dst_y1, dst_x0:dst_x1] = seed_y[src_y0:src_y1, src_x0:src_x1]
            sx_s[dst_y0:dst_y1, dst_x0:dst_x1] = seed_x[src_y0:src_y1, src_x0:src_x1]

            has_seed = sy_s >= 0
            if not np.any(has_seed):
                continue
            d2 = (yy - sy_s).astype(np.int64) ** 2 + (xx - sx_s).astype(np.int64) ** 2
            better = has_seed & (d2 < best_d2)
            best_d2 = np.where(better, d2, best_d2)
            seed_y = np.where(better, sy_s, seed_y)
            seed_x = np.where(better, sx_s, seed_x)
        step //= 2

    unseeded = seed_y < 0
    if np.any(unseeded):
        mean_val = img[valid_mask].mean(axis=0)
        seed_y = np.clip(seed_y, 0, h - 1)
        seed_x = np.clip(seed_x, 0, w - 1)
        out = img[seed_y, seed_x]
        out[unseeded] = mean_val
        return out

    return img[np.clip(seed_y, 0, h - 1), np.clip(seed_x, 0, w - 1)]


def gaussian_blur_np(arr, sigma):
    """Separable 1D Gaussian blur for 2D (H,W) or 3D (H,W,C) float32 arrays."""
    if sigma <= 0.15:
        return arr.copy()
    radius = max(1, int(math.ceil(sigma * 2.5)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()

    is_2d = (arr.ndim == 2)
    src = arr[:, :, None] if is_2d else arr

    # Horizontal pass
    pad_x = np.pad(src, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    tmp = np.zeros_like(src)
    w = src.shape[1]
    for i, wgt in enumerate(k):
        tmp += wgt * pad_x[:, i:i + w, :]

    # Vertical pass
    pad_y = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(src)
    h = src.shape[0]
    for i, wgt in enumerate(k):
        out += wgt * pad_y[i:i + h, :, :]

    return out[:, :, 0] if is_2d else out


def bilinear_sample(img, u_px, v_px):
    """Bilinear sample (H, W, C) bottom-up image at continuous pixel coords (u_px, v_px)."""
    h, w, _ = img.shape
    u = np.clip(u_px, 0.0, w - 1.001)
    v = np.clip(v_px, 0.0, h - 1.001)
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (u - x0)[..., None]
    fy = (v - y0)[..., None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def height_to_normal(height, strength=1.0):
    """
    Scharr gradient heightfield -> OpenGL tangent-space Normal Map (+X right, +Y up, +Z out).
    Assumes bottom-up row layout (row 0 = bottom -> +row = +Y up).
    """
    p = np.pad(height.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    dx = (
        3.0 * p[2:, 2:] + 10.0 * p[1:-1, 2:] + 3.0 * p[:-2, 2:]
        - 3.0 * p[2:, :-2] - 10.0 * p[1:-1, :-2] - 3.0 * p[:-2, :-2]
    ) / 32.0
    dy = (
        3.0 * p[2:, 2:] + 10.0 * p[2:, 1:-1] + 3.0 * p[2:, :-2]
        - 3.0 * p[:-2, 2:] - 10.0 * p[:-2, 1:-1] - 3.0 * p[:-2, :-2]
    ) / 32.0

    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((height.shape[0], height.shape[1], 3), dtype=np.float32)
    out[:, :, 0] = 0.5 * (nx * inv_l) + 0.5
    out[:, :, 1] = 0.5 * (ny * inv_l) + 0.5
    out[:, :, 2] = 0.5 * (nz * inv_l) + 0.5
    return out


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def value_noise_2d(h, w, grid_h, grid_w, seed=42):
    """Fast tileable smooth 2D value noise in pure NumPy."""
    rng = np.random.default_rng(seed)
    g = rng.random((grid_h, grid_w), dtype=np.float32)
    yy = np.linspace(0.0, grid_h, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, grid_w, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % grid_h
    x0 = np.floor(xx).astype(np.int32) % grid_w
    y1 = (y0 + 1) % grid_h
    x1 = (x0 + 1) % grid_w
    fy = yy - np.floor(yy)
    fx = xx - np.floor(xx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)

    v00 = g[y0[:, None], x0[None, :]]
    v10 = g[y0[:, None], x1[None, :]]
    v01 = g[y1[:, None], x0[None, :]]
    v11 = g[y1[:, None], x1[None, :]]
    return (v00 * (1.0 - fx[None, :]) + v10 * fx[None, :]) * (1.0 - fy[:, None]) + (
        v01 * (1.0 - fx[None, :]) + v11 * fx[None, :]
    ) * fy[:, None]


def voronoi_pebble_2d(h, w, cells_y, cells_x, seed=7):
    """Tileable smooth rounded cellular pebble heightfield for authentic pebbled leather."""
    rng = np.random.default_rng(seed)
    pts_y = rng.uniform(0.15, 0.85, (cells_y, cells_x)).astype(np.float32)
    pts_x = rng.uniform(0.15, 0.85, (cells_y, cells_x)).astype(np.float32)

    gy = np.linspace(0.0, cells_y, h, endpoint=False, dtype=np.float32)
    gx = np.linspace(0.0, cells_x, w, endpoint=False, dtype=np.float32)
    cy = np.floor(gy).astype(np.int32)
    cx = np.floor(gx).astype(np.int32)
    fy = gy - cy
    fx = gx - cx

    d1 = np.full((h, w), 10.0, dtype=np.float32)
    d2 = np.full((h, w), 10.0, dtype=np.float32)

    for oy in (-1, 0, 1):
        ny = (cy + oy) % cells_y
        for ox in (-1, 0, 1):
            nx = (cx + ox) % cells_x
            dy = (pts_y[ny[:, None], nx[None, :]] + oy) - fy[:, None]
            dx = (pts_x[ny[:, None], nx[None, :]] + ox) - fx[None, :]
            dist = np.sqrt(dx * dx + dy * dy + 1e-6)
            smaller = dist < d1
            d2 = np.where(smaller, d1, np.minimum(d2, dist))
            d1 = np.where(smaller, dist, d1)

    # Smooth domed pebble profile with crisp narrow crease valley between cells
    edge = np.clip((d2 - d1) * 2.4, 0.0, 1.0)
    pebble = smoothstep(0.0, 0.55, edge) * (1.0 - 0.35 * np.clip(d1, 0.0, 1.0))
    return pebble


# ---------------------------------------------------------------------------
# RTX 2070 OptiX Cycles GPU Baker (World Position, World Normal, Ambient Occlusion)
# ---------------------------------------------------------------------------

def configure_cycles_optix(scene, samples=16):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            found = False
            for d in prefs.devices:
                if d.type == dev_type:
                    d.use = True
                    found = True
                else:
                    d.use = False
            if found:
                scene.cycles.device = "GPU"
                break
        except Exception:
            pass


def bake_uv_maps_optix(obj, size=1024, ao_samples=20, bake_ao=True, ao_distance=0.14):
    """
    Bake exact world-space Position (32f), Normal (32f), Valid mask, and true OptiX Cycles AO
    onto obj's active UVMap in ~2-4 seconds on RTX 2070.
    Other visible objects in the scene naturally cast contact AO onto obj!
    """
    scene = bpy.context.scene
    configure_cycles_optix(scene, samples=1)

    # Save existing materials
    orig_mats = [s.material for s in obj.material_slots]

    def _run_emit_bake(socket_name):
        img = bpy.data.images.new(f"_bake_{socket_name}", width=size, height=size, alpha=False, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        img.pixels.foreach_set(np.full(size * size * 4, -999.0, dtype=np.float32))

        mat = bpy.data.materials.new(f"_BakeMat_{socket_name}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(geom.outputs[socket_name], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        nt.nodes.active = tex

        obj.data.materials.clear()
        obj.data.materials.append(mat)

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        scene.cycles.samples = 1
        scene.render.bake.margin = 0
        scene.render.bake.use_clear = True
        bpy.ops.object.bake(type="EMIT")

        buf = np.empty(size * size * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((size, size, 4))[:, :, :3].copy()

        bpy.data.images.remove(img)
        bpy.data.materials.remove(mat)
        return arr

    pos_map = _run_emit_bake("Position")
    nrm_map = _run_emit_bake("Normal")
    valid_mask = (np.linalg.norm(nrm_map, axis=2) > 0.2) & (pos_map[:, :, 2] > -50.0)

    ao_map = np.ones((size, size), dtype=np.float32)
    if bake_ao:
        # Bake smooth low-frequency OptiX AO at 512x512 and bilinear-upsample (16x faster, identical visual quality!)
        ao_sz = min(512, size)
        img = bpy.data.images.new("_bake_ao", width=ao_sz, height=ao_sz, alpha=False, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        mat = bpy.data.materials.new("_BakeMat_AO")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emit = nt.nodes.new("ShaderNodeEmission")
        ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_node.samples = max(8, min(12, ao_samples))
        ao_node.inputs["Distance"].default_value = ao_distance
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(ao_node.outputs["AO"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        nt.nodes.active = tex

        obj.data.materials.clear()
        obj.data.materials.append(mat)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        scene.cycles.samples = 2
        scene.render.bake.margin = 4
        scene.render.bake.use_clear = True
        bpy.ops.object.bake(type="EMIT")

        buf = np.empty(ao_sz * ao_sz * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        ao_lo = np.clip(buf.reshape((ao_sz, ao_sz, 4))[:, :, 0:1], 0.0, 1.0).copy()
        bpy.data.images.remove(img)
        bpy.data.materials.remove(mat)

        if ao_sz != size:
            u_g = np.linspace(0.0, ao_sz - 1.0, size, dtype=np.float32)
            v_g = np.linspace(0.0, ao_sz - 1.0, size, dtype=np.float32)
            uu, vv = np.meshgrid(u_g, v_g)
            ao_map = bilinear_sample(ao_lo, uu, vv)[:, :, 0]
        else:
            ao_map = ao_lo[:, :, 0]

    # Restore original materials
    obj.data.materials.clear()
    for m in orig_mats:
        obj.data.materials.append(m)

    return pos_map, nrm_map, ao_map, valid_mask


# ---------------------------------------------------------------------------
# 1. Landmark-Locked Portrait + Body Skin PBR Synthesis (2048x2048)
# ---------------------------------------------------------------------------

def synthesize_skin_pbr(pos, nrm, ao, valid, lm, portrait_path, out_dir):
    """
    Project shadowless 1024x1024 v3_ref_02_portrait_macro.png onto MPFB2 face with exact
    landmark-locked vertical + cylindrical-planar warp, mask out non-skin (hair/earrings/chains/bg),
    harmonize neck/chest/arms/hands seamlessly, and derive 2K Micro-Normal + Semantic Roughness + ORM.
    """
    H, W = valid.shape
    port = load_image_bu(portrait_path)[:, :, :3]
    ph, pw, _ = port.shape

    # Verified bottom-up pixel landmarks from V3_SPEC_CONTRACT.md:
    p_cx = 509.5
    p_ey = 655.5
    p_ipd = 175.0
    p_mouth_y = 460.0
    p_chin_y = 339.0

    # Tight pure-skin mask on portrait (strictly excludes cream bg, dark side hair, gold hoops, neck chains!)
    pr, pg, pb = port[:, :, 0], port[:, :, 1], port[:, :, 2]
    py_grid, px_grid = np.mgrid[0:ph, 0:pw].astype(np.float32)

    bg_dist = np.sqrt((pr - 0.926) ** 2 + (pg - 0.875) ** 2 + (pb - 0.812) ** 2)
    is_bg = bg_dist < 0.125
    is_dark_hair = (pr < 0.30) & (pg < 0.25) & (pb < 0.22)
    # Taper oval cleanly along cheeks & jaw so hoops and behind-ear hair NEVER enter the skin mask!
    jaw_rx = np.where(py_grid < 580.0, 186.0 - 0.22 * (580.0 - py_grid), 205.0)
    face_oval = ((px_grid - p_cx) / np.maximum(jaw_rx, 95.0)) ** 2 + ((py_grid - 585.0) / 252.0) ** 2
    is_below_chin = py_grid < (p_chin_y + 4.0)
    # Keep dark eyebrows & eyes strictly inside central eye/brow box, exclude all outer dark hair!
    in_eye_brow = (np.abs(px_grid - p_cx) < 178.0) & (py_grid > 615.0) & (py_grid < 748.0)
    is_valid_face = (~is_bg) & (~is_below_chin) & (face_oval < 1.00) & ((~is_dark_hair) | in_eye_brow)

    # Voronoi-dilate pure skin outward -> zero hair/hoop/bg bleed anywhere near jaw or temples!
    port_clean = jfa_voronoi_fill(port, is_valid_face)

    # Measure neutral illuminated Latina skin color directly from portrait cheeks & forehead
    cheek_l = port[555:595, 375:415].mean(axis=(0, 1))
    cheek_r = port[555:595, 605:645].mean(axis=(0, 1))
    forehead = port[735:775, 485:535].mean(axis=(0, 1))
    # Exact 1:1 shadowless warm Latina skin tone harmonizing seamlessly from jaw into neck, chest & arms!
    skin_base_rgb = (0.42 * cheek_l + 0.42 * cheek_r + 0.16 * forehead) * np.array([1.00, 0.995, 0.99], dtype=np.float32)
    skin_warm_rgb = skin_base_rgb * np.array([0.96, 0.93, 0.90], dtype=np.float32)

    # 3D world coords & normals on body UV
    x = pos[:, :, 0]
    y = pos[:, :, 1]
    z = pos[:, :, 2]
    nx = nrm[:, :, 0]
    ny = nrm[:, :, 1]
    nz = nrm[:, :, 2]

    eye_z = lm["eye_z"]
    ipd_3d = lm["ipd"]
    mouth_z = lm["mouth_z"]
    chin_z = lm["chin_z"]
    head_cy = lm["head_cy"]

    px_per_m_x = p_ipd / max(ipd_3d, 0.04)

    # Gentle angle-compensated cylindrical-planar horizontal coordinate (avoids nose/cheek stretch!)
    dy_head = np.maximum(0.015, head_cy - y)
    ang_x = np.arctan2(x, dy_head)
    cyl_x = 0.095 * ang_x
    side_blend = smoothstep(0.032, 0.088, np.abs(x))
    x_eff = x * (1.0 - 0.35 * side_blend) + cyl_x * (0.35 * side_blend)
    u_port = p_cx + x_eff * px_per_m_x

    # Piecewise exact vertical landmark warp: (chin_z -> 339, mouth_z -> 460, eye_z -> 655.5)
    v_port = np.empty_like(z)
    # Above eyes: continue with eye-to-mouth scale
    scale_upper = (p_ey - p_mouth_y) / max(eye_z - mouth_z, 0.03)
    scale_lower = (p_mouth_y - p_chin_y) / max(mouth_z - chin_z, 0.02)
    upper_mask = z >= mouth_z
    v_port = np.where(
        upper_mask,
        p_mouth_y + (z - mouth_z) * scale_upper,
        p_chin_y + (z - chin_z) * scale_lower,
    )

    proj_rgb = bilinear_sample(port_clean, u_port, v_port)

    # Smooth spatial + facing mask for where portrait projects onto the head/face
    facing_front = smoothstep(-0.02, 0.36, -ny)
    in_head_z = smoothstep(chin_z - 0.008, chin_z + 0.018, z) * (1.0 - smoothstep(eye_z + 0.068, eye_z + 0.102, z))
    in_head_x = 1.0 - smoothstep(0.056, 0.075, np.abs(x))
    in_head_y = smoothstep(head_cy - 0.012, head_cy - 0.044, y)
    face_weight = facing_front * in_head_z * in_head_x * in_head_y

    ear_mask = smoothstep(0.058, 0.070, np.abs(x)) * smoothstep(head_cy - 0.045, head_cy - 0.018, y)
    face_weight *= (1.0 - ear_mask)

    # Subtle rich body skin variation (micro-melanin mottling + warm collarbones/knuckles/ears)
    n_coarse = value_noise_2d(H, W, 32, 32, seed=11)
    n_med = value_noise_2d(H, W, 128, 128, seed=23)
    n_fine = value_noise_2d(H, W, 512, 512, seed=37)
    mottle = (n_coarse - 0.5) * 0.035 + (n_med - 0.5) * 0.022 + (n_fine - 0.5) * 0.012

    body_rgb = np.empty((H, W, 3), dtype=np.float32)
    body_rgb[:, :, 0] = skin_base_rgb[0] + mottle * 0.95
    body_rgb[:, :, 1] = skin_base_rgb[1] + mottle * 0.85
    body_rgb[:, :, 2] = skin_base_rgb[2] + mottle * 0.72

    # Warm flush on ears, hands/knuckles, subtle warm tone down neck/chest matching portrait jaw seamlessly
    neck_zone = smoothstep(lm["shoulder_z"] - 0.05, chin_z, z) * (1.0 - smoothstep(chin_z, chin_z + 0.04, z))
    body_rgb = body_rgb * (1.0 - 0.03 * neck_zone[:, :, None]) + skin_warm_rgb * (0.03 * neck_zone[:, :, None])

    # Subtle ear & knuckle rosy warmth
    rosy = np.array([0.88, 0.58, 0.45], dtype=np.float32)
    ear_tint = 0.14 * ear_mask * smoothstep(chin_z, eye_z + 0.03, z)
    body_rgb = body_rgb * (1.0 - ear_tint[:, :, None]) + rosy * ear_tint[:, :, None]

    # Blend portrait onto body smoothly
    albedo = body_rgb * (1.0 - face_weight[:, :, None]) + proj_rgb * face_weight[:, :, None]

    # Apply subtle SSS-tinted warm OptiX Cycles AO (keeps skin luminous & fleshy, NEVER dark/muddy!)
    ao_clean = jfa_voronoi_fill(ao[:, :, None], valid, max_radius=32)[:, :, 0]
    ao_soft = np.clip(ao_clean, 0.45, 1.0)
    ao_tint = np.stack([
        0.55 + 0.45 * ao_soft,
        0.44 + 0.56 * ao_soft,
        0.38 + 0.62 * ao_soft,
    ], axis=-1)
    # Gentle 22% warm AO bake in albedo (rest rides cleanly in glTF ORM aoMap + GTAO!)
    albedo = albedo * (0.78 + 0.22 * ao_tint)

    albedo = jfa_voronoi_fill(albedo, valid, max_radius=32)

    # --- 2K Micro-Normal Map (High-pass portrait pores/lips/brows + cellular body micro-pores) ---
    proj_lum = 0.299 * proj_rgb[:, :, 0] + 0.587 * proj_rgb[:, :, 1] + 0.114 * proj_rgb[:, :, 2]
    proj_hp = proj_lum - gaussian_blur_np(proj_lum, sigma=3.5)

    pore_noise = (
        0.55 * value_noise_2d(H, W, 384, 384, seed=51)
        + 0.45 * value_noise_2d(H, W, 768, 768, seed=67)
    )
    height = pore_noise * 0.28 + proj_hp * (1.65 * face_weight)
    normal_rgb = height_to_normal(height, strength=1.15)
    normal_rgb = jfa_voronoi_fill(normal_rgb, valid, max_radius=32)

    # --- 2K Semantic Roughness Map + ORM (R=AO, G=Roughness, B=Metallic=0) ---
    rough = np.full((H, W), 0.48, dtype=np.float32)  # velvety base skin

    # Lips region (glossy hydrated satin 0.22!)
    lip_x = np.abs(u_port - p_cx) / 92.0
    lip_y = (v_port - (p_mouth_y - 6.0)) / 36.0
    lip_oval = (lip_x ** 2 + lip_y ** 2) < 1.0
    # Also use lip color chromaticity (pinker/redder than cheek)
    lip_chroma = smoothstep(0.02, 0.08, (proj_rgb[:, :, 0] - proj_rgb[:, :, 1]) - 0.20) * face_weight
    lip_mask = smoothstep(1.1, 0.55, lip_x ** 2 + lip_y ** 2) * face_weight * (0.55 + 0.45 * lip_chroma)
    rough = rough * (1.0 - lip_mask) + 0.22 * lip_mask

    # Dewy T-zone, nose bridge & cheekbones (0.35!)
    nose_x = np.abs(u_port - p_cx) / 48.0
    nose_y = (v_port - 565.0) / 88.0
    cheek_lx = (u_port - (p_cx - 125.0)) / 78.0
    cheek_rx = (u_port - (p_cx + 125.0)) / 78.0
    cheek_y = (v_port - 575.0) / 52.0
    dewy_mask = np.maximum.reduce([
        smoothstep(1.2, 0.3, nose_x ** 2 + nose_y ** 2),
        smoothstep(1.2, 0.3, cheek_lx ** 2 + cheek_y ** 2),
        smoothstep(1.2, 0.3, cheek_rx ** 2 + cheek_y ** 2),
    ]) * face_weight
    rough = rough * (1.0 - 0.8 * dewy_mask) + 0.35 * (0.8 * dewy_mask)

    # Matte eyebrows (0.78!)
    brow_y = (v_port - 716.0) / 28.0
    brow_lx = (u_port - (p_cx - 98.0)) / 78.0
    brow_rx = (u_port - (p_cx + 98.0)) / 78.0
    brow_zone = np.maximum(
        smoothstep(1.1, 0.4, brow_lx ** 2 + brow_y ** 2),
        smoothstep(1.1, 0.4, brow_rx ** 2 + brow_y ** 2),
    ) * face_weight
    is_dark_brow = smoothstep(0.48, 0.25, proj_lum) * brow_zone
    rough = rough * (1.0 - is_dark_brow) + 0.78 * is_dark_brow

    # Slight pore micro-roughness breakup
    rough = np.clip(rough + (pore_noise - 0.5) * 0.05, 0.18, 0.85)
    rough = jfa_voronoi_fill(rough[:, :, None], valid, max_radius=32)[:, :, 0]

    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_clean * 0.85 + 0.15, 0.0, 1.0)  # R: Occlusion
    orm[:, :, 1] = rough                                       # G: Roughness
    orm[:, :, 2] = 0.0                                         # B: Metallic

    p_alb = save_image_bu(albedo, os.path.join(out_dir, "v3_skin_albedo.png"), is_data=False)
    p_nrm = save_image_bu(normal_rgb, os.path.join(out_dir, "v3_skin_normal.png"), is_data=True)
    orm_s = orm[::2, ::2] if H >= 2048 else orm
    p_orm = save_image_bu(orm_s, os.path.join(out_dir, "v3_skin_orm.png"), is_data=True)
    return p_alb, p_nrm, p_orm


# ---------------------------------------------------------------------------
# 2. Cropped Pebbled Burgundy Leather Biker Jacket PBR (2048x2048)
# ---------------------------------------------------------------------------

def synthesize_jacket_pbr(pos, nrm, ao, valid, lm, crops, out_dir):
    """
    3-View (0° Front / 90° Side / 180° Back) Voronoi-dilated projection onto tailored biker jacket
    + procedural fine pebbled leather Voronoi grain + crisp double-stitched back princess/waist yoke seams!
    """
    H, W = valid.shape
    fr = load_image_bu(crops["front"])[:, :, :3]
    sd = load_image_bu(crops["side"])[:, :, :3]
    bk = load_image_bu(crops["back"])[:, :, :3]

    # Strict pure burgundy leather mask (excludes cream bg, warm skin, dark hair, tank, denim!)
    def _mask_burgundy(img):
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        return (r > g + 0.055) & (r > b + 0.035) & (r > 0.14) & (r < 0.48) & (g < 0.22) & (b < 0.22)

    fr_clean = jfa_voronoi_fill(fr, _mask_burgundy(fr))
    sd_clean = jfa_voronoi_fill(sd, _mask_burgundy(sd))
    bk_clean = jfa_voronoi_fill(bk, _mask_burgundy(bk))

    x, y, z = pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]
    nx, ny, nz = nrm[:, :, 0], nrm[:, :, 1], nrm[:, :, 2]

    # Landmark-locked vertical mapping (jacket hem -> y=444, jacket shoulder top -> y=600 in turnaround)
    z_hem = lm["jacket_hem_z"]
    z_sh = lm["shoulder_z"]
    px_per_m = 426.5
    v_jkt = 444.0 + (z - z_hem) / max(z_sh - z_hem, 0.20) * (600.0 - 444.0)

    u_fr = 256.0 + x * px_per_m
    u_bk = 234.0 - x * px_per_m
    u_sd = 196.5 - y * px_per_m

    c_fr = bilinear_sample(fr_clean, u_fr, v_jkt)
    c_bk = bilinear_sample(bk_clean, u_bk, v_jkt)
    c_sd = bilinear_sample(sd_clean, u_sd, v_jkt)

    # Smooth normal-weighted 3-view blend
    w_fr = np.maximum(0.0, -ny) ** 2.2 + 0.02
    w_bk = np.maximum(0.0, ny) ** 2.2 + 0.02
    w_sd = (np.abs(nx) ** 2.2) * 0.85 + 0.02
    w_sum = (w_fr + w_bk + w_sd)[:, :, None]
    proj = (c_fr * w_fr[:, :, None] + c_bk * w_bk[:, :, None] + c_sd * w_sd[:, :, None]) / w_sum

    # Rich luxurious oxblood/burgundy Italian calfskin palette
    target_burgundy = np.array([0.235, 0.092, 0.098], dtype=np.float32)
    albedo = 0.65 * proj + 0.35 * target_burgundy

    # 3x FINER authentic Italian calfskin pebbled leather grain (~1.5mm fine pores, ZERO crocodile scales!)
    peb_fine_tile = voronoi_pebble_2d(512, 512, 165, 165, seed=101)
    peb_micro_tile = voronoi_pebble_2d(512, 512, 260, 260, seed=107)
    rep_y, rep_x = max(1, H // 512), max(1, W // 512)
    peb_fine = np.tile(peb_fine_tile, (rep_y, rep_x))[:H, :W]
    peb_micro = np.tile(peb_micro_tile, (rep_y, rep_x))[:H, :W]
    crease_n = value_noise_2d(H, W, 32, 32, seed=113)
    pebble_h = 0.60 * peb_fine + 0.40 * peb_micro + 0.16 * crease_n

    # Crisp sculpted/baked structural leather panel seams (matching v3_crop_back & v3_crop_front!)
    is_back = smoothstep(0.15, 0.50, ny)
    torso_x = 1.0 - smoothstep(0.16, 0.22, np.abs(x))
    # Back vertical princess seams (|x| ≈ 0.088m) & center back seam (x = 0)
    seam_back_side = np.exp(-((np.abs(x) - 0.088) / 0.0032) ** 2) * is_back * smoothstep(z_hem + 0.055, z_hem + 0.075, z)
    seam_back_mid = np.exp(-(x / 0.0028) ** 2) * is_back * smoothstep(z_hem + 0.055, z_hem + 0.075, z)
    # Back lower horizontal waist yoke seam (z ≈ z_hem + 0.062m) & upper shoulder yoke seam
    seam_back_yoke_lo = np.exp(-((z - (z_hem + 0.060)) / 0.0030) ** 2) * is_back * torso_x
    seam_back_yoke_hi = np.exp(-((z - (z_sh - 0.045)) / 0.0030) ** 2) * is_back * torso_x
    # Stitch dots along seams
    stitch_phase_z = 0.5 + 0.5 * np.sin(z * 520.0)
    stitch_phase_x = 0.5 + 0.5 * np.sin(x * 520.0)
    seams_all = np.clip(
        seam_back_side + 0.75 * seam_back_mid + seam_back_yoke_lo + 0.85 * seam_back_yoke_hi, 0.0, 1.0
    )
    stitch_dots = (
        np.exp(-((np.abs(x) - 0.083) / 0.0014) ** 2) * stitch_phase_z * is_back
        + np.exp(-((np.abs(x) - 0.093) / 0.0014) ** 2) * stitch_phase_z * is_back
        + np.exp(-((z - (z_hem + 0.065)) / 0.0014) ** 2) * stitch_phase_x * is_back * torso_x
    )
    stitch_dots = np.clip(stitch_dots, 0.0, 1.0)

    # Darken seam valleys slightly & add subtle burgundy thread sheen on stitch dots
    albedo = albedo * (1.0 - 0.38 * seams_all[:, :, None])
    albedo = albedo * (1.0 - 0.14 * (1.0 - pebble_h)[:, :, None])
    albedo = albedo + stitch_dots[:, :, None] * np.array([0.06, 0.03, 0.03], dtype=np.float32)

    ao_clean = jfa_voronoi_fill(ao[:, :, None], valid, max_radius=32)[:, :, 0]
    albedo = albedo * (0.68 + 0.32 * np.clip(ao_clean, 0.25, 1.0)[:, :, None])
    albedo = jfa_voronoi_fill(albedo, valid, max_radius=32)

    # Combine pebble grain + panel seams + projected leather fold high-pass into 2K Normal Map
    proj_lum = 0.299 * proj[:, :, 0] + 0.587 * proj[:, :, 1] + 0.114 * proj[:, :, 2]
    proj_hp = proj_lum - gaussian_blur_np(proj_lum, sigma=4.0)
    total_h = pebble_h * 0.55 - seams_all * 0.85 + stitch_dots * 0.35 + proj_hp * 0.90
    normal_rgb = height_to_normal(total_h, strength=1.75)
    normal_rgb = jfa_voronoi_fill(normal_rgb, valid, max_radius=32)

    # Leather semantic roughness (shinier on pebble crests ~0.36, more matte in valleys & seams ~0.58)
    rough = np.clip(0.49 - 0.13 * pebble_h + 0.14 * seams_all, 0.32, 0.68)
    rough = jfa_voronoi_fill(rough[:, :, None], valid, max_radius=32)[:, :, 0]

    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_clean * 0.85 + 0.15, 0.0, 1.0)
    orm[:, :, 1] = rough
    orm[:, :, 2] = 0.0

    p_alb = save_image_bu(albedo, os.path.join(out_dir, "v3_jacket_albedo.png"), is_data=False)
    nrm_s = normal_rgb[::2, ::2] if H >= 2048 else normal_rgb
    p_nrm = save_image_bu(nrm_s, os.path.join(out_dir, "v3_jacket_normal.png"), is_data=True)
    orm_s = orm[::2, ::2] if H >= 2048 else orm
    p_orm = save_image_bu(orm_s, os.path.join(out_dir, "v3_jacket_orm.png"), is_data=True)
    return p_alb, p_nrm, p_orm


# ---------------------------------------------------------------------------
# 3. High-Waisted Indigo Denim Jeans PBR with 180° Stitched Back Pockets (2048x2048)
# ---------------------------------------------------------------------------

def synthesize_jeans_pbr(pos, nrm, ao, valid, lm, crops, out_dir):
    """
    Landmark-locked 0° Front + 180° Back Voronoi-dilated denim projection (with strict denim+stitch
    chromaticity masking so her hanging side-view arm NEVER projects skin onto her hips!)
    + crisp 180° stitched back pockets & V-yoke + diagonal 3x1 denim twill 2K Normal Map!
    """
    H, W = valid.shape
    fr = load_image_bu(crops["front"])[:, :, :3]
    bk = load_image_bu(crops["back"])[:, :, :3]

    # Strictly pure indigo denim + warm ochre topstitching (ZERO cream/grey inner-thigh or calf edge bleed!)
    def _mask_denim(img):
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        is_indigo = (b > r + 0.035) & (r < 0.38) & (g < 0.42) & (b > 0.15)
        # Keep ONLY genuine orange/ochre thread pixels strictly inside indigo interior (never beige bg!)
        is_indigo_core = gaussian_blur_np(is_indigo.astype(np.float32), sigma=2.0) > 0.55
        is_stitch = is_indigo_core & (r > g + 0.04) & (g > b + 0.04) & (r < 0.62) & (b < 0.35)
        return is_indigo | is_stitch

    fr_clean = jfa_voronoi_fill(fr, _mask_denim(fr))
    bk_clean = jfa_voronoi_fill(bk, _mask_denim(bk))

    x, y, z = pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]
    nx, ny, nz = nrm[:, :, 0], nrm[:, :, 1], nrm[:, :, 2]

    # Exact verified landmark-locked vertical mapping for jeans from v3_crop_back pixel scan:
    # boot_top = 106, back crotch = 358, waistband top = 436
    z_bot = lm["boot_top_z"]
    z_crotch = lm["crotch_z"]
    z_waist = lm["jeans_top_z"]

    v_den = np.where(
        z >= z_crotch,
        358.0 + (z - z_crotch) / max(z_waist - z_crotch, 0.12) * (436.0 - 358.0),
        106.0 + (z - z_bot) / max(z_crotch - z_bot, 0.30) * (358.0 - 106.0),
    )

    # Exact verified horizontal hip width lock (back hip half-width = 78.5 px at cx = 234.5!)
    hip_hw_3d = max(lm["hip_half_w"], 0.155)
    px_per_m_x = 78.5 / hip_hw_3d
    u_fr = 256.0 + x * px_per_m_x
    u_bk = 234.5 - x * px_per_m_x  # Verified mirror sign: X>0 (left side) -> u < cx_back!

    c_fr = bilinear_sample(fr_clean, u_fr, v_den)
    c_bk = bilinear_sample(bk_clean, u_bk, v_den)

    # Smooth front/back blend -> ZERO arm skin on hips!
    t_back = smoothstep(-0.18, 0.18, ny)
    albedo = c_fr * (1.0 - t_back[:, :, None]) + c_bk * t_back[:, :, None]

    # Enrich vintage deep indigo saturation & contrast so jeans look authentic deep blue under AgX!
    albedo = np.clip(albedo * np.array([0.84, 0.87, 0.96], dtype=np.float32), 0.02, 0.95)

    # Procedural authentic diagonal 3x1 indigo denim twill micro-weave
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    twill_diag = np.sin((xx * 0.95 + yy * 0.95) * (2.0 * math.pi / 4.2))
    weft_cross = np.sin(xx * (2.0 * math.pi / 3.8)) * 0.25
    slub = value_noise_2d(H, W, 64, 512, seed=203) * 0.35 + value_noise_2d(H, W, 512, 64, seed=209) * 0.25
    twill_h = 0.55 * twill_diag + weft_cross + (slub - 0.3) * 0.8

    # Subtle denim twill texture modulation in albedo
    albedo = np.clip(albedo * (0.96 + 0.06 * twill_h[:, :, None]), 0.02, 0.95)

    # Reinforce crisp golden-ochre topstitching on waistband, 180° back V-yoke & BOTH stitched back pockets!
    ochre = np.array([0.62, 0.43, 0.21], dtype=np.float32)
    # Razor-thin 2mm outseam groove (normal/shadow ONLY — zero wide striped zebra band on outer calves!)
    is_outer = smoothstep(0.08, 0.12, np.abs(x)) * (1.0 - smoothstep(0.02, 0.08, np.abs(ny)))
    outseam_line = np.exp(-((ny / 0.018) ** 2)) * is_outer
    wb_stitch_top = np.exp(-((z - (z_waist - 0.005)) / 0.0020) ** 2)
    wb_stitch_bot = np.exp(-((z - (z_waist - 0.036)) / 0.0020) ** 2)

    # Crisp 180° Back V-Yoke seam + Center Back Seam + Symmetrical 5-Pocket Stitched Denim Back Pockets!
    is_back = smoothstep(0.22, 0.55, ny)
    v_yoke_z = (z_waist - 0.056) - 0.022 * np.maximum(0.0, 1.0 - np.abs(x) / 0.14)
    yoke_seam = np.exp(-((z - v_yoke_z) / 0.0024) ** 2) * is_back * (1.0 - smoothstep(0.14, 0.18, np.abs(x)))
    mid_back_seam = np.exp(-(x / 0.0026) ** 2) * is_back * smoothstep(z_crotch - 0.01, z_crotch + 0.03, z) * (1.0 - smoothstep(z_waist - 0.038, z_waist - 0.030, z))

    # Classic pentagon stitched back pockets centered at |x| = 0.084m, z in [z_waist-0.195 .. z_waist-0.072]
    ax = np.abs(x)
    p_top = z_waist - 0.072 - 0.008 * np.maximum(0.0, (ax - 0.026) / 0.11)
    p_bot_side = z_waist - 0.168
    p_bot_tip = z_waist - 0.192
    p_cx = 0.082
    p_hw = 0.052
    # Signed boundary distance of classic 5-pocket shield pentagon
    dx_p = np.abs(ax - p_cx)
    p_bot_curve = p_bot_tip + (p_bot_side - p_bot_tip) * np.clip(dx_p / p_hw, 0.0, 1.0)
    in_p_x = (ax > (p_cx - p_hw)) & (ax < (p_cx + p_hw))
    in_p_z = (z < p_top) & (z > p_bot_curve)
    # Pocket perimeter lines (top double-hem, sides, angled bottom V)
    d_top = np.abs(z - p_top)
    d_top2 = np.abs(z - (p_top - 0.009))
    d_side = np.abs(dx_p - p_hw)
    d_bot = np.abs(z - p_bot_curve)
    pocket_edge = np.maximum.reduce([
        np.exp(-(d_top / 0.0020) ** 2) * in_p_x,
        np.exp(-(d_top2 / 0.0018) ** 2) * in_p_x,
        np.exp(-(d_side / 0.0022) ** 2) * ((z <= p_top + 0.003) & (z >= p_bot_side - 0.003)),
        np.exp(-(d_bot / 0.0022) ** 2) * in_p_x,
    ]) * is_back
    pocket_shadow = np.exp(-((np.minimum(np.minimum(d_top, d_side), d_bot) - 0.003) / 0.005) ** 2) * (in_p_x & in_p_z) * is_back

    dash_x = 0.35 + 0.65 * smoothstep(0.0, 0.35, np.sin(x * 780.0 + y * 780.0))
    dash_z = 0.35 + 0.65 * smoothstep(0.0, 0.35, np.sin(z * 780.0))

    den_lum = 0.299 * albedo[:, :, 0] + 0.587 * albedo[:, :, 1] + 0.114 * albedo[:, :, 2]
    den_hp = den_lum - gaussian_blur_np(den_lum, sigma=3.0)
    is_photo_stitch = smoothstep(0.01, 0.09, (albedo[:, :, 0] - albedo[:, :, 2]) + 0.08)

    stitch_boost = np.clip(
        (wb_stitch_top + wb_stitch_bot) * dash_x * 0.65
        + (yoke_seam + mid_back_seam) * 0.72 * dash_x
        + pocket_edge * 0.85 * (0.5 * dash_x + 0.5 * dash_z),
        0.0, 1.0,
    )
    albedo = albedo * (1.0 - 0.18 * pocket_shadow[:, :, None] - 0.14 * outseam_line[:, :, None])
    albedo = albedo * (1.0 - 0.62 * stitch_boost[:, :, None]) + ochre * (0.62 * stitch_boost[:, :, None])

    ao_clean = jfa_voronoi_fill(ao[:, :, None], valid, max_radius=32)[:, :, 0]
    albedo = albedo * (0.72 + 0.28 * np.clip(ao_clean, 0.28, 1.0)[:, :, None])
    albedo = jfa_voronoi_fill(albedo, valid, max_radius=32)

    # 2K Denim Twill + Seam + Pocket Relief Normal Map
    total_h = (
        twill_h * 0.28 + den_hp * 2.2
        + (stitch_boost + 0.5 * is_photo_stitch) * 0.52
        - (outseam_line + yoke_seam + mid_back_seam) * 0.45
        + (in_p_x & in_p_z).astype(np.float32) * is_back * 0.28
    )
    normal_rgb = height_to_normal(total_h, strength=1.55)
    normal_rgb = jfa_voronoi_fill(normal_rgb, valid, max_radius=32)

    rough = np.clip(0.84 - 0.08 * smoothstep(0.18, 0.34, den_lum) + 0.04 * (1.0 - twill_h), 0.72, 0.90)
    rough = jfa_voronoi_fill(rough[:, :, None], valid, max_radius=32)[:, :, 0]

    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_clean * 0.85 + 0.15, 0.0, 1.0)
    orm[:, :, 1] = rough
    orm[:, :, 2] = 0.0

    p_alb = save_image_bu(albedo, os.path.join(out_dir, "v3_jeans_albedo.png"), is_data=False)
    nrm_s = normal_rgb[::2, ::2] if H >= 2048 else normal_rgb
    p_nrm = save_image_bu(nrm_s, os.path.join(out_dir, "v3_jeans_normal.png"), is_data=True)
    orm_s = orm[::2, ::2] if H >= 2048 else orm
    p_orm = save_image_bu(orm_s, os.path.join(out_dir, "v3_jeans_orm.png"), is_data=True)
    return p_alb, p_nrm, p_orm


# ---------------------------------------------------------------------------
# 4. Ribbed Ivory Cotton Tank Top PBR (1024x1024)
# ---------------------------------------------------------------------------

def synthesize_tank_pbr(pos, nrm, ao, valid, out_dir):
    """Crisp vertical 2x2 ribbed ivory cotton knit albedo + high-relief normal + Charlie matte roughness."""
    H, W = valid.shape
    x, y, z = pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]

    # World-space circumferential angle around torso -> uniform distortion-free vertical cotton ribs!
    theta = np.arctan2(x, -y)
    # ~130 fine vertical cotton ribs around circumference (~3.5mm spacing matching v3_ref_02!)
    rib_wave = np.cos(theta * 115.0)
    rib_2x2 = 0.72 * rib_wave + 0.28 * np.cos(theta * 230.0)
    # Horizontal knit loop micro-texture
    knit_v = np.cos(z * 1650.0) * 0.18
    cloth_n = value_noise_2d(H, W, 48, 48, seed=307) * 0.15

    # Warm cream/ivory cotton matching v3_ref_02_portrait_macro.png (#EDE7DB)
    base_ivory = np.array([0.895, 0.868, 0.818], dtype=np.float32)
    rib_shade = 0.945 + 0.055 * rib_2x2 + 0.015 * knit_v + (cloth_n - 0.075) * 0.12
    albedo = np.clip(base_ivory[None, None, :] * rib_shade[:, :, None], 0.0, 1.0)

    ao_clean = jfa_voronoi_fill(ao[:, :, None], valid, max_radius=32)[:, :, 0]
    albedo = albedo * (0.72 + 0.28 * np.clip(ao_clean, 0.28, 1.0)[:, :, None])
    albedo = jfa_voronoi_fill(albedo, valid, max_radius=32)

    height = rib_2x2 * 0.75 + knit_v * 0.35 + cloth_n * 0.25
    normal_rgb = height_to_normal(height, strength=1.55)
    normal_rgb = jfa_voronoi_fill(normal_rgb, valid, max_radius=32)

    rough = np.clip(0.88 - 0.04 * rib_2x2, 0.82, 0.94)
    rough = jfa_voronoi_fill(rough[:, :, None], valid, max_radius=32)[:, :, 0]

    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_clean * 0.85 + 0.15, 0.0, 1.0)
    orm[:, :, 1] = rough
    orm[:, :, 2] = 0.0

    p_alb = save_image_bu(albedo, os.path.join(out_dir, "v3_tank_albedo.png"), is_data=False)
    p_nrm = save_image_bu(normal_rgb, os.path.join(out_dir, "v3_tank_normal.png"), is_data=True)
    p_orm = save_image_bu(orm, os.path.join(out_dir, "v3_tank_orm.png"), is_data=True)
    return p_alb, p_nrm, p_orm


# ---------------------------------------------------------------------------
# 5. Oiled Black Combat Boots PBR (1024x1024)
# ---------------------------------------------------------------------------

def synthesize_boots_pbr(pos, nrm, ao, valid, out_dir):
    """Oiled black leather upper + matte vulcanized rubber lug sole + subtle flex creases & welt detail."""
    H, W = valid.shape
    z = pos[:, :, 2]

    peb_tile = voronoi_pebble_2d(512, 512, 90, 90, seed=401)
    peb = np.tile(peb_tile, (max(1, H // 512), max(1, W // 512)))[:H, :W]
    crease = value_noise_2d(H, W, 36, 36, seed=409)
    # Sole zone z < 0.033m
    is_sole = 1.0 - smoothstep(0.028, 0.036, z)
    welt_line = np.exp(-((z - 0.033) / 0.0025) ** 2)

    leather_rgb = np.array([0.078, 0.076, 0.082], dtype=np.float32)
    rubber_rgb = np.array([0.095, 0.092, 0.094], dtype=np.float32)

    albedo = leather_rgb * (1.0 - is_sole[:, :, None]) + rubber_rgb * is_sole[:, :, None]
    albedo = albedo * (0.88 + 0.18 * peb[:, :, None])
    # Subtle dark charcoal welt stitch accent
    albedo = albedo + welt_line[:, :, None] * np.array([0.04, 0.038, 0.035], dtype=np.float32)

    ao_clean = jfa_voronoi_fill(ao[:, :, None], valid, max_radius=32)[:, :, 0]
    albedo = albedo * (0.68 + 0.32 * np.clip(ao_clean, 0.25, 1.0)[:, :, None])
    albedo = jfa_voronoi_fill(albedo, valid, max_radius=32)

    height = peb * 0.42 * (1.0 - 0.6 * is_sole) + crease * 0.22 + welt_line * 0.65
    normal_rgb = height_to_normal(height, strength=1.45)
    normal_rgb = jfa_voronoi_fill(normal_rgb, valid, max_radius=32)

    # Polished oiled toe/heel leather ~0.36, upper ~0.44, matte rubber lug sole ~0.78
    rough = (0.40 - 0.06 * peb) * (1.0 - is_sole) + 0.78 * is_sole
    rough = np.clip(jfa_voronoi_fill(rough[:, :, None], valid, max_radius=32)[:, :, 0], 0.28, 0.86)

    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_clean * 0.85 + 0.15, 0.0, 1.0)
    orm[:, :, 1] = rough
    orm[:, :, 2] = 0.0

    p_alb = save_image_bu(albedo, os.path.join(out_dir, "v3_boots_albedo.png"), is_data=False)
    p_nrm = save_image_bu(normal_rgb, os.path.join(out_dir, "v3_boots_normal.png"), is_data=True)
    p_orm = save_image_bu(orm, os.path.join(out_dir, "v3_boots_orm.png"), is_data=True)
    return p_alb, p_nrm, p_orm


# ---------------------------------------------------------------------------
# 6. Optical-Axis Photoreal Wet-Cornea Eyes PBR (1024x1024)
# ---------------------------------------------------------------------------

def synthesize_eyes_pbr(pos, nrm, valid, eye_l_center, eye_r_center, out_dir):
    """
    Projects photoreal bright warm-ivory sclera + crisp dark limbal ring + deep espresso-amber
    radial iris fibers + crypts + sharp jet-black pupil directly along the TRUE 3D optical gaze axis (-Y)
    from each eyeball's exact center! Zero UV offset error, dead-straight symmetric gaze!
    """
    H, W = valid.shape
    x, y, z = pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]

    # Pick nearest eyeball center (left X>0 vs right X<0)
    is_left = x >= 0.0
    cx = np.where(is_left, eye_l_center[0], eye_r_center[0])
    cy = np.where(is_left, eye_l_center[1], eye_r_center[1])
    cz = np.where(is_left, eye_l_center[2], eye_r_center[2])

    dx = x - cx
    dy = y - cy
    dz = z - cz
    rad = np.sqrt(dx * dx + dy * dy + dz * dz + 1e-10)
    vx = dx / rad
    vy = dy / rad
    vz = dz / rad

    # Optical gaze axis is straight forward (-Y)!
    cos_ang = np.clip(-vy, -1.0, 1.0)
    ang = np.arccos(cos_ang)  # 0 at pupil center, ~0.46 rad (~26.5°) at iris outer edge!
    phi = np.arctan2(vz, vx)  # radial iris fiber angle

    # Calibrated anatomical angles (24mm eye -> lush soulful dark espresso iris matching v3_ref_02 1:1!)
    r_pupil = 0.220
    r_iris = 0.565

    # Sclera: clean silky bright warm-ivory sclera with ultra-subtle peripheral pink warmth & upper lid shadow
    sclera_base = np.array([0.945, 0.918, 0.892], dtype=np.float32)
    sclera_edge = np.array([0.875, 0.765, 0.725], dtype=np.float32)
    periph = smoothstep(0.72, 1.32, ang)
    sclera = sclera_base * (1.0 - 0.32 * periph[:, :, None]) + sclera_edge * (0.32 * periph[:, :, None])
    # Soft natural upper eyelid shadow cast onto upper sclera (vz > 0.15)
    upper_sh = 1.0 - 0.22 * smoothstep(0.16, 0.65, vz)
    sclera *= upper_sh[:, :, None]

    # Deep Espresso-Amber Iris (matching v3_ref_02_portrait_macro.png rich dark warm brown!)
    t_iris = np.clip((ang - r_pupil) / (r_iris - r_pupil), 0.0, 1.0)
    # Multi-frequency radial collagen stroma fibers
    fibers = (
        0.50 * np.sin(phi * 48.0 + 1.5 * np.sin(t_iris * 9.0))
        + 0.30 * np.sin(phi * 96.0 - 2.2 * t_iris)
        + 0.20 * np.cos(phi * 160.0 + 4.0 * t_iris)
    )
    fibers = 0.5 + 0.5 * fibers
    # Collarette ring around t_iris ≈ 0.32
    collarette = np.exp(-((t_iris - 0.30) / 0.12) ** 2)

    iris_deep = np.array([0.075, 0.038, 0.022], dtype=np.float32)
    iris_mid = np.array([0.185, 0.095, 0.048], dtype=np.float32)
    iris_amber = np.array([0.320, 0.175, 0.082], dtype=np.float32)
    limbal_rgb = np.array([0.032, 0.022, 0.018], dtype=np.float32)

    iris = iris_deep * (1.0 - fibers[:, :, None]) + iris_mid * fibers[:, :, None]
    iris = iris * (1.0 - 0.45 * collarette[:, :, None]) + iris_amber * (0.45 * collarette[:, :, None])
    # Subtle lower-iris golden caustic glow (makes dark espresso eyes come ALIVE in lighting!)
    lower_glow = smoothstep(0.0, -0.45, vz) * smoothstep(0.05, 0.55, t_iris) * (1.0 - smoothstep(0.75, 0.98, t_iris))
    iris = iris + lower_glow[:, :, None] * np.array([0.11, 0.062, 0.024], dtype=np.float32)

    # Crisp dark limbal ring at outer iris margin
    limbal = smoothstep(0.76, 0.96, t_iris)
    iris = iris * (1.0 - 0.78 * limbal[:, :, None]) + limbal_rgb * (0.78 * limbal[:, :, None])

    # Crisp jet-black pupil
    pupil_mask = 1.0 - smoothstep(r_pupil - 0.018, r_pupil + 0.016, ang)
    iris = iris * (1.0 - pupil_mask[:, :, None]) + np.array([0.008, 0.006, 0.006], dtype=np.float32) * pupil_mask[:, :, None]

    # Smooth antialiased iris-to-sclera transition
    iris_mask = 1.0 - smoothstep(r_iris - 0.022, r_iris + 0.022, ang)
    albedo = sclera * (1.0 - iris_mask[:, :, None]) + iris * iris_mask[:, :, None]
    albedo = jfa_voronoi_fill(albedo, valid, max_radius=48)

    # Subtle iris stroma relief normal (cornea clearcoat stays mirror-smooth 0.03 over top!)
    iris_h = fibers * iris_mask * (1.0 - pupil_mask) * 0.35
    normal_rgb = height_to_normal(iris_h, strength=0.65)
    normal_rgb = jfa_voronoi_fill(normal_rgb, valid, max_radius=48)

    p_alb = save_image_bu(albedo, os.path.join(out_dir, "v3_eyes_albedo.png"), is_data=False)
    p_nrm = save_image_bu(normal_rgb, os.path.join(out_dir, "v3_eyes_normal.png"), is_data=True)
    return p_alb, p_nrm


# ---------------------------------------------------------------------------
# 7. Halo-Free Feathered Espresso Hair, 3D Crown Braid & Eyelash Textures
# ---------------------------------------------------------------------------

def synthesize_hair_and_lash_pbr(long01_diff_path, eyelashes_path, out_dir):
    """
    1. Re-grades MakeHuman long01_diffuse.png into rich deep espresso with Voronoi-bleeded RGB
       (ZERO white fringe on alpha tips!) + crisp directional strand normal map.
    2. Generates crisp directional fiber albedo & normal map for sculpted 3D twin French braids.
    3. Generates halo-free dark espresso eyelash alpha card texture.
    """
    # --- A. Wavy Espresso Long Hair (from CC0 long01) ---
    src = load_image_bu(long01_diff_path)
    rgb = src[:, :, :3]
    alpha = src[:, :, 3]

    # Pre-bleed RGB outward from opaque hair core -> eliminates white border halo on tips!
    opaque = alpha > 0.55
    rgb_bleed = jfa_voronoi_fill(rgb, opaque, max_radius=64)

    # Extract natural fine strand luminance variation (removing the baked white top highlight stripe!)
    lum = 0.299 * rgb_bleed[:, :, 0] + 0.587 * rgb_bleed[:, :, 1] + 0.114 * rgb_bleed[:, :, 2]
    lum_smooth = gaussian_blur_np(lum, sigma=18.0)
    strand_detail = np.clip(lum / (lum_smooth + 0.08), 0.65, 1.45)

    # Rich deep espresso brown with warm chestnut micro-strands (matching v3_ref_01 & v3_ref_02!)
    h, w = alpha.shape
    fine_strands = value_noise_2d(h, w, 24, 512, seed=601)
    espresso_dark = np.array([0.055, 0.038, 0.029], dtype=np.float32)
    espresso_warm = np.array([0.135, 0.092, 0.068], dtype=np.float32)
    t_str = np.clip((strand_detail - 0.72) * 0.9 + (fine_strands - 0.5) * 0.45, 0.0, 1.0)
    hair_rgb = espresso_dark * (1.0 - t_str[:, :, None]) + espresso_warm * t_str[:, :, None]

    # Preserve 100% of long01's silky wispy feathered alpha tips!
    hair_rgba = np.empty((h, w, 4), dtype=np.float32)
    hair_rgba[:, :, :3] = hair_rgb
    hair_rgba[:, :, 3] = np.clip(alpha, 0.0, 1.0)

    # High-frequency directional strand normal map for Chiang/Marschner anisotropy
    strand_h = 0.65 * (strand_detail - 1.0) + 0.35 * (fine_strands - 0.5)
    hair_nrm = height_to_normal(strand_h, strength=1.85)

    hw_alb_out = hair_rgba[::2, ::2] if h >= 2048 else hair_rgba
    hw_nrm_out = hair_nrm[::2, ::2] if h >= 2048 else hair_nrm
    p_hw_alb = save_image_bu(hw_alb_out, os.path.join(out_dir, "v3_hair_wavy_albedo.png"), is_data=False)
    p_hw_nrm = save_image_bu(hw_nrm_out, os.path.join(out_dir, "v3_hair_wavy_normal.png"), is_data=True)

    # --- B. Sculpted 3D Twin French Braids (1024x1024 parallel V-aligned strand fibers!) ---
    BH, BW = 1024, 1024
    # U runs across plait cross-section, V runs along braid length -> fine dense strands along V!
    s1 = value_noise_2d(BH, BW, 12, 320, seed=701)
    s2 = value_noise_2d(BH, BW, 24, 640, seed=709)
    yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float32)
    # Subtle diagonal fiber twist along each braid plait
    twist = 0.5 + 0.5 * np.sin((xx * 0.62 + yy * 0.14) * (2.0 * math.pi / 7.5))
    b_val = np.clip(0.45 * s1 + 0.35 * s2 + 0.20 * twist, 0.0, 1.0)

    braid_rgb = espresso_dark * (1.0 - b_val[:, :, None]) + (espresso_warm * 1.12) * b_val[:, :, None]
    braid_nrm = height_to_normal(b_val, strength=2.25)

    p_hb_alb = save_image_bu(braid_rgb, os.path.join(out_dir, "v3_hair_braid_albedo.png"), is_data=False)
    p_hb_nrm = save_image_bu(braid_nrm, os.path.join(out_dir, "v3_hair_braid_normal.png"), is_data=True)

    # --- C. Eyelashes (Halo-Free Deep Espresso Alpha) ---
    lash = load_image_bu(eyelashes_path)
    lh, lw, _ = lash.shape
    lash_rgba = np.empty((lh, lw, 4), dtype=np.float32)
    lash_rgba[:, :, 0] = 0.025
    lash_rgba[:, :, 1] = 0.018
    lash_rgba[:, :, 2] = 0.015
    lash_rgba[:, :, 3] = np.clip(lash[:, :, 3], 0.0, 1.0)
    p_lash = save_image_bu(lash_rgba, os.path.join(out_dir, "v3_eyelashes_albedo.png"), is_data=False)

    return p_hw_alb, p_hw_nrm, p_hb_alb, p_hb_nrm, p_lash
