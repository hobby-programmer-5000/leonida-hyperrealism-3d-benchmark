"""
Leonida v2 — Photoreal Landmark-Locked MPFB2 Artist Head + 3D French Braided Wavy Hair Module
Eliminates the "2012 Sims 3 plastic head" gap by:
  1. Measuring MPFB2's exact 3D pupil centers, chin, nose, and crown landmarks.
  2. Baking 2048x2048 World Position, World Normal, and RTX 2070 OptiX Cycles AO on the MPFB2 body.
  3. Landmark-locking `input_hunyuan_bust.png` (`ref_02` photoreal close-up: olive pores, freckles,
     arched natural brows, eyelids, nostril contours, glossy satin lips, neck/clavicle tone)
     onto MPFB2's artist quad face + harmonizing full-body skin RGB to match 100% seamlessly.
  4. Generating a real 2048x2048 derived micro-pore/lip-crease Normal Map + semantic Roughness Map
     (satin lips 0.24, dewy nose/cheeks 0.38, velvety skin 0.48, matte brows 0.78).
  5. Replacing MakeHuman's 2012 jagged `ponytail01` cap with smooth sculpted 3D Half-Up French
     Braided Wavy Hair (`ref_02` exact silhouette, zero `alphaTest` staircase hairline!) + 18K gold hoops.
"""

import math
import os
import bmesh
import bpy
import numpy as np
from mathutils import Vector, Euler

ROOT = r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v2-full-swarm"
TEX_DIR = os.path.join(ROOT, "assets", "textures")
REF_BUST = os.path.join(ROOT, "assets", "refs", "input_hunyuan_bust.png")
OMNI_PORTRAIT = os.path.join(ROOT, "assets", "refs", "omni_multiview", "omni_02_portrait_front.png")
MPFB_DATA = r"C:\Users\ckstn\AppData\Roaming\Blender Foundation\Blender\5.3\extensions\.user\user_default\mpfb\data"
os.makedirs(TEX_DIR, exist_ok=True)


def load_img_np(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape((h, w, 4))
    bpy.data.images.remove(img)
    return arr[:, :, :3].copy(), w, h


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
        rgb[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + rgb[y0, x1] * wx * (1.0 - wy)
        + rgb[y1, x0] * (1.0 - wx) * wy
        + rgb[y1, x1] * wx * wy
    )


def voronoi_dilate_skin(rgb, mask, passes=64):
    """Fill non-skin pixels strictly with nearest skin pixel so dark hair/bg NEVER bleeds onto cheeks/jaw."""
    h, w, _ = rgb.shape
    filled = rgb.copy()
    known = mask.copy()
    for _ in range(passes):
        if known.all():
            break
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
    return filled


def box_blur_2d(img2d, radius=2):
    out = img2d.copy()
    for _ in range(radius):
        p = np.pad(out, 1, mode="edge")
        out = (
            p[1:-1, 1:-1] * 4.0
            + (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 2.0
            + (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        ) / 16.0
    return out


def save_np_image(name, arr_rgb, path, colorspace="sRGB"):
    h, w = arr_rgb.shape[:2]
    img = bpy.data.images.new(name, width=w, height=h, alpha=False)
    img.colorspace_settings.name = colorspace
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if arr_rgb.ndim == 2:
        rgba[:, :, 0] = arr_rgb
        rgba[:, :, 1] = arr_rgb
        rgba[:, :, 2] = arr_rgb
    else:
        rgba[:, :, :3] = arr_rgb
    img.pixels.foreach_set(np.clip(rgba, 0.0, 1.0).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def bake_pos_norm_ao(scene, obj, res=2048, ao_res=1024):
    """Bake World Position (shifted +2), World Normal (0..1), and OptiX AO directly in object UV."""
    # Ensure ONLY obj is selected & active
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Temporarily disable Subsurf render levels mismatch? No, bake evaluated surface cleanly!
    mat = bpy.data.materials.new("_TempBakeSkin")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    geom_n = nt.nodes.new("ShaderNodeNewGeometry")
    bsdf_tmp = nt.nodes.new("ShaderNodeBsdfPrincipled")

    old_mats = list(obj.data.materials)
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    def _bake(src_sock, img_name, size, btype="EMIT", samples=1):
        img = bpy.data.images.new(img_name, width=size, height=size, alpha=True, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = img
        for n in nt.nodes:
            n.select = False
        tex_n.select = True
        nt.nodes.active = tex_n
        if src_sock is not None:
            em = nt.nodes.new("ShaderNodeEmission")
            nt.links.new(src_sock, em.inputs["Color"])
            nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])
        else:
            nt.links.new(bsdf_tmp.outputs["BSDF"], out_n.inputs["Surface"])
        scene.render.bake.margin = 10
        scene.cycles.samples = samples
        bpy.ops.object.bake(type=btype)
        arr = np.empty(size * size * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        return img, arr.reshape((size, size, 4))

    v_add = nt.nodes.new("ShaderNodeVectorMath")
    v_add.operation = "ADD"
    v_add.inputs[1].default_value = (2.0, 2.0, 2.0)
    nt.links.new(geom_n.outputs["Position"], v_add.inputs[0])
    img_p, pos_a = _bake(v_add.outputs["Vector"], "_TmpPos", res, "EMIT", 1)
    pos_xyz = pos_a[:, :, :3] - 2.0

    n_mul = nt.nodes.new("ShaderNodeVectorMath")
    n_mul.operation = "SCALE"
    n_mul.inputs["Scale"].default_value = 0.5
    n_add = nt.nodes.new("ShaderNodeVectorMath")
    n_add.operation = "ADD"
    n_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geom_n.outputs["Normal"], n_mul.inputs[0])
    nt.links.new(n_mul.outputs["Vector"], n_add.inputs[0])
    img_n, norm_a = _bake(n_add.outputs["Vector"], "_TmpNorm", res, "EMIT", 1)
    norm_xyz = norm_a[:, :, :3] * 2.0 - 1.0
    norm_xyz /= np.maximum(np.linalg.norm(norm_xyz, axis=2, keepdims=True), 1e-5)

    img_ao, ao_a = _bake(None, "_TmpAO", ao_res, "AO", 20)
    ao_2d = ao_a[:, :, 0].copy()

    bpy.data.images.remove(img_p)
    bpy.data.images.remove(img_n)
    bpy.data.images.remove(img_ao)
    obj.data.materials.clear()
    for m in old_mats:
        obj.data.materials.append(m)
    bpy.data.materials.remove(mat)
    return pos_xyz, norm_xyz, ao_2d


def bake_photoreal_face_skin(scene, human_obj, eyes_obj, prefix="mpfb2_photo", use_omni=False, target_neck_rgb=None):
    """
    Create landmark-locked 2K Photoreal Albedo + Micro-Normal + Roughness + AO
    directly on MPFB2's artist UV, color-harmonized across the ENTIRE body (zero seams!).
    When `use_omni=True`, projects the dead-straight 1080p `omni_02_portrait_front.png` frame
    (pores, freckles, symmetric eyes/brows, satin lips) and optionally syncs lower-neck RGB to `target_neck_rgb`!
    """
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    # 1. Measure EXACT 3D facial landmarks directly from MPFB2's evaluated eyes & head!
    eval_e = eyes_obj.evaluated_get(deps).to_mesh()
    e_pts = np.array([eyes_obj.matrix_world @ v.co for v in eval_e.vertices], dtype=np.float32)
    eyes_obj.evaluated_get(deps).to_mesh_clear()

    el = e_pts[e_pts[:, 0] < 0.0]
    er = e_pts[e_pts[:, 0] > 0.0]
    eye_l_x = float(np.median(el[:, 0]))
    eye_r_x = float(np.median(er[:, 0]))
    eye_cx = 0.5 * (eye_l_x + eye_r_x)
    eye_y = float(np.percentile(e_pts[:, 1], 10))  # front cornea Y
    eye_z = float(np.median(e_pts[:, 2]))
    ipd_3d = float(eye_r_x - eye_l_x)

    eval_h = human_obj.evaluated_get(deps).to_mesh()
    h_pts = np.array([human_obj.matrix_world @ v.co for v in eval_h.vertices], dtype=np.float32)
    human_obj.evaluated_get(deps).to_mesh_clear()

    # Chin bottom (front center below eye_z - 0.06)
    chin_band = h_pts[
        (np.abs(h_pts[:, 0] - eye_cx) < 0.015)
        & (h_pts[:, 1] < eye_y + 0.030)
        & (h_pts[:, 2] < eye_z - 0.065)
        & (h_pts[:, 2] > eye_z - 0.145)
    ]
    # Find frontmost-lowest chin contour point (lowest Z among front chin verts y < eye_y + 0.005)
    front_chin = chin_band[chin_band[:, 1] < eye_y + 0.010]
    chin_z = float(np.percentile(front_chin[:, 2], 4)) if len(front_chin) else (eye_z - 0.098)
    crown_z = float(h_pts[:, 2].max())
    head_cy = float(np.median(h_pts[h_pts[:, 2] > eye_z - 0.05, 1]))
    mouth_z = eye_z - 0.604 * (eye_z - chin_z)

    print(
        f"[PhotoHead] 3D Landmarks: ipd={ipd_3d:.4f}m, eye_cx={eye_cx:.4f}, eye_z={eye_z:.4f}, "
        f"mouth_z={mouth_z:.4f}, chin_z={chin_z:.4f}, crown_z={crown_z:.4f}",
        flush=True,
    )

    # 2. Bake 2048x2048 World Pos, Normal, and 1024x1024 OptiX AO on MPFB2 body
    # Hide all other scene objects (hair, lashes, clothes) during skin bake so hair NEVER casts hard AO streaks onto cheeks!
    hidden_state = {}
    for o in bpy.context.scene.objects:
        if o != human_obj and o.type == "MESH":
            hidden_state[o] = (o.hide_render, o.hide_viewport)
            o.hide_render = True
            o.hide_viewport = True
    RES = 2048
    pos_xyz, norm_xyz, ao_1k = bake_pos_norm_ao(scene, human_obj, res=RES, ao_res=1024)
    for o, (hr, hv) in hidden_state.items():
        o.hide_render = hr
        o.hide_viewport = hv

    # Upsample 1024 AO -> 2048 smoothly
    ao_2k = np.repeat(np.repeat(ao_1k, 2, axis=0), 2, axis=1)

    # 3. Load base MakeHuman CC0 skin (2048x2048) AND photoreal `input_hunyuan_bust.png` (814x814)
    base_skin_path = os.path.join(MPFB_DATA, "skins", "young_caucasian_female2", "young_lightskinned_female_diffuse2.png")
    base_raw, bw, bh = load_img_np(base_skin_path)
    if (bw, bh) != (RES, RES):
        # Simple bilinear resample to RES x RES
        gy, gx = np.mgrid[0:RES, 0:RES]
        base_skin = bilinear_sample(base_raw, gx * (bw / RES), gy * (bh / RES))
    else:
        base_skin = base_raw

    if use_omni and os.path.isfile(OMNI_PORTRAIT):
        bust_raw, rw, rh = load_img_np(OMNI_PORTRAIT)  # 1920x1080, row 0 = bottom (dead-straight 0-deg frontal!)
        # Exact verified landmarks from task-1229: L_EYE=(851,632), R_EYE=(1035,632), mouth_y=431, chin_y=305
        IMG_CX = 943.0
        IMG_EYE_Y = 632.0
        IMG_IPD = 184.0
        IMG_EYE_TO_CHIN = 327.0  # exact verified eye-to-chin distance for 100% dead-on lip/eye/nose lock!

        # Pure inner face oval strictly inside cheeks/forehead/chin (ZERO hair/ear/neon outline ever projects!)
        yy_b, xx_b = np.mgrid[0:rh, 0:rw]
        in_inner_face = (((xx_b - IMG_CX) / 160.0) ** 2 + ((yy_b - 565.0) / 245.0) ** 2) < 1.0
        bust_clean = voronoi_dilate_skin(bust_raw, in_inner_face, passes=80)

        # Gentle horizontal dusk-shadow leveling: left cheek is slightly shaded vs sunlit right cheek -> lift left smoothly!
        cheek_patch_l = bust_raw[520:585, 818:878]
        cheek_patch_r = bust_raw[520:585, 1008:1068]
        left_m = np.median(cheek_patch_l.reshape(-1, 3), axis=0)
        right_m = np.median(cheek_patch_r.reshape(-1, 3), axis=0)
        lr_ratio = np.clip(right_m / np.maximum(left_m, 0.05), 0.90, 1.38)
        left_t = np.clip((IMG_CX - xx_b) / 155.0, 0.0, 1.0)[:, :, None]
        bust_balanced = np.clip(bust_clean * (1.0 + left_t * (lr_ratio[None, None, :] - 1.0) * 0.78), 0.0, 1.0)
        # Photographically replace ONLY the tiny dusk-cast shadow inside the viewer-left nostril wing with the sunlit right nostril mirror!
        # (Zero patch, zero blur, 100% real 1080p pores & symmetric nostrils!)
        cx_i = int(round(IMG_CX))
        y0n, y1n = 486, 534
        dxn = 34
        left_slice = bust_balanced[y0n:y1n, cx_i - dxn:cx_i]
        right_mir = bust_balanced[y0n:y1n, cx_i:cx_i + dxn][:, ::-1, :]
        # Smooth Gaussian weight centered strictly on viewer-left nostril (cx_i - 16, y = 507)
        ny_g, nx_g = np.mgrid[y0n:y1n, cx_i - dxn:cx_i]
        w_nos = np.exp(-0.5 * ((nx_g - (IMG_CX - 16.0)) / 11.0) ** 2) * np.exp(-0.5 * ((ny_g - 507.0) / 10.0) ** 2)
        # Only lift pixels darker than the sunlit mirrored right nostril
        bust_balanced[y0n:y1n, cx_i - dxn:cx_i] = left_slice * (1.0 - 0.85 * w_nos[:, :, None]) + np.maximum(left_slice, right_mir) * (0.85 * w_nos[:, :, None])
        # Gentle neutral-studio albedo lift so Omni portrait isn't dark under WebGL2 lighting
        bust_balanced = np.clip((bust_balanced ** 0.94) * np.array([1.02, 1.01, 1.00], dtype=np.float32)[None, None, :], 0.0, 1.0)
        ref_med = np.median(bust_balanced[520:585, 1008:1068].reshape(-1, 3), axis=0)
        bal_med = ref_med.copy()
        print(f"  [OmniFace] Loaded 1080p dead-straight omni_02_portrait_front.png | left={left_m.round(3)} -> right={right_m.round(3)} | bal_med={bal_med.round(3)}", flush=True)
    else:
        bust_raw, rw, rh = load_img_np(REF_BUST)  # 814x814, row 0 = bottom

        # Build clean foreground skin+brow+lip mask on `input_hunyuan_bust.png`
        IMG_CX = 409.5
        IMG_EYE_Y = 519.5
        IMG_IPD = 187.0
        IMG_EYE_TO_CHIN = 237.5

        yy_b, xx_b = np.mgrid[0:rh, 0:rw]
        in_inner_face = (((xx_b - IMG_CX) / 122.0) ** 2 + ((yy_b - 480.0) / 176.0) ** 2) < 1.0
        bust_clean = voronoi_dilate_skin(bust_raw, in_inner_face, passes=64)

        cheek_patch = bust_raw[415:475, 295:355]
        cheek_patch_r = bust_raw[415:475, 465:525]
        ref_med = 0.5 * (np.median(cheek_patch.reshape(-1, 3), axis=0) + np.median(cheek_patch_r.reshape(-1, 3), axis=0))

        x_norm = (xx_b - IMG_CX) / 140.0
        left_m = np.median(cheek_patch.reshape(-1, 3), axis=0)
        right_m = np.median(cheek_patch_r.reshape(-1, 3), axis=0)
        lr_ratio = np.clip(left_m / np.maximum(right_m, 0.05), 0.85, 1.28)
        right_t = np.clip(x_norm, 0.0, 1.0)[:, :, None]
        bust_balanced = np.clip(bust_clean * (1.0 + right_t * (lr_ratio[None, None, :] - 1.0) * 0.65), 0.0, 1.0)
        bal_med = np.median(bust_balanced[415:475, 295:355].reshape(-1, 3), axis=0)

    # Sample MPFB2 cheek texels from baked pos_xyz
    tx, ty, tz = pos_xyz[:, :, 0], pos_xyz[:, :, 1], pos_xyz[:, :, 2]
    nx, ny, nz = norm_xyz[:, :, 0], norm_xyz[:, :, 1], norm_xyz[:, :, 2]

    mp_cheek_mask = (
        (np.abs(tx - eye_cx) > 0.020)
        & (np.abs(tx - eye_cx) < 0.052)
        & (tz > mouth_z)
        & (tz < eye_z - 0.015)
        & (ny < -0.5)
    )
    if mp_cheek_mask.sum() > 200:
        base_med = np.median(base_skin[mp_cheek_mask], axis=0)
    else:
        base_med = np.array([0.82, 0.67, 0.58], dtype=np.float32)

    # Match full-body harmonized skin to the EXACT balanced cheek luminance of `bust_balanced`!
    gain = np.clip(bal_med / np.maximum(base_med, 0.05), 0.45, 1.35)
    skin_harmonized = np.clip((base_skin ** 1.03) * gain[None, None, :], 0.0, 1.0)
    print(f"  [SkinHarmonize] bal_med={bal_med.round(3)}, base_med={base_med.round(3)}, gain={gain.round(3)}", flush=True)

    # 4. Exact Landmark-Locked Projection strictly for central facial features (brows, eyelids, nose, freckles, satin lips!)
    px_per_m_x = IMG_IPD / max(ipd_3d, 0.05)
    px_per_m_z = IMG_EYE_TO_CHIN / max(eye_z - chin_z, 0.08)
    px_per_m_x = 0.72 * px_per_m_x + 0.28 * px_per_m_z

    u_face = IMG_CX + (tx - eye_cx) * px_per_m_x
    v_face = IMG_EYE_Y + (tz - eye_z) * px_per_m_z
    col_proj = bilinear_sample(bust_balanced, u_face, v_face)

    # Ultra-smooth C1 inner face oval (slightly wider for crisp 1080p Omni cheeks/freckles while strictly INSIDE jawline!)
    rx_m = 0.052 if use_omni else 0.047
    rz_m = 0.098 if use_omni else 0.094
    dx_f = (tx - eye_cx) / rx_m
    dz_f = (tz - (eye_z - 0.016)) / rz_m
    r_f = np.sqrt(dx_f ** 2 + dz_f ** 2)
    s_f = np.clip((1.0 - r_f) / 0.44, 0.0, 1.0)
    face_oval = s_f * s_f * (3.0 - 2.0 * s_f)  # C1-continuous smoothstep!
    front_facing = np.clip((-ny - 0.30) / 0.42, 0.0, 1.0) * np.clip((head_cy - ty + 0.012) / 0.030, 0.0, 1.0)
    w_proj = np.clip(face_oval * front_facing, 0.0, 1.0)

    albedo_2k = skin_harmonized * (1.0 - w_proj[:, :, None]) + col_proj * w_proj[:, :, None]

    # Blend subtle OptiX Cycles AO (cavity darkening in nostrils, ear folds, under chin, eyelids)
    # BUT smoothly lift AO to 1.0 on the lower neck (tz < chin_z - 0.015) so neck join has ZERO dark AO band!
    ao_clean = np.clip(ao_2k, 0.0, 1.0)
    if target_neck_rgb is not None:
        neck_ao_w = np.clip((chin_z - 0.008 - tz) / 0.035, 0.0, 1.0)
        ao_clean = ao_clean * (1.0 - 0.85 * neck_ao_w) + 1.0 * (0.85 * neck_ao_w)
    ao_factor = 0.74 + 0.26 * ao_clean
    albedo_2k = np.clip(albedo_2k * ao_factor[:, :, None], 0.0, 1.0)

    # Optional Exact 0.00-Delta Neck Sync to Hunyuan Omni Chest/Neck RGB right across the neck join!
    if target_neck_rgb is not None:
        tgt = np.array(target_neck_rgb, dtype=np.float32)
        neck_sample_m = (tz >= chin_z - 0.068) & (tz <= chin_z - 0.018) & (np.abs(tx - eye_cx) < 0.042) & (ny < -0.45)
        cur_neck = np.median(albedo_2k[neck_sample_m], axis=0) if neck_sample_m.sum() > 80 else bal_med
        neck_gain = np.clip(tgt / np.maximum(cur_neck, 0.05), 0.70, 1.35)
        # Smooth vertical ramp from 0 at chin_z down to 1.0 at Z = chin_z - 0.045 (exact join zone!)
        t_ns = np.clip((chin_z + 0.002 - tz) / 0.048, 0.0, 1.0)
        t_ns = t_ns * t_ns * (3.0 - 2.0 * t_ns)
        albedo_2k = np.clip(albedo_2k * (1.0 + t_ns[:, :, None] * (neck_gain[None, None, :] - 1.0)), 0.0, 1.0)
        print(f"  [NeckSync] MPFB2 neck {cur_neck.round(3)} -> target Hunyuan Omni neck {tgt.round(3)} (gain={neck_gain.round(3)})", flush=True)

    # 5. Derive Real 2K Photographic Facial Micro-Normal Map (Pores, Brow Hairs, Lip Creases, Eyelids!)
    lum_a = 0.299 * albedo_2k[:, :, 0] + 0.587 * albedo_2k[:, :, 1] + 0.114 * albedo_2k[:, :, 2]
    # High-pass detail (removes low-frequency shading so normal map only captures real micro-relief!)
    low_freq = box_blur_2d(lum_a, radius=4)
    detail = (lum_a - low_freq)
    # Add fine procedural pore grain subtly everywhere on skin
    rng = np.random.default_rng(42)
    pores = rng.normal(0.0, 0.008, size=(RES, RES)).astype(np.float32)
    pores = box_blur_2d(pores, radius=1)
    height = detail * (1.8 * w_proj + 0.4) + pores

    # Sobel gradients -> OpenGL tangent-space Normal Map
    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 6.5
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 6.5
    nx_m = -gx
    ny_m = -gy
    nz_m = np.ones_like(height)
    nlen = np.sqrt(nx_m ** 2 + ny_m ** 2 + nz_m ** 2)
    norm_map = np.stack([
        0.5 + 0.5 * (nx_m / nlen),
        0.5 + 0.5 * (ny_m / nlen),
        0.5 + 0.5 * (nz_m / nlen),
    ], axis=2).astype(np.float32)

    # 6. Semantic Per-Texel 2K Facial Roughness Map (Glossy Satin Lips 0.24, Dewy T-zone 0.37, Velvety Skin 0.48, Matte Brows 0.78!)
    rough_2k = np.full((RES, RES), 0.48, dtype=np.float32)
    # Subtle glossy satin lips (exact landmark band around mouth_z)
    lip_mask = np.exp(-0.5 * ((tx - eye_cx) / 0.025) ** 2) * np.exp(-0.5 * ((tz - mouth_z) / 0.011) ** 2) * (ny < -0.35)
    # Subtle dewy nose tip & upper cheekbones
    nose_z = eye_z - 0.36 * (eye_z - chin_z)
    tzone_mask = (
        np.exp(-0.5 * ((tx - eye_cx) / 0.015) ** 2) * np.exp(-0.5 * ((tz - nose_z) / 0.022) ** 2)
        + np.exp(-0.5 * ((np.abs(tx - eye_cx) - 0.036) / 0.018) ** 2) * np.exp(-0.5 * ((tz - (eye_z - 0.022)) / 0.016) ** 2) * 0.7
    ) * (ny < -0.35)
    # Matte eyebrows (prevents oily brow reflection!)
    brow_mask = (
        np.exp(-0.5 * ((np.abs(tx - eye_cx) - 0.032) / 0.024) ** 2)
        * np.exp(-0.5 * ((tz - (eye_z + 0.021)) / 0.008) ** 2)
        * (ny < -0.35)
    )
    rough_2k = rough_2k - 0.24 * np.clip(lip_mask, 0.0, 1.0) - 0.10 * np.clip(tzone_mask, 0.0, 1.0) + 0.30 * np.clip(brow_mask, 0.0, 1.0)
    rough_2k = np.clip(rough_2k, 0.20, 0.85)

    # Save 2K Maps!
    alb_p = os.path.join(TEX_DIR, f"{prefix}_albedo.png")
    nrm_p = os.path.join(TEX_DIR, f"{prefix}_normal.png")
    rgh_p = os.path.join(TEX_DIR, f"{prefix}_roughness.png")
    img_alb = save_np_image(f"{prefix}_albedo", albedo_2k, alb_p, "sRGB")
    img_nrm = save_np_image(f"{prefix}_normal", norm_map, nrm_p, "Non-Color")
    img_rgh = save_np_image(f"{prefix}_roughness", rough_2k, rgh_p, "Non-Color")

    # Wire clean glTF 2.0 Photoreal Skin Material!
    mat = bpy.data.materials.new("MPFB2PhotoLatinaSkin")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.24
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.0055

    t_alb = nt.nodes.new("ShaderNodeTexImage"); t_alb.image = img_alb
    t_rgh = nt.nodes.new("ShaderNodeTexImage"); t_rgh.image = img_rgh
    t_nrm = nt.nodes.new("ShaderNodeTexImage"); t_nrm.image = img_nrm
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.55

    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    human_obj.data.materials.clear()
    human_obj.data.materials.append(mat)

    landmarks = {
        "eye_cx": eye_cx, "eye_y": eye_y, "eye_z": eye_z,
        "ipd": ipd_3d, "mouth_z": mouth_z, "chin_z": chin_z,
        "crown_z": crown_z, "head_cy": head_cy, "skin_rgb": ref_med,
    }
    return mat, landmarks


def attach_artist_long_wavy_hair(
    human_orig,
    deps,
    landmarks,
    name="LeonidaArtistWavyHair",
    trim_z=None,
    back_push=0.042,
    compress_lower_z=None,
    add_waves=False,
):
    """
    Use Official MakeHuman CC0 Artist `long01` Hair with Subsurf=2 + smooth Displace(3.2mm)
    for a silky, natural, artist-authored hairstyle matching `omni_02` / `omni_05` from all 360 degrees!
    Prefer `compress_lower_z=0.68` over `trim_z` so 100% of natural wispy feathered bottom tips stay intact
    (ZERO blunt broom-cut rectangle on the back!) + optional organic 3D beach-wave displacement!
    """
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    import blender_build_mpfb2 as mpfb_base

    hair_raw = HumanService.add_mhclo_asset(
        os.path.join(MPFB_DATA, "hair", "long01", "long01.mhclo"),
        human_orig, asset_type="Hair", subdiv_levels=2
    )
    disp = hair_raw.modifiers.new("HairLift", "DISPLACE")
    disp.strength = 0.0030
    disp.mid_level = 0.0
    bpy.context.view_layer.update()

    eval_deps = bpy.context.evaluated_depsgraph_get()
    hm = bpy.data.meshes.new_from_object(hair_raw.evaluated_get(eval_deps))
    hm.name = name + "Mesh"
    hair_obj = bpy.data.objects.new(name, hm)
    hair_obj.matrix_world = hair_raw.matrix_world.copy()
    bpy.context.collection.objects.link(hair_obj)
    hair_obj.data.polygons.foreach_set("use_smooth", [True] * len(hair_obj.data.polygons))
    bpy.data.objects.remove(hair_raw, do_unlink=True)

    bm = bmesh.new()
    bm.from_mesh(hair_obj.data)
    wm = hair_obj.matrix_world
    inv_wm = wm.inverted()
    if trim_z is not None:
        del_low = [f for f in bm.faces if (wm @ f.calc_center_median()).z < trim_z]
        if del_low:
            bmesh.ops.delete(bm, geom=del_low, context="FACES")
        loose_h = [v for v in bm.verts if len(v.link_faces) == 0]
        if loose_h:
            bmesh.ops.delete(bm, geom=loose_h, context="VERTS")

    head_cy = landmarks["head_cy"]
    for v in bm.verts:
        wp = wm @ v.co
        # Smoothly compress lower hair length vertically while keeping 100% of feathered wispy alpha tips!
        if compress_lower_z is not None and wp.z < 1.49:
            wp.z = 1.49 - (1.49 - wp.z) * compress_lower_z
        # Sweep front side strands gracefully behind ears (+Y) so cheekbones & 18K gold hoops show cleanly!
        if wp.z < 1.56 and wp.y < head_cy + 0.015 and abs(wp.x) > 0.056:
            t_ear = max(0.0, min(1.0, (1.56 - wp.z) / 0.12))
            wp.y += 0.022 * t_ear
            wp.x += (0.006 if wp.x > 0 else -0.006) * t_ear
        # Drape lower back hair smoothly OVER the closed burgundy leather jacket back (+Y)
        if wp.z < 1.475 and wp.y > head_cy - 0.012:
            t = max(0.0, min(1.0, (1.475 - wp.z) / 0.16))
            wp.y += back_push * (t ** 0.85)
        # Organic 3D beach waves matching `omni_05_back_fullbody.png`!
        if add_waves and wp.z < 1.49:
            tw = max(0.0, min(1.0, (1.49 - wp.z) / 0.14))
            wp.x += 0.0052 * tw * math.sin((wp.z - 1.49) * 54.0 + wp.x * 36.0)
            wp.y += 0.0044 * tw * math.cos((wp.z - 1.49) * 54.0 + wp.x * 24.0)
        v.co = inv_wm @ wp
    bm.to_mesh(hair_obj.data)
    bm.free()
    hair_obj.data.polygons.foreach_set("use_smooth", [True] * len(hair_obj.data.polygons))

    # Rich warm dark espresso-chestnut artist texture + Pass 5 hair normal map!
    h_img = mpfb_base.make_tinted_png(
        os.path.join(MPFB_DATA, "hair", "long01", "long01_diffuse.png"),
        os.path.join(TEX_DIR, "mpfb2_long01_espresso.png"),
        mult_rgb=(0.17, 0.105, 0.075), gamma=1.18
    )
    hair_mat = mpfb_base.make_gltf_pbr_mat(
        "MPFB2EspressoLongHair", h_img,
        normal_path=os.path.join(TEX_DIR, "face_hair_normal.png"),
        roughness=0.55, metallic=0.0, alpha_mode="BLEND", double_sided=True
    )
    h_bsdf = hair_mat.node_tree.nodes.get("Principled BSDF")
    if h_bsdf and "Specular IOR Level" in h_bsdf.inputs:
        h_bsdf.inputs["Specular IOR Level"].default_value = 0.22
    hair_obj.data.materials.clear()
    hair_obj.data.materials.append(hair_mat)
    print(f"[ArtistHair] Built Subsurf-2 CC0 Feathered Wavy Espresso Hair: {len(hair_obj.data.vertices)} verts", flush=True)
    return hair_obj


def build_sculpted_braided_wavy_hair(human_obj, landmarks, name="LeonidaBraidedWavesHair"):
    """
    Build lush, smooth 3D Half-Up French Braided Wavy Hair (`ref_02` exact silhouette!)
    directly around MPFB2's exact skull geometry:
      - Smooth curved center-parted crown dome (ZERO jagged `alphaTest` staircase hairline!)
      - Twin sculpted 3D French braids sweeping from center part back above both ears
      - 52 flowing wavy dark espresso shoulder/back ribbons cascading behind ears & over jacket back!
    Returns a single clean joined Mesh object with realistic hair strand albedo & normal maps!
    """
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_h = human_obj.evaluated_get(deps).to_mesh()
    pts = np.array([human_obj.matrix_world @ v.co for v in eval_h.vertices], dtype=np.float32)
    human_obj.evaluated_get(deps).to_mesh_clear()

    eye_cx = landmarks["eye_cx"]
    eye_y = landmarks["eye_y"]
    eye_z = landmarks["eye_z"]
    crown_z = landmarks["crown_z"]
    head_cy = landmarks["head_cy"]

    # Measure exact skull dome radii
    head_pts = pts[pts[:, 2] > eye_z - 0.03]
    head_rx = float(np.percentile(np.abs(head_pts[:, 0] - eye_cx), 96))
    head_y_min = float(np.percentile(head_pts[:, 1], 4))
    head_y_max = float(np.percentile(head_pts[:, 1], 98))
    skull_cz = eye_z + 0.022
    skull_cy = 0.5 * (head_y_min + head_y_max) + 0.008
    skull_ry = 0.5 * (head_y_max - head_y_min)
    skull_rz = crown_z - skull_cz

    print(f"[Hair3D] Skull center=({eye_cx:.4f},{skull_cy:.4f},{skull_cz:.4f}) r=({head_rx:.4f},{skull_ry:.4f},{skull_rz:.4f})", flush=True)

    # Hair PBR material using our Pass 5 directional hair strand albedo + normal maps!
    hair_mat = bpy.data.materials.new("LeonidaSculptedEspressoHair")
    hair_mat.use_nodes = True
    nt = hair_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.52
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.24
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
        bsdf.inputs["Coat Roughness"].default_value = 0.36

    hair_alb_p = os.path.join(TEX_DIR, "face_hair_albedo.png")
    hair_nrm_p = os.path.join(TEX_DIR, "face_hair_normal.png")
    if os.path.isfile(hair_alb_p):
        t_ha = nt.nodes.new("ShaderNodeTexImage")
        img_ha = bpy.data.images.load(hair_alb_p, check_existing=True)
        img_ha.colorspace_settings.name = "sRGB"
        t_ha.image = img_ha
        # Deepen warm espresso chestnut slightly
        mix_h = nt.nodes.new("ShaderNodeMix")
        mix_h.data_type = "RGBA"
        mix_h.blend_type = "MULTIPLY"
        mix_h.inputs["Factor"].default_value = 0.42
        mix_h.inputs["B"].default_value = (0.38, 0.24, 0.16, 1.0)
        nt.links.new(t_ha.outputs["Color"], mix_h.inputs["A"])
        nt.links.new(mix_h.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.045, 0.028, 0.019, 1.0)

    if os.path.isfile(hair_nrm_p):
        t_hn = nt.nodes.new("ShaderNodeTexImage")
        img_hn = bpy.data.images.load(hair_nrm_p, check_existing=True)
        img_hn.colorspace_settings.name = "Non-Color"
        t_hn.image = img_hn
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.72
        nt.links.new(t_hn.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    # Helper to build a smooth elliptical tapered 3D hair ribbon/tube in bmesh with clean along-strand UV!
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def add_strand(spine_pts, radii_x, radii_y, sides=7, u_offset=0.0):
        """Extrude an oriented elliptical tube along spine_pts with clean (u,v) hair strand coordinates."""
        n_seg = len(spine_pts)
        rings = []
        for i in range(n_seg):
            p = spine_pts[i]
            if i == 0:
                tang = (spine_pts[1] - spine_pts[0]).normalized()
            elif i == n_seg - 1:
                tang = (spine_pts[-1] - spine_pts[-2]).normalized()
            else:
                tang = (spine_pts[i + 1] - spine_pts[i - 1]).normalized()
            ref = Vector((0.0, 1.0, 0.0)) if abs(tang.y) < 0.88 else Vector((1.0, 0.0, 0.0))
            side = tang.cross(ref).normalized()
            up = side.cross(tang).normalized()
            rx = radii_x[i]
            ry = radii_y[i]
            ring = []
            for j in range(sides):
                ang = (2.0 * math.pi * j) / sides
                v_pos = p + side * (math.cos(ang) * rx) + up * (math.sin(ang) * ry)
                ring.append(bm.verts.new(v_pos))
            rings.append(ring)

        for i in range(n_seg - 1):
            v0 = i / max(n_seg - 1, 1)
            v1 = (i + 1) / max(n_seg - 1, 1)
            for j in range(sides):
                jn = (j + 1) % sides
                u0 = u_offset + (j / sides) * 0.25
                u1 = u_offset + ((j + 1) / sides) * 0.25
                try:
                    f = bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
                    f.smooth = True
                    f.loops[0][uv_layer].uv = (u0, v0)
                    f.loops[1][uv_layer].uv = (u1, v0)
                    f.loops[2][uv_layer].uv = (u1, v1)
                    f.loops[3][uv_layer].uv = (u0, v1)
                except ValueError:
                    pass

        # Cap start & end cleanly
        for cap_ring, rev in ((rings[0], True), (rings[-1], False)):
            vs = list(reversed(cap_ring)) if rev else cap_ring
            try:
                f = bm.faces.new(vs)
                f.smooth = True
            except ValueError:
                pass

    def skull_surface(az, el, lift=0.008):
        """
        Point on MPFB2's exact skull ellipsoid:
          az = 0 -> front (-Y), az = +-pi/2 -> temples (+-X), az = pi -> back (+Y)
          el = 0 -> eye/ear equator, el = pi/2 -> crown (+Z)
        """
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        x = eye_cx + (head_rx + lift) * ce * sa
        y = skull_cy - (skull_ry + lift) * ce * ca
        z = skull_cz + (skull_rz + lift) * se
        return Vector((x, y, z))

    # 1. Smooth Volumetric Center-Parted Crown Scalp & Swept Temples (38 overlapping sculpted locks!)
    # Sweeps naturally back from the center part above the forehead (ZERO jagged hairline!)
    for side_sign in (-1.0, 1.0):
        for k in range(19):
            t_k = k / 18.0  # 0 = front hairline near part -> 1 = rear nape
            spine = []
            rxs = []
            rys = []
            n_steps = 16
            # Hairline starts gently higher near part, curves smoothly along forehead down in front of ear!
            az_start = side_sign * (0.04 + 0.14 * (1.0 - t_k))
            el_start = 1.04 - 0.12 * t_k  # from forehead hairline back along center part
            for s in range(n_steps):
                u = s / (n_steps - 1)
                if t_k < 0.72:
                    # Sweep from center part outward over temple & back behind ear
                    az = side_sign * (0.04 + u * (1.75 + 0.55 * t_k))
                    el = el_start * (1.0 - u) + (0.08 + 0.28 * t_k) * u + 0.10 * math.sin(u * math.pi)
                    lift = 0.006 + 0.008 * math.sin(u * math.pi) + 0.003 * (1.0 - t_k)
                    p = skull_surface(az, max(el, -0.35), lift=lift)
                else:
                    # Rear crown sweeping straight down nape
                    az = side_sign * (0.06 + (t_k - 0.72) / 0.28 * 1.45 + 0.18 * math.sin(u * math.pi))
                    el = 1.42 - u * 1.95
                    p = skull_surface(az, el, lift=0.009)
                spine.append(p)
                taper = math.sin(u * math.pi) ** 0.45 * 0.75 + 0.25
                rxs.append(0.0125 * taper)
                rys.append(0.0065 * taper)
            add_strand(spine, rxs, rys, sides=6, u_offset=(k * 0.07) % 0.75)

    # 2. Twin Sculpted 3D French Braids (`ref_02` signature braided crown ridges above temples!)
    for side_sign in (-1.0, 1.0):
        for sub_rope in (0, 1, 2):
            phase = sub_rope * (2.0 * math.pi / 3.0)
            spine = []
            rxs = []
            rys = []
            n_steps = 36
            for s in range(n_steps):
                u = s / (n_steps - 1)
                az = side_sign * (0.14 + u * 2.15)
                el = 0.96 - u * 0.88 + 0.12 * math.sin(u * math.pi)
                # Interlocking 3-strand sinusoidal braid weave!
                weave_a = 10.5 * math.pi * u + phase
                d_el = 0.032 * math.sin(weave_a)
                d_lift = 0.013 + 0.0055 * math.cos(weave_a)
                p = skull_surface(az, el + d_el, lift=d_lift)
                spine.append(p)
                taper = (0.65 + 0.35 * math.sin(u * math.pi))
                rxs.append(0.0085 * taper)
                rys.append(0.0072 * taper)
            add_strand(spine, rxs, rys, sides=6, u_offset=sub_rope * 0.22)

    # 3. 54 Cascading Wavy Dark Espresso Locks Behind Ears & Over Closed Leather Jacket Back!
    # Flows cleanly down from behind ears / nape to mid-upper-back (Z ~ 1.24..1.34) with natural beach waves!
    rng = np.random.default_rng(108)
    for k in range(54):
        frac = k / 53.0  # spans from left behind-ear (-1.65 rad) across back (pi) to right behind-ear (+1.65 rad)
        az0 = -1.62 + frac * 3.24  # -1.62 .. 0 (wait: back is +-pi! Map around back!)
        # Map azimuth across the BACK hemisphere: from +1.48 rad (right behind ear) through pi (center back) to +4.80 rad (left behind ear)
        az_back = 1.48 + frac * (2.0 * math.pi - 2.96)
        layer = k % 3  # 0 = inner fill, 1 = mid body, 2 = outer wavy framing locks
        wave_freq = 2.6 + rng.uniform(-0.35, 0.45)
        wave_phase = rng.uniform(0.0, 2.0 * math.pi)
        drop_len = 0.24 + 0.09 * math.sin(frac * math.pi) + rng.uniform(-0.025, 0.030)
        el_start = 0.32 + 0.14 * layer + rng.uniform(-0.06, 0.06)

        spine = []
        rxs = []
        rys = []
        n_steps = 18
        p_top = skull_surface(az_back, el_start, lift=0.010 + 0.006 * layer)
        for s in range(n_steps):
            u = s / (n_steps - 1)
            if u < 0.25:
                # Hug skull curve smoothly down to nape
                t_u = u / 0.25
                p = skull_surface(az_back, el_start * (1.0 - t_u) - 0.35 * t_u, lift=0.012 + 0.006 * layer)
            else:
                t_d = (u - 0.25) / 0.75
                p_nape = skull_surface(az_back, -0.35, lift=0.012 + 0.006 * layer)
                # Flare smoothly outward over shoulders & closed leather jacket back (+Y so ZERO clipping into jacket!)
                out_dir = Vector((math.sin(az_back), -math.cos(az_back), 0.0)).normalized()
                # Push slightly further back (+Y) near shoulder blades (Z ~ 1.35..1.42) so hair drapes OVER collar!
                shoulder_push = 0.036 * math.sin(min(t_d * 1.15, 1.0) * math.pi * 0.85) + 0.018 * t_d
                side_spread = 0.022 * t_d * math.sin(az_back)
                wave_x = 0.0085 * (0.3 + 0.7 * t_d) * math.sin(t_d * wave_freq * math.pi + wave_phase)
                wave_y = 0.0065 * (0.3 + 0.7 * t_d) * math.cos(t_d * wave_freq * math.pi + wave_phase)
                p = Vector((
                    p_nape.x + out_dir.x * shoulder_push + side_spread + wave_x,
                    p_nape.y + out_dir.y * shoulder_push + 0.016 * t_d + wave_y,
                    p_nape.z - drop_len * t_d,
                ))
            spine.append(p)
            # Taper smoothly to delicate wavy points at bottom tips!
            w_taper = (1.0 - 0.78 * (u ** 1.6)) * (0.85 + 0.15 * math.sin(u * math.pi))
            rxs.append((0.0135 if layer < 2 else 0.0095) * w_taper)
            rys.append((0.0075 if layer < 2 else 0.0055) * w_taper)
        add_strand(spine, rxs, rys, sides=6, u_offset=(k * 0.11) % 0.75)

    # 4. Soft Wispy Temple Framing Strands (4 delicate locks near temples/ears matching `ref_02`!)
    for side_sign in (-1.0, 1.0):
        for j in (0, 1):
            spine = []
            rxs = []
            rys = []
            az_s = side_sign * (1.28 + 0.12 * j)
            for s in range(12):
                u = s / 11.0
                p0 = skull_surface(az_s, 0.55 - u * 0.90, lift=0.009 + 0.004 * u)
                p = Vector((
                    p0.x + side_sign * 0.008 * u + 0.004 * math.sin(u * 6.0),
                    p0.y + 0.014 * (u ** 1.4),
                    p0.z - 0.055 * (u ** 1.5),
                ))
                spine.append(p)
                tp = max(0.18, 1.0 - 0.80 * u)
                rxs.append(0.0055 * tp)
                rys.append(0.0035 * tp)
            add_strand(spine, rxs, rys, sides=5, u_offset=0.15 * j)

    mesh = bpy.data.meshes.new(name + "Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    hair_obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(hair_obj)
    hair_obj.data.materials.append(hair_mat)
    print(f"[Hair3D] Built sculpted 3D French Braided Wavy Hair: {len(mesh.vertices)} verts, {len(mesh.polygons)} polys", flush=True)
    return hair_obj


def add_gold_hoops_and_chains(human_obj, landmarks, with_chains=True):
    """Build crisp 18K brushed-gold hoop earrings & optional double gold chain necklaces hugging MPFB2's exact anatomy."""
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_h = human_obj.evaluated_get(deps).to_mesh()
    pts = np.array([human_obj.matrix_world @ v.co for v in eval_h.vertices], dtype=np.float32)
    human_obj.evaluated_get(deps).to_mesh_clear()

    eye_cx = landmarks["eye_cx"]
    eye_z = landmarks["eye_z"]
    head_cy = landmarks["head_cy"]

    gold_mat = bpy.data.materials.new("Leonida18KGold")
    gold_mat.use_nodes = True
    bsdf = gold_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.95, 0.77, 0.34, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.97
        bsdf.inputs["Roughness"].default_value = 0.17

    objs = []
    # Measure exact ear max X & earlobe Z
    ear_pts = pts[(pts[:, 2] >= eye_z - 0.065) & (pts[:, 2] <= eye_z + 0.015)]
    ear_max_x = float(np.percentile(np.abs(ear_pts[:, 0] - eye_cx), 99)) if len(ear_pts) else 0.078
    ear_z = eye_z - 0.052
    ear_y = head_cy + 0.008

    for side_sign, tag in ((-1.0, "L"), (1.0, "R")):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0165, minor_radius=0.0012,
            major_segments=36, minor_segments=12,
            location=(eye_cx + side_sign * (ear_max_x - 0.006), ear_y, ear_z),
            rotation=(0.0, math.radians(90.0), math.radians(side_sign * 12.0)),
        )
        hoop = bpy.context.active_object
        hoop.name = f"LeonidaGoldHoop_{tag}"
        hoop.data.materials.append(gold_mat)
        hoop.data.polygons.foreach_set("use_smooth", [True] * len(hoop.data.polygons))
        objs.append(hoop)

    if with_chains:
        # Drape 2 delicate 18K gold chains cleanly around MPFB2's exact neck & collarbones!
        neck_pts = pts[(pts[:, 2] >= 1.38) & (pts[:, 2] <= 1.43) & (np.abs(pts[:, 0] - eye_cx) < 0.09)]
        ny_front = float(np.percentile(neck_pts[:, 1], 5)) if len(neck_pts) else -0.055
        ny_back = float(np.percentile(neck_pts[:, 1], 95)) if len(neck_pts) else 0.035
        nc_y = 0.5 * (ny_front + ny_back)
        rx_n = 0.056
        ry_n = 0.5 * (ny_back - ny_front) + 0.006

        for idx, (z_back, drop_front, r_scale) in enumerate([(1.415, 0.052, 1.02), (1.412, 0.078, 1.12)]):
            bm = bmesh.new()
            n_seg = 48
            sides = 8
            r_tube = 0.0014
            spine = []
            for i in range(n_seg):
                ang = (2.0 * math.pi * i) / n_seg  # 0 = front (-Y)
                ca, sa = math.cos(ang), math.sin(ang)
                front_w = max(0.0, ca) ** 1.35
                x = eye_cx + rx_n * r_scale * sa
                y = nc_y - (ry_n * r_scale + 0.018 * front_w) * ca
                z = z_back - drop_front * front_w
                spine.append(Vector((x, y, z)))
            rings = []
            for i in range(n_seg):
                p = spine[i]
                tang = (spine[(i + 1) % n_seg] - spine[(i - 1) % n_seg]).normalized()
                up = Vector((0, 0, 1))
                side = tang.cross(up).normalized()
                up2 = side.cross(tang).normalized()
                ring = [bm.verts.new(p + side * (math.cos(2 * math.pi * j / sides) * r_tube) + up2 * (math.sin(2 * math.pi * j / sides) * r_tube)) for j in range(sides)]
                rings.append(ring)
            for i in range(n_seg):
                inext = (i + 1) % n_seg
                for j in range(sides):
                    jn = (j + 1) % sides
                    f = bm.faces.new((rings[i][j], rings[i][jn], rings[inext][jn], rings[inext][j]))
                    f.smooth = True
            cm = bpy.data.meshes.new(f"GoldChain_{idx}Mesh")
            bm.to_mesh(cm)
            bm.free()
            co = bpy.data.objects.new(f"LeonidaGoldChain_{idx}", cm)
            bpy.context.collection.objects.link(co)
            co.data.materials.append(gold_mat)
            objs.append(co)

    return objs
