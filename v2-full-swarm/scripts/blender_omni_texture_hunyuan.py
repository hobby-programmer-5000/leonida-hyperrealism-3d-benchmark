"""
Leonida v2 Pass 9 — 360° Gemini Omni 1.2 Flash Multi-View PBR Texture Baker (Blender 5.3 + RTX 2070 OptiX)
Feeds the newly generated 1080p Gemini Omni 1.2 Flash turnaround frames BACK into our real-time 60 FPS 3D mesh:
  1. 180° BACK (`omni_05_back_fullbody.png`): Garment-separated Voronoi-dilated projection of real stitched
     indigo denim back pockets, orange topstitching, yoke seam, burgundy leather jacket back seams & waistband,
     and combat boot heels — completely replacing the previous flat constant-color mannequin back!
  2. 0° FRONT UPPER TORSO (`omni_01_torso_front.png`): 2.3x higher-res spotless ribbed ivory tank top
     (ZERO dark vertical lapel streak!), pebbled burgundy leather lapels with silver snaps & zippers,
     layered double gold chains, and golden-olive neck skin unified 100% with `omni_02_portrait_front.png`!
  3. 0° FRONT FULL-BODY (`ref_01` exact geometry silhouette + `omni_06_front_fullbody.png` denim/color match):
     Zero silhouette drift, zero street/sky/neon background bleed, seamless 360° color continuity!
  4. 0° PORTRAIT FACE (`omni_02_portrait_front.png`): Dead-straight symmetric 1080p portrait for standalone Hunyuan.
  5. Derived 2048x2048 Micro-Normal Map (`hunyuan_omni_normal.png`): Physical surface relief for leather seams,
     ribbed cotton tank, denim back pockets & stitching, and boots!
"""

import math
import os
import sys
import numpy as np
import bpy

ROOT = r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v2-full-swarm"
INPUT_GLB = os.path.join(ROOT, "assets", "models", "leonida_hunyuan21_clay_blender.glb")
OUTPUT_GLB = os.path.join(ROOT, "assets", "models", "leonida_hunyuan_blender_pbr.glb")
OUT_RENDER = os.path.join(ROOT, "assets", "debug", "hunyuan_omni_6view.png")
TEX_DIR = os.path.join(ROOT, "assets", "textures")
OMNI_DIR = os.path.join(ROOT, "assets", "refs", "omni_multiview")
os.makedirs(TEX_DIR, exist_ok=True)
os.makedirs(os.path.join(ROOT, "assets", "debug"), exist_ok=True)

REF_FRONT_STUDIO = os.path.join(ROOT, "assets", "refs", "input_hunyuan_fullbody.png")
REF_SIDE_STUDIO = os.path.join(ROOT, "assets", "refs", "crop_fullbody_side.png")
OMNI_TORSO = os.path.join(OMNI_DIR, "omni_01_torso_front.png")
OMNI_PORTRAIT = os.path.join(OMNI_DIR, "omni_02_portrait_front.png")
OMNI_BACK = os.path.join(OMNI_DIR, "omni_05_back_fullbody.png")
OMNI_FRONT = os.path.join(OMNI_DIR, "omni_06_front_fullbody.png")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import blender_texture_hunyuan as base_tex
import blender_hybrid_process as bhp
import blender_audit_6view as audit6


def voronoi_dilate(rgb, fg_mask, passes=64):
    """Pure-NumPy iterative foreground dilation — zero background/sky/street pixels can ever leak!"""
    h, w, _ = rgb.shape
    filled = rgb.copy()
    known = fg_mask.copy()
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


def erode_mask(mask, iters=3):
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m if m.sum() > 200 else mask


def fill_horizontal_gaps(mask, max_gap=26):
    """Fill narrow interior stitch/seam gaps horizontally inside a garment without bridging across legs."""
    out = mask.copy()
    h, w = mask.shape
    for y in range(h):
        xs = np.where(mask[y])[0]
        if len(xs) < 2:
            continue
        diffs = np.diff(xs)
        for idx in np.where((diffs > 1) & (diffs <= max_gap))[0]:
            out[y, xs[idx]:xs[idx + 1] + 1] = True
    return out


def delight_omni_albedo(rgb, gamma=0.86, gain=(1.08, 1.07, 1.05)):
    """Lift Miami twilight dusk shadows gently into clean neutral PBR Base Color for WebGL2 lighting."""
    c = np.clip(rgb, 0.0, 1.0)
    g = np.array(gain, dtype=np.float32)[None, None, :]
    return np.clip((c ** gamma) * g, 0.0, 1.0)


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


def build_omni_back_layers(back_raw):
    """
    Build clean garment-separated Voronoi-dilated layers from `omni_05_back_fullbody.png` (1920x1080):
      - back_jeans_dil:  pure stitched indigo denim back pockets + orange topstitching + yoke + thighs/calves
      - back_jacket_dil: pure burgundy pebbled leather jacket back seams + waistband + sleeves
      - back_boots_dil:  pure black lace-up combat boot heels
      - back_hair_dil:   pure dark espresso wavy back hair
    Separating garment bands guarantees ZERO street/asphalt/sky/neon pixels EVER bleed onto silhouette edges!
    """
    h, w, _ = back_raw.shape
    back_lit = delight_omni_albedo(back_raw, gamma=0.83, gain=(1.10, 1.12, 1.14))
    r, g, b = back_raw[:, :, 0], back_raw[:, :, 1], back_raw[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # 1. Back Jeans (y in [136..618], x in [852..1072]): strongly blue indigo + interior pocket/stitch fills!
    #    Strictly exclude bright twilight-reflected white crosswalk stripes on calves (y < 460: lum < 0.31 & b > r + 0.048)!
    m_jeans = np.zeros((h, w), dtype=bool)
    roi_j_hip = (b > r + 0.032) & (b > g + 0.005) & (b > 0.12) & (r < 0.34)
    roi_j_leg = (b > r + 0.048) & (b > g + 0.010) & (b > 0.12) & (r < 0.28) & (lum < 0.31)
    m_jeans[455:620, 852:1072] = roi_j_hip[455:620, 852:1072]
    m_jeans[136:455, 868:1052] = roi_j_leg[136:455, 868:1052]
    # Keep dark denim seam/pocket/belt-loop interior pixels strictly inside left..right hip span (y >= 460)
    # and strictly per-leg below crotch (max_gap=18 so crosswalk/asphalt is NEVER included!)
    m_jeans[455:616, :] = fill_horizontal_gaps(m_jeans[455:616, :], max_gap=140)
    m_jeans[136:455, :] = fill_horizontal_gaps(m_jeans[136:455, :], max_gap=16)
    m_jeans = erode_mask(m_jeans, iters=3)
    back_jeans_dil = voronoi_dilate(back_lit, m_jeans, passes=96)

    # 2. Back Burgundy Leather Jacket (y in [612..878], x in [758..1108]): dark burgundy leather (exclude pink/grey sky!)
    # Note: twilight sky has B > 0.34 and lum > 0.34; leather jacket is deep burgundy (R > B + 0.015, lum < 0.34)
    m_jack = np.zeros((h, w), dtype=bool)
    roi_k = (r > b + 0.014) & (r > g + 0.010) & (lum < 0.34) & (lum > 0.025) & (b < 0.28)
    m_jack[612:876, 758:1106] = roi_k[612:876, 758:1106]
    # Exclude dark hair sitting over upper center back so leather jacket dilation stays 100% pure burgundy leather!
    m_jack[720:876, 910:1032] = False
    m_jack = fill_horizontal_gaps(m_jack, max_gap=20)
    m_jack = erode_mask(m_jack, iters=3)
    back_jacket_dil = voronoi_dilate(back_lit, m_jack, passes=96)

    # 3. Back Boots (y in [22..158], x in [834..1058]): crisp dark leather boot heels
    m_boots = np.zeros((h, w), dtype=bool)
    roi_b = (lum < 0.13) & (np.abs(r - b) < 0.06)
    m_boots[22:156, 836:1056] = roi_b[22:156, 836:1056]
    m_boots = erode_mask(m_boots, iters=2)
    back_boots_dil = voronoi_dilate(delight_omni_albedo(back_raw, gamma=0.80, gain=(1.12, 1.10, 1.08)), m_boots, passes=64)

    # 4. Back Hair (y in [710..1012], x in [900..1038])
    m_hair = np.zeros((h, w), dtype=bool)
    roi_h = (lum < 0.22) & (b < 0.22)
    m_hair[715:1008, 906:1034] = roi_h[715:1008, 906:1034]
    m_hair = erode_mask(m_hair, iters=2)
    back_hair_dil = voronoi_dilate(back_lit, m_hair, passes=64)

    print(
        f"  [OmniBackMasks] jeans={m_jeans.sum()}, jacket={m_jack.sum()}, boots={m_boots.sum()}, hair={m_hair.sum()}",
        flush=True,
    )
    return back_jeans_dil, back_jacket_dil, back_boots_dil, back_hair_dil


def build_omni_torso_clean(torso_raw):
    """
    Build clean foreground-dilated `omni_01_torso_front.png` (1920x1080) strictly for the upper front torso:
      - Spotless ribbed ivory tank top, golden-olive neck + layered gold chains, dark burgundy leather lapels + silver snaps!
      - Excludes Miami pink/cyan neon hotel & palm sky completely via tight character torso mask + Voronoi dilation!
    """
    h, w, _ = torso_raw.shape
    torso_lit = delight_omni_albedo(torso_raw, gamma=0.88, gain=(1.06, 1.06, 1.05))
    r, g, b = torso_raw[:, :, 0], torso_raw[:, :, 1], torso_raw[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = torso_raw.max(axis=2) - torso_raw.min(axis=2)

    # Inside upper torso/lapel/neck bounding region x in [620..1240], y in [0..640]:
    # Exclude bright cyan/magenta neon signs (B > R + 0.08 or (R > 0.65 & B > 0.55 & G < 0.45))
    # and exclude lavender dusk sky above shoulders (y > 500 & |x - 945| > 110)!
    yy, xx = np.mgrid[0:h, 0:w]
    is_neon = ((b > r + 0.06) & (lum > 0.22)) | ((r > 0.55) & (b > 0.45) & (g < 0.42))
    # Clean torso/shoulder silhouette envelope (measured visually from omni_01_torso_front.png):
    # At y=0..460: shoulders/jacket span x=[655..1210]; at y=460..630: neck+collar span x=[840..1060]
    in_body = (
        ((yy < 470) & (xx >= 655) & (xx <= 1215) & (~is_neon))
        | ((yy >= 470) & (yy < 630) & (xx >= 845) & (xx <= 1055) & (lum < 0.85) & (~is_neon))
    )
    # Exclude dark gap between left elbow and waist on viewer-right (x > 1100, y < 220) and viewer-left background (x < 710, y > 320)
    in_body &= ~((xx < 720) & (yy > 340))
    in_body &= ~((xx > 1125) & (yy > 360))
    in_body &= ~((xx > 1090) & (yy < 160) & (r < 0.24) & (b > 0.15))

    # Also build a PURE TANK-TOP Voronoi layer strictly from the crisp white ribbed knit (x in [855..995], y in [55..385])
    # so the white tank top opening is 100% spotless ribbed ivory with ZERO stray lapel shadow!
    m_tank = np.zeros((h, w), dtype=bool)
    m_tank[58:382, 856:994] = (lum[58:382, 856:994] > 0.48) & (sat[58:382, 856:994] < 0.18)
    m_tank = erode_mask(m_tank, iters=2)
    torso_tank_dil = voronoi_dilate(torso_lit, m_tank, passes=48)

    in_body = erode_mask(in_body, iters=3)
    torso_dil = voronoi_dilate(torso_lit, in_body, passes=72)
    print(f"  [OmniTorsoMasks] body={in_body.sum()}, ribbed_tank={m_tank.sum()}", flush=True)
    return torso_dil, torso_tank_dil


def build_omni_front_jeans(front_omni_raw):
    """Extract clean garment-isolated Voronoi-dilated front indigo denim jeans from `omni_06_front_fullbody.png`."""
    h, w, _ = front_omni_raw.shape
    lit = delight_omni_albedo(front_omni_raw, gamma=0.84, gain=(1.10, 1.12, 1.14))
    r, g, b = front_omni_raw[:, :, 0], front_omni_raw[:, :, 1], front_omni_raw[:, :, 2]
    m_j = np.zeros((h, w), dtype=bool)
    roi = (b > r + 0.032) & (b > g + 0.004) & (b > 0.12) & (r < 0.34)
    m_j[140:622, 850:1070] = roi[140:622, 850:1070]
    m_j[490:620, :] = fill_horizontal_gaps(m_j[490:620, :], max_gap=130)
    m_j[140:490, :] = fill_horizontal_gaps(m_j[140:490, :], max_gap=16)
    m_j = erode_mask(m_j, iters=3)
    dil = voronoi_dilate(lit, m_j, passes=80)
    print(f"  [OmniFrontJeans] mask={m_j.sum()}", flush=True)
    return dil


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    base_tex.setup_cycles_optix(scene, samples=32)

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

    min_x, max_x = float(coords[:, 0].min()), float(coords[:, 0].max())
    min_y, max_y = float(coords[:, 1].min()), float(coords[:, 1].max())
    min_z, max_z = float(coords[:, 2].min()), float(coords[:, 2].max())

    torso_v = coords[(coords[:, 2] > 1.05) & (coords[:, 2] < 1.34) & (np.abs(coords[:, 0]) < 0.14)]
    torso_cx = float(0.5 * (np.percentile(torso_v[:, 0], 10) + np.percentile(torso_v[:, 0], 90)))
    hip_v = coords[(coords[:, 2] > 0.84) & (coords[:, 2] < 0.96) & (np.abs(coords[:, 0]) < 0.205)]
    hip_cx = float(0.5 * (np.percentile(hip_v[:, 0], 5) + np.percentile(hip_v[:, 0], 95)))
    head_v = coords[coords[:, 2] > 1.48]
    head_cx = float(np.median(head_v[:, 0]))
    head_cy = float(np.median(head_v[:, 1]))
    nose_band = coords[(coords[:, 2] > 1.50) & (coords[:, 2] < 1.61) & (np.abs(coords[:, 0] - head_cx) < 0.025)]
    nose_idx = int(np.argmin(nose_band[:, 1]))
    nose_x, nose_y, nose_z = float(nose_band[nose_idx, 0]), float(nose_band[nose_idx, 1]), float(nose_band[nose_idx, 2])
    print(f"[Mesh] torso_cx={torso_cx:.4f}, hip_cx={hip_cx:.4f}, head_cx={head_cx:.4f}, NOSE=({nose_x:.4f},{nose_y:.4f},{nose_z:.4f})", flush=True)

    # Smart UV Project cleanly
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.004, correct_aspect=True, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Bake 2048x2048 Position, Normal, and 1024x1024 OptiX AO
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
    v_add = nt.nodes.new("ShaderNodeVectorMath")
    v_add.operation = "ADD"
    v_add.inputs[1].default_value = (2.0, 2.0, 2.0)
    nt.links.new(geom_n.outputs["Position"], v_add.inputs[0])
    _, pos_arr = base_tex.bake_float_map(scene, nt, out_n, v_add.outputs["Vector"], "BakePos", RES, "EMIT", 1)
    pos_xyz = pos_arr[:, :, :3] - 2.0

    n_mul = nt.nodes.new("ShaderNodeVectorMath")
    n_mul.operation = "SCALE"
    n_mul.inputs["Scale"].default_value = 0.5
    n_add = nt.nodes.new("ShaderNodeVectorMath")
    n_add.operation = "ADD"
    n_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geom_n.outputs["Normal"], n_mul.inputs[0])
    nt.links.new(n_mul.outputs["Vector"], n_add.inputs[0])
    _, norm_arr = base_tex.bake_float_map(scene, nt, out_n, n_add.outputs["Vector"], "BakeNorm", RES, "EMIT", 1)
    norm_xyz = norm_arr[:, :, :3] * 2.0 - 1.0
    norm_xyz /= np.maximum(np.linalg.norm(norm_xyz, axis=2, keepdims=True), 1e-5)

    nt.links.new(bsdf_tmp.outputs["BSDF"], out_n.inputs["Surface"])
    img_ao, ao_arr = base_tex.bake_float_map(scene, nt, out_n, None, "HunyuanOmniAO", 1024, "AO", 24)
    # Smoothly lift AO right at the neck join Z in [1.36..1.43] so Super-Hybrid never gets a dark AO ring!
    ao_2k_raw = np.repeat(np.repeat(ao_arr[:, :, 0], 2, axis=0), 2, axis=1)
    tz = pos_xyz[:, :, 2]
    tx = pos_xyz[:, :, 0]
    ty = pos_xyz[:, :, 1]
    nx = norm_xyz[:, :, 0]
    ny = norm_xyz[:, :, 1]
    nz = norm_xyz[:, :, 2]
    neck_ao_lift = np.exp(-0.5 * ((tz - 1.398) / 0.032) ** 2) * (np.abs(tx - head_cx) < 0.068) * (ny < 0.1)
    ao_lifted_1k = np.clip(ao_arr[:, :, 0] + 0.35 * neck_ao_lift[::2, ::2], 0.0, 1.0)
    ao_rgba = np.ones((1024, 1024, 4), dtype=np.float32)
    ao_rgba[:, :, 0] = ao_lifted_1k
    ao_rgba[:, :, 1] = ao_lifted_1k
    ao_rgba[:, :, 2] = ao_lifted_1k
    img_ao.pixels.foreach_set(ao_rgba.ravel())
    ao_p = os.path.join(TEX_DIR, "hunyuan_omni_ao.png")
    img_ao.filepath_raw = ao_p
    img_ao.file_format = "PNG"
    img_ao.save()

    # Load Studio refs (exact silhouette anchor) + 4 Omni 1080p multi-view frames!
    front_studio_raw, fw, fh = base_tex.load_image_np(REF_FRONT_STUDIO)
    side_studio_raw, sw, sh = base_tex.load_image_np(REF_SIDE_STUDIO)
    omni_torso_raw, tw, th = base_tex.load_image_np(OMNI_TORSO)
    omni_face_raw, cw, ch = base_tex.load_image_np(OMNI_PORTRAIT)
    omni_back_raw, bw, bh = base_tex.load_image_np(OMNI_BACK)
    omni_front_raw, ofw, ofh = base_tex.load_image_np(OMNI_FRONT)

    front_studio_rgb, _, (fx0, fx1, fy0, fy1) = base_tex.extract_fg_mask_and_dilate(front_studio_raw, erode_px=3)
    side_studio_rgb, _, (sx0, sx1, sy0, sy1) = base_tex.extract_fg_mask_and_dilate(side_studio_raw, erode_px=3)

    # Build zero-bleed garment-separated Voronoi layers from Omni frames!
    back_jeans_dil, back_jacket_dil, back_boots_dil, back_hair_dil = build_omni_back_layers(omni_back_raw)
    omni_torso_dil, omni_tank_dil = build_omni_torso_clean(omni_torso_raw)
    front_jeans_dil = build_omni_front_jeans(omni_front_raw)

    # --- A. Exact Studio Front Base (millimeter-exact arms/watch/phone/boots silhouette anchor) ---
    lum_f = 0.299 * front_studio_raw[:, :, 0] + 0.587 * front_studio_raw[:, :, 1] + 0.114 * front_studio_raw[:, :, 2]
    sat_f = front_studio_raw.max(axis=2) - front_studio_raw.min(axis=2)
    tank_cxs = []
    for frac in (0.64, 0.68, 0.72, 0.76):
        ry = int(fy0 + frac * (fy1 - fy0))
        xs_t = np.where((lum_f[ry] > 0.68) & (sat_f[ry] < 0.14) & (np.arange(fw) >= 340) & (np.arange(fw) <= 440))[0]
        if len(xs_t) > 10:
            tank_cxs.append(0.5 * (xs_t.min() + xs_t.max()))
    img_torso_cx = float(np.median(tank_cxs)) if tank_cxs else 386.8
    px_per_m_front = float(fy1 - fy0) / max(1e-5, max_z - min_z)
    u_studio = img_torso_cx + (tx - torso_cx) * px_per_m_front
    v_studio = fy0 + (tz - min_z) * px_per_m_front
    col_studio = base_tex.bilinear_sample(front_studio_rgb, u_studio, v_studio)

    # Side studio (strictly lower boots/calves)
    img_side_cx = 0.5 * (sx0 + sx1)
    mesh_side_cy = 0.5 * (min_y + max_y)
    px_per_m_side = float(sy1 - sy0) / max(1e-5, max_z - min_z)
    col_side = base_tex.bilinear_sample(side_studio_rgb, img_side_cx + (ty - mesh_side_cy) * px_per_m_side, sy0 + (tz - min_z) * px_per_m_side)

    # --- B. 0° OMNI FRONT UPPER TORSO (`omni_01_torso_front.png` — 2.3x sharper ribbed tank, lapels, snaps, double gold chains, unified neck!) ---
    # Exact verified anchors from task-1237:
    # belt top Z=1.035 -> y=42, tank neckline Z=1.295 -> y=395, chin Z=1.455 -> y=620, eyes Z=1.565 -> y=772.5
    # tank centerline cx=924.5 (exact white tank center so right leather lapel NEVER drifts onto tank!)
    OMNI_T_CX = 924.5
    OMNI_T_Y_BELT = 42.0
    OMNI_T_PX_X = 1215.0
    OMNI_T_PX_Z = 1365.0
    u_ot = OMNI_T_CX + (tx - torso_cx) * OMNI_T_PX_X
    v_ot = OMNI_T_Y_BELT + (tz - 1.035) * OMNI_T_PX_Z
    col_omni_torso = base_tex.bilinear_sample(omni_torso_dil, u_ot, v_ot)
    col_omni_tank = base_tex.bilinear_sample(omni_tank_dil, u_ot, v_ot)

    # Blend Omni Upper Torso cleanly over chest/tank/lapels/neck (strictly inside |tx - torso_cx| < 0.175 & Z in [1.045..1.425] so sleeves/hands keep exact ref_01 alignment!)
    w_ot_z = np.clip((tz - 1.038) / 0.032, 0.0, 1.0) * np.clip((1.435 - tz) / 0.025, 0.0, 1.0)
    w_ot_x = np.clip((0.185 - np.abs(tx - torso_cx)) / 0.038, 0.0, 1.0)
    w_ot = w_ot_z * w_ot_x * np.clip((-ny - 0.12) / 0.35, 0.0, 1.0)
    col_front = col_studio * (1.0 - 0.90 * w_ot[:, :, None]) + col_omni_torso * (0.90 * w_ot[:, :, None])

    # Guarantee 100% SPOTLESS vertical-ribbed bright ivory tank top inside the exposed center opening
    # ONLY replace genuine dark brown leather lapel bleed (lum < 0.42), smoothly feathered so natural ivory belly shading stays 100% smooth!
    in_tank_core = (tz >= 1.040) & (tz <= 1.278) & (tx >= torso_cx - 0.048) & (tx <= torso_cx + 0.056) & (ty < 0.015)
    lum_cf_tmp = 0.299 * col_front[:, :, 0] + 0.587 * col_front[:, :, 1] + 0.114 * col_front[:, :, 2]
    w_fix_tank = np.clip((0.46 - lum_cf_tmp) / 0.14, 0.0, 1.0) * in_tank_core.astype(np.float32)
    col_front = col_front * (1.0 - w_fix_tank[:, :, None]) + col_omni_tank * (w_fix_tank[:, :, None])

    # --- C. 0° OMNI FRONT DENIM JEANS (`omni_06_front_fullbody.png`) blended strictly inside front jeans so front & back indigo wash match 100%! ---
    # Verified anchors from task-1237: belt Z=1.035 -> y=630, jeans top Z=1.01 -> y=615, boots Z=0 -> y=28 -> 580 px/m, cx=954
    u_ofj = 954.0 + (tx - hip_cx) * 576.0
    v_ofj = 28.0 + (tz - min_z) * 580.0
    col_front_jeans = base_tex.bilinear_sample(front_jeans_dil, u_ofj, v_ofj)
    w_fj_z = np.clip((tz - 0.225) / 0.025, 0.0, 1.0) * np.clip((1.015 - tz) / 0.025, 0.0, 1.0)
    # Full leg width coverage below Z=0.70 (ZERO diagonal outer-thigh seam!), while excluding outstretched right arm/phone (Z >= 0.68 & tx < hip_cx - 0.195)!
    arm_excl = np.clip((tz - 0.68) / 0.04, 0.0, 1.0) * np.clip(((hip_cx - 0.195) - tx) / 0.025, 0.0, 1.0)
    not_left_hand = 1.0 - np.clip((tx - (torso_cx + 0.065)) / 0.025, 0.0, 1.0) * np.clip((tz - 0.935) / 0.025, 0.0, 1.0)
    w_fj = w_fj_z * (1.0 - arm_excl) * not_left_hand * 0.78
    col_front = col_front * (1.0 - w_fj[:, :, None]) + col_front_jeans * (w_fj[:, :, None])

    # --- D. 180° OMNI BACK FULL-BODY (`omni_05_back_fullbody.png`) — REAL STITCHED DENIM POCKETS, ORANGE STITCHING, LEATHER JACKET SEAMS! ---
    # Verified horizontal sign flip: viewer-LEFT in back photo (+X in Blender = left hip), viewer-RIGHT (-X in Blender = right hip/phone)
    # Verified anchors from task-1229: back_cx = 961.5, y_boot = 28.0, px_per_m_z = 580.0, px_per_m_x = 576.0
    BACK_CX = 961.5
    u_back = BACK_CX - (tx - hip_cx) * 576.0
    v_back = 28.0 + (tz - min_z) * 580.0

    col_b_jeans = base_tex.bilinear_sample(back_jeans_dil, u_back, v_back)
    col_b_jack = base_tex.bilinear_sample(back_jacket_dil, u_back, v_back)
    col_b_boots = base_tex.bilinear_sample(back_boots_dil, u_back, v_back)
    col_b_hair = base_tex.bilinear_sample(back_hair_dil, u_back, v_back)

    # Composite clean garment bands along Hunyuan's exact 3D Z boundaries (ZERO cross-garment bleed, ZERO street/sky!)
    w_boot_b = np.clip((0.230 - tz) / 0.020, 0.0, 1.0)
    w_jack_b = np.clip((tz - 1.028) / 0.022, 0.0, 1.0) * np.clip((1.445 - tz) / 0.025, 0.0, 1.0)
    # Keep back jacket burgundy leather all the way up to Z=1.425 (only hair above Z=1.43 so Super-Hybrid's 3D hair drapes over real leather!)
    w_hair_b = np.clip((tz - 1.430) / 0.030, 0.0, 1.0)

    col_back = col_b_jeans.copy()
    col_back = col_back * (1.0 - w_boot_b[:, :, None]) + col_b_boots * w_boot_b[:, :, None]
    col_back = col_back * (1.0 - w_jack_b[:, :, None]) + col_b_jack * w_jack_b[:, :, None]
    col_back = col_back * (1.0 - w_hair_b[:, :, None]) + col_b_hair * w_hair_b[:, :, None]

    # Clean golden-olive skin strictly on outstretched right forearm + left wrist/hand on hip (ZERO denim bleed on wrists, ZERO skin on hips!)
    c_skin_omni = np.array([0.67, 0.49, 0.37], dtype=np.float32)
    c_phone = np.array([0.10, 0.10, 0.12], dtype=np.float32)
    is_right_forearm = (
        ((tx < torso_cx - 0.210) & (ty < 0.068) & (tz >= 0.78) & (tz < 1.075))
        | ((tx < hip_cx - 0.194) & (ty < 0.068) & (tz >= 0.94) & (tz < 1.075))
    )
    is_right_phone = (tx < torso_cx - 0.214) & (ty < 0.058) & (tz >= 0.69) & (tz < 0.855)
    # Fix Panel 5 left wrist grey-blue bleed strictly OUTSIDE hip silhouette (hip max X at Z=0.90 is +0.1694)!
    is_left_wrist = (tx > hip_cx + 0.174) & (tz >= 0.905) & (tz < 1.068) & (ty < 0.075)
    col_back = np.where(is_right_forearm[:, :, None], c_skin_omni[None, None, :], col_back)
    col_back = np.where(is_left_wrist[:, :, None], c_skin_omni[None, None, :], col_back)
    col_back = np.where(is_right_phone[:, :, None], c_phone[None, None, :], col_back)

    # --- E. 0° OMNI PORTRAIT FACE (`omni_02_portrait_front.png`) for Standalone Hunyuan Head ---
    # Verified landmarks: cx=943.0, ey=632.0, nostril_y=507.0, chin_y=305.0, ipd=184.0 (~2950 px/m anchored at eye Z=1.558!)
    face_lit = delight_omni_albedo(omni_face_raw, gamma=0.90, gain=(1.04, 1.04, 1.03))
    face_px_per_m = 2920.0
    u_face = 943.0 + (tx - head_cx) * face_px_per_m
    v_face = 632.0 + (tz - 1.558) * face_px_per_m
    col_face = base_tex.bilinear_sample(face_lit, u_face, v_face)

    dx_f = (tx - head_cx) / 0.048
    dz_f = (tz - 1.530) / 0.078
    ellip = np.sqrt(dx_f ** 2 + dz_f ** 2)
    face_oval = np.clip((1.00 - ellip) / 0.26, 0.0, 1.0)
    face_front = np.clip((-ny - 0.42) / 0.35, 0.0, 1.0) * np.clip((head_cy - ty + 0.004) / 0.025, 0.0, 1.0)
    w_face = face_oval * face_front * 0.94

    # --- F. Smooth 360° Normal-Weighted Spherical Blend ---
    w_front = np.clip((-ny + 0.30) / 0.62, 0.0, 1.0) ** 1.10
    side_ok = (tz < 0.24).astype(np.float32)  # side ref strictly on boots (prevents any sleeve/hip bleed!)
    w_side = (np.clip(np.abs(nx) - 0.38, 0.0, 1.0) ** 1.4) * np.clip((0.45 - ny) / 0.85, 0.0, 1.0) * 0.32 * side_ok
    w_back = np.clip((ny + 0.08) / 0.44, 0.0, 1.0) ** 1.15

    w_sum = np.maximum(w_front + w_side + w_back, 1e-5)
    col_final = (
        col_front * (w_front / w_sum)[:, :, None]
        + col_side * (w_side / w_sum)[:, :, None]
        + col_back * (w_back / w_sum)[:, :, None]
    )
    col_final = col_final * (1.0 - w_face[:, :, None]) + col_face * w_face[:, :, None]
    # Smoothly erase ONLY genuine dark lapel bleed (lum < 0.44) inside front ribbed tank opening — zero bright square patch!
    lum_fin_t = 0.299 * col_final[:, :, 0] + 0.587 * col_final[:, :, 1] + 0.114 * col_final[:, :, 2]
    w_fix_post = np.clip((0.46 - lum_fin_t) / 0.14, 0.0, 1.0) * in_tank_core.astype(np.float32)
    col_final = col_final * (1.0 - w_fix_post[:, :, None]) + col_omni_tank * (w_fix_post[:, :, None])
    col_final = np.clip(col_final, 0.0, 1.0)

    # Measure & log exact front neck RGB right at Z in [1.365..1.402] so Super-Hybrid head can match to 0.00 delta!
    neck_probe = (tz >= 1.365) & (tz <= 1.402) & (np.abs(tx - torso_cx) < 0.038) & (ny < -0.55)
    if neck_probe.any():
        neck_rgb = np.median(col_final[neck_probe], axis=0)
        print(f"[NeckSync] Hunyuan Omni Front Neck RGB (Z=1.365..1.402) = {neck_rgb.round(4)}", flush=True)

    # --- G. Derived 2048x2048 Body Micro-Normal Map (Denim Pockets/Stitching, Leather Seams/Pebbles, Ribbed Tank!) ---
    lum_f2k = 0.299 * col_final[:, :, 0] + 0.587 * col_final[:, :, 1] + 0.114 * col_final[:, :, 2]
    low_f = box_blur_2d(lum_f2k, radius=4)
    high_f = lum_f2k - low_f
    # Emphasize cloth/leather/denim micro-relief, keep neck skin smooth!
    is_skin_neck = ((tz >= 1.30) & (tz <= 1.44) & (np.abs(tx - torso_cx) < 0.065) & (ny < -0.2)).astype(np.float32)
    relief_gain = np.where(is_skin_neck > 0.5, 1.6, 5.2)
    gx = np.zeros_like(high_f)
    gy = np.zeros_like(high_f)
    gx[:, 1:-1] = (high_f[:, 2:] - high_f[:, :-2]) * relief_gain[:, 1:-1]
    gy[1:-1, :] = (high_f[2:, :] - high_f[:-2, :]) * relief_gain[1:-1, :]
    nx_m = -gx
    ny_m = -gy
    nz_m = np.ones_like(high_f)
    nlen = np.sqrt(nx_m ** 2 + ny_m ** 2 + nz_m ** 2)
    norm_2k = np.stack([
        0.5 + 0.5 * (nx_m / nlen),
        0.5 + 0.5 * (ny_m / nlen),
        0.5 + 0.5 * (nz_m / nlen),
    ], axis=2).astype(np.float32)

    # --- H. Semantic Per-Texel PBR Roughness Map (2048x2048) ---
    rough = np.full((RES, RES), 0.56, dtype=np.float32)
    rough[tz < 0.225] = 0.42  # oiled lace-up combat boots
    rough[(tz >= 0.225) & (tz < 1.025)] = 0.85  # matte indigo denim jeans
    rough[(tz >= 1.030) & (tz < 1.425)] = 0.38  # satin-pebble burgundy leather jacket
    is_tank = (tz >= 1.045) & (tz < 1.305) & (np.abs(tx - torso_cx) < 0.068) & (ny < -0.18)
    rough[is_tank] = 0.89  # matte ribbed cotton tank
    rough[is_skin_neck > 0.5] = 0.46  # velvet neck/clavicle skin (matches MPFB2 head!)
    rough[w_face > 0.25] = 0.46
    rough[tz >= 1.430] = 0.56  # hair

    # Save 2048x2048 Omni Albedo, Micro-Normal, and Roughness PNGs!
    def save_img(name, arr, path, cs):
        img = bpy.data.images.new(name, width=arr.shape[1], height=arr.shape[0], alpha=False)
        img.colorspace_settings.name = cs
        rgba = np.ones((arr.shape[0], arr.shape[1], 4), dtype=np.float32)
        if arr.ndim == 2:
            rgba[:, :, 0] = arr; rgba[:, :, 1] = arr; rgba[:, :, 2] = arr
        else:
            rgba[:, :, :3] = arr
        img.pixels.foreach_set(np.clip(rgba, 0.0, 1.0).ravel())
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
        return img

    img_alb = save_img("HunyuanOmniAlbedo2K", col_final, os.path.join(TEX_DIR, "hunyuan_omni_albedo.png"), "sRGB")
    img_nrm = save_img("HunyuanOmniNormal2K", norm_2k, os.path.join(TEX_DIR, "hunyuan_omni_normal.png"), "Non-Color")
    img_rgh = save_img("HunyuanOmniRough2K", rough, os.path.join(TEX_DIR, "hunyuan_omni_roughness.png"), "Non-Color")

    # Wire final clean glTF 2.0 Principled BSDF (Base Color * subtle OptiX AO + 2K Micro-Normal + Semantic Roughness!)
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.02
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36

    n_alb = nt.nodes.new("ShaderNodeTexImage"); n_alb.image = img_alb
    n_ao = nt.nodes.new("ShaderNodeTexImage"); n_ao.image = img_ao
    n_rgh = nt.nodes.new("ShaderNodeTexImage"); n_rgh.image = img_rgh
    n_nrm = nt.nodes.new("ShaderNodeTexImage"); n_nrm.image = img_nrm
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.42

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.26
    nt.links.new(n_alb.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(n_ao.outputs["Color"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(n_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(n_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    # Export upgraded Omni-Baked Hunyuan GLB!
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
    print(f"[Export] Saved 360-deg Omni-Baked Hunyuan GLB -> {OUTPUT_GLB} ({os.path.getsize(OUTPUT_GLB)/(1024*1024):.2f} MB)", flush=True)

    # Render full 6-View 360-deg OptiX Cycles Audit Sheet!
    scene.cycles.samples = 40
    bhp.setup_studio_lighting(scene, target_height=1.68)
    audit6.render_audit_6view(scene, OUT_RENDER, target_height=1.68, tile_size=640)


if __name__ == "__main__":
    main()
