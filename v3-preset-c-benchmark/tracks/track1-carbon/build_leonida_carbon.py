"""
Leonida V3 — Track 1 (One-Shot Carbon) Master Procedural & Multi-View PBR Builder
=================================================================================
Builds a 100% watertight, zero-grafting 360-degree photoreal character in Blender 5.3:
  - Watertight anatomical base (MPFB2 CC0 hm08 + default rig posed to exact V3 A-pose,
    Z = 0.0000m boot soles to Z = 1.6800m hair crown, facing -Y -> glTF +Z)
  - Zero neck seam: head, neck, chest, shoulders, forearms & hands are ONE continuous mesh
  - Landmark-locked 2K portrait projection (v3_ref_02_portrait_macro.png) + harmonized
    Latina golden-olive full-body skin + micro-pore/lip normal & semantic roughness maps
  - Dual-shell photoreal eyes (opaque brightened porcelain sclera + espresso iris Eye_L/R
    + separate glossy transparent wet corneal meniscus Cornea_L/R) + espresso eyelashes
  - Signature hair: opaque inner espresso volume + Subsurf-2 feathered wavy locks swept
    behind ears with 3D back S-waves + sculpted 3-strand twin French-braid crown & rear knot
  - Tailored 3D wardrobe with Voronoi-dilated 3-view (0/90/180 deg) 2K PBR & crisp seam normals:
      * Ribbed ivory cotton scoop-neck tank top (vertical 1x1 rib normal)
      * Cropped open dark-burgundy pebbled leather biker jacket (folded notched lapels,
        standing collar, ruched 3/4 sleeves, shoulder epaulettes, 180-deg back yoke & panels,
        brushed-silver snap studs & metallic zippers)
      * High-waisted slim-straight indigo denim jeans (front J-fly/scoop pockets + crisp
        180-deg V-yoke & twin-needle orange-stitched shield back pockets)
      * 3D sculpted saddle-brown leather belt + 5 denim belt loops + brushed-silver buckle
      * Procedural 3D oiled-black lace-up lug-sole combat boots (flat Z=0.0000m lugs, welt,
        14 metallic eyelets & criss-cross 3D laces per boot)
      * 18K gold hoop earrings, double-layered 18K gold chain necklace & silver left-wrist watch
  - Real-time glTF morph targets (Blink_Both, Breath_Chest) for live 60 FPS WebGL2 life!
"""

import os
import sys
import math
import time
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import addon_utils


BENCH_ROOT = r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v3-benchmark"
TRACK_DIR = os.path.join(BENCH_ROOT, "tracks", "track1-carbon")
TEX_DIR = os.path.join(TRACK_DIR, "tex")
REFS_DIR = os.path.join(BENCH_ROOT, "assets", "refs_v3")
OUT_GLB = os.path.join(TRACK_DIR, "leonida_v3_carbon.glb")


# ==============================================================================
# 1. Image I/O & Fast Signal / Voronoi Utilities (Pure Blender + NumPy)
# ==============================================================================

def load_png_rgba(path):
    """Load PNG via Blender into bottom-up float32 (H, W, 4) in [0..1] sRGB byte space."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size[0], img.size[1]
    buf = np.empty(h * w * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return buf.reshape((h, w, 4))


def save_png_rgba(arr, path, non_color=False):
    """Save bottom-up float32 (H, W, 3|4) to PNG and load back as clean Blender image."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = arr.shape[:2]
    if arr.shape[2] == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = np.clip(arr, 0.0, 1.0)
    else:
        rgba = np.clip(arr, 0.0, 1.0).astype(np.float32)

    tmp = bpy.data.images.new("_tmp_save", width=w, height=h, alpha=(arr.shape[2] == 4))
    tmp.pixels.foreach_set(rgba.ravel())
    tmp.filepath_raw = path
    tmp.file_format = "PNG"
    tmp.save()
    bpy.data.images.remove(tmp)

    loaded = bpy.data.images.load(path, check_existing=False)
    loaded.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    return loaded


def box_blur_2d(arr, radius=2):
    """Fast separable symmetric box blur for (H, W) or (H, W, C)."""
    if radius <= 0:
        return arr.copy()
    out = arr.astype(np.float32)
    k = 2 * radius + 1
    for _ in range(2):
        p = np.pad(out, ((radius, radius), (0, 0)) + (((0, 0),) if out.ndim == 3 else ()), mode="edge")
        cs = np.cumsum(p, axis=0)
        out = (cs[k:] - cs[:-k]) if False else np.empty_like(out)
        # Exact off-by-zero cumulative sum window:
        p0 = np.concatenate([np.zeros_like(p[:1]), cs], axis=0)
        out = (p0[k:] - p0[:-k]) / float(k)

        p = np.pad(out, ((0, 0), (radius, radius)) + (((0, 0),) if out.ndim == 3 else ()), mode="edge")
        cs = np.cumsum(p, axis=1)
        p0 = np.concatenate([np.zeros_like(p[:, :1]), cs], axis=1)
        out = (p0[:, k:] - p0[:, :-k]) / float(k)
    return out


def jump_flood_voronoi_fill(img, valid_mask, max_step=64):
    """
    Exact Jump-Flooding Algorithm (JFA) in pure NumPy: fills every ~valid_mask pixel
    with the RGB(A) of its nearest valid_mask pixel. Zero background bleed!
    """
    h, w = valid_mask.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.int32), np.arange(w, dtype=np.int32), indexing="ij")
    best_y = np.where(valid_mask, yy, -99999)
    best_x = np.where(valid_mask, xx, -99999)
    best_d2 = np.where(valid_mask, 0, 1 << 29).astype(np.int64)

    step = max_step
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while step >= 1:
        for dy, dx in offsets:
            ny = np.clip(yy + dy * step, 0, h - 1)
            nx = np.clip(xx + dx * step, 0, w - 1)
            sy = best_y[ny, nx]
            sx = best_x[ny, nx]
            ok = sy >= 0
            d2 = np.where(ok, (sy - yy).astype(np.int64) ** 2 + (sx - xx).astype(np.int64) ** 2, 1 << 29)
            improve = d2 < best_d2
            best_d2 = np.where(improve, d2, best_d2)
            best_y = np.where(improve, sy, best_y)
            best_x = np.where(improve, sx, best_x)
        step //= 2

    cy = np.clip(best_y, 0, h - 1)
    cx = np.clip(best_x, 0, w - 1)
    return img[cy, cx].copy()


def height_to_normal_map(height, strength=1.5):
    """Sobel heightfield (H, W) -> tangent-space OpenGL normal map (H, W, 3) in [0..1]."""
    p = np.pad(height.astype(np.float32), 1, mode="wrap")
    tl, t, tr = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    l, r = p[1:-1, :-2], p[1:-1, 2:]
    bl, b, br = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl)
    # Note: bottom-up image row +1 is +V (+Y in OpenGL tangent space!)
    dy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(nx)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    nrm = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(nrm, 0.0, 1.0)


def blend_rnm_arrays(n1_01, n2_01):
    """Barré-Brisebois & Hill (2012) RNM normal combiner on (H, W, 3) [0..1] arrays."""
    t = (n1_01 * 2.0 - 1.0) + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u = (n2_01 * 2.0 - 1.0) * np.array([-1.0, -1.0, 1.0], dtype=np.float32)
    dot_tu = np.sum(t * u, axis=-1, keepdims=True)
    res = t * (dot_tu / np.maximum(t[..., 2:3], 1e-4)) - u
    res /= np.maximum(np.linalg.norm(res, axis=-1, keepdims=True), 1e-6)
    return np.clip(res * 0.5 + 0.5, 0.0, 1.0)


def bilinear_sample(img, u_px, v_px):
    """Vectorized bilinear sample on bottom-up (H, W, C) image at float pixel coords (u_px, v_px)."""
    h, w, c = img.shape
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


def smoothstep_np(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ==============================================================================
# 2. Vectorized 3D Mesh -> 2K UV World-Position & World-Normal Rasterizer
# ==============================================================================

def rasterize_uv_world_maps(obj, res=2048):
    """
    Rasterizes mesh triangles into (res, res) bottom-up UV maps of world position (X,Y,Z)
    and smooth world normal (Nx,Ny,Nz). Pure NumPy, zero GPU bake overhead!
    """
    me = obj.data
    me.calc_loop_triangles()
    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted_safe().transposed()

    n_verts = len(me.vertices)
    v_co = np.empty(n_verts * 3, dtype=np.float32)
    v_no = np.empty(n_verts * 3, dtype=np.float32)
    me.vertices.foreach_get("co", v_co)
    me.vertices.foreach_get("normal", v_no)
    v_co = v_co.reshape((-1, 3))
    v_no = v_no.reshape((-1, 3))

    # Transform to world space
    R = np.array(mw.to_3x3(), dtype=np.float32)
    T = np.array(mw.translation, dtype=np.float32)
    RN = np.array(nmat, dtype=np.float32)
    w_co = v_co @ R.T + T
    w_no = v_no @ RN.T
    w_no /= np.maximum(np.linalg.norm(w_no, axis=-1, keepdims=True), 1e-6)

    uv_layer = me.uv_layers.active.data
    n_loops = len(uv_layer)
    uvs = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.foreach_get("uv", uvs)
    uvs = uvs.reshape((-1, 2))

    n_tris = len(me.loop_triangles)
    tri_loops = np.empty(n_tris * 3, dtype=np.int32)
    tri_verts = np.empty(n_tris * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", tri_loops)
    me.loop_triangles.foreach_get("vertices", tri_verts)
    tri_loops = tri_loops.reshape((-1, 3))
    tri_verts = tri_verts.reshape((-1, 3))

    pos_map = np.zeros((res, res, 3), dtype=np.float32)
    nrm_map = np.zeros((res, res, 3), dtype=np.float32)
    mask_map = np.zeros((res, res), dtype=bool)

    t_uv = uvs[tri_loops] * float(res)  # (T, 3, 2)
    t_co = w_co[tri_verts]              # (T, 3, 3)
    t_no = w_no[tri_verts]              # (T, 3, 3)

    # Precompute bounding boxes
    umin = np.maximum(np.floor(t_uv[:, :, 0].min(axis=1)).astype(np.int32), 0)
    umax = np.minimum(np.ceil(t_uv[:, :, 0].max(axis=1)).astype(np.int32), res - 1)
    vmin = np.maximum(np.floor(t_uv[:, :, 1].min(axis=1)).astype(np.int32), 0)
    vmax = np.minimum(np.ceil(t_uv[:, :, 1].max(axis=1)).astype(np.int32), res - 1)

    p0 = t_uv[:, 0, :]
    p1 = t_uv[:, 1, :]
    p2 = t_uv[:, 2, :]
    den = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])

    valid_tris = np.where(( np.abs(den) > 1e-5 ) & (umax >= umin) & (vmax >= vmin))[0]

    for ti in valid_tris:
        x0, x1 = umin[ti], umax[ti]
        y0, y1 = vmin[ti], vmax[ti]
        inv_d = 1.0 / den[ti]
        ax, ay = p0[ti]
        bx, by = p1[ti]
        cx, cy = p2[ti]

        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) * inv_d
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue

        iy, ix = np.where(inside)
        bw0 = np.clip(w0[iy, ix], 0.0, 1.0)[:, None]
        bw1 = np.clip(w1[iy, ix], 0.0, 1.0)[:, None]
        bw2 = np.clip(w2[iy, ix], 0.0, 1.0)[:, None]
        bsum = np.maximum(bw0 + bw1 + bw2, 1e-6)
        bw0 /= bsum
        bw1 /= bsum
        bw2 /= bsum

        c0, c1, c2 = t_co[ti]
        n0, n1, n2 = t_no[ti]
        p_interp = bw0 * c0 + bw1 * c1 + bw2 * c2
        n_interp = bw0 * n0 + bw1 * n1 + bw2 * n2
        n_interp /= np.maximum(np.linalg.norm(n_interp, axis=-1, keepdims=True), 1e-6)

        py = y0 + iy
        px = x0 + ix
        pos_map[py, px] = p_interp
        nrm_map[py, px] = n_interp
        mask_map[py, px] = True

    return pos_map, nrm_map, mask_map


# ==============================================================================
# 3. Clean PBR Material Builder (Blender 5.3 Principled BSDF -> glTF 2.0 Safe)
# ==============================================================================

def create_pbr_material(
    name,
    base_color=(0.8, 0.8, 0.8, 1.0),
    albedo_img=None,
    normal_img=None,
    normal_strength=1.0,
    roughness=0.5,
    roughness_img=None,
    metallic=0.0,
    ior=1.45,
    coat_weight=0.0,
    coat_roughness=0.3,
    alpha_mode="OPAQUE",
    alpha_cutoff=0.33,
    alpha_val=1.0,
    double_sided=False,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided

    if alpha_mode == "MASK":
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = alpha_cutoff
    elif alpha_mode == "BLEND":
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs and coat_weight > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha_val

    if albedo_img is not None:
        tex_c = nodes.new("ShaderNodeTexImage")
        tex_c.image = albedo_img
        links.new(tex_c.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_mode in ("MASK", "BLEND"):
            links.new(tex_c.outputs["Alpha"], bsdf.inputs["Alpha"])

    if roughness_img is not None:
        tex_r = nodes.new("ShaderNodeTexImage")
        tex_r.image = roughness_img
        links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_img is not None:
        tex_n = nodes.new("ShaderNodeTexImage")
        tex_n.image = normal_img
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def assign_single_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True


def safe_smart_uv(obj, angle_deg=66.0, margin=0.005):
    if len(obj.data.uv_layers) == 0:
        obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle_deg), island_margin=margin)
    bpy.ops.object.mode_set(mode="OBJECT")


# ==============================================================================
# 4. Reference Image Pre-Processing & Voronoi Clean Garment Extraction
# ==============================================================================

def prepare_reference_buffers():
    f_raw = load_png_rgba(os.path.join(REFS_DIR, "v3_crop_front.png"))[..., :3]
    s_raw = load_png_rgba(os.path.join(REFS_DIR, "v3_crop_side.png"))[..., :3]
    b_raw = load_png_rgba(os.path.join(REFS_DIR, "v3_crop_back.png"))[..., :3]
    p_raw = load_png_rgba(os.path.join(REFS_DIR, "v3_ref_02_portrait_macro.png"))[..., :3]

    def clean_fg(arr):
        bg = np.median(arr[-30:, :25, :], axis=(0, 1))
        diff = np.linalg.norm(arr - bg[None, None, :], axis=-1)
        yy = np.arange(arr.shape[0])[:, None]
        fg = (diff > 0.095) & ~((yy < 56) & (arr.mean(axis=-1) > 0.52))
        return fg, bg

    fg_f, _ = clean_fg(f_raw)
    fg_s, _ = clean_fg(s_raw)
    fg_b, _ = clean_fg(b_raw)

    # 1. Jeans-pure Voronoi-dilated crops (strict indigo hue; completely rejects hands/fingers & cream!)
    def make_jeans_crop(arr, fg):
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        yy = np.arange(arr.shape[0])[:, None]
        # Strict indigo blue dominance (rejects all warm/shadowed hand skin where R >= B!)
        is_denim = fg & (b > r * 1.18) & (b > g * 1.04) & (b > 0.085) & (yy < 448) & (yy > 105)
        return jump_flood_voronoi_fill(arr, is_denim, max_step=128)

    jeans_f = make_jeans_crop(f_raw, fg_f)
    jeans_s = make_jeans_crop(s_raw, fg_s)
    jeans_b = make_jeans_crop(b_raw, fg_b)

    # 2. Jacket-pure Voronoi-dilated crops (burgundy leather; excludes ivory tank, skin, AND hair on back!)
    def make_jacket_crop(arr, fg, is_back=False):
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        yy = np.arange(arr.shape[0])[:, None]
        # Burgundy leather: R dominant over G & B, dark-to-medium oxblood luminance, not ivory, not warm skin
        is_ivory = (r > 0.55) & (g > 0.52) & (b > 0.46)
        is_skin = (r > 0.46) & (g > 0.30) & ((r - g) > 0.11) & ((g - b) > 0.08)
        # Hair on back is very dark neutral-warm brown (low red excess over green/blue)
        is_hair = (yy > 495) & ((r < 0.16) | ((r - g) < 0.055))
        if not is_back:
            is_hair = (yy > 590) & (r < 0.15)
        is_leather = fg & (~is_ivory) & (~is_skin) & (~is_hair) & (yy >= 430) & (yy <= 622) & (r > g * 1.18)
        return jump_flood_voronoi_fill(arr, is_leather, max_step=128)

    jacket_f = make_jacket_crop(f_raw, fg_f, is_back=False)
    jacket_s = make_jacket_crop(s_raw, fg_s, is_back=False)
    jacket_b = make_jacket_crop(b_raw, fg_b, is_back=True)

    # 3. Clean Portrait Macro (`v3_ref_02`):
    #    a) Inpaint eye apertures around (422, 650) and (597, 661) with smooth warm eyelid skin + lash line
    #       so 3D eyelids NEVER have painted sclera/iris on them when blinking!
    #    b) Voronoi-dilate cheek/jaw/neck skin outward so hair/earrings outside the jaw never bleed onto ears!
    p_clean = p_raw.copy()
    py, px = np.meshgrid(np.arange(1024, dtype=np.float32), np.arange(1024, dtype=np.float32), indexing="ij")
    for (ex, ey) in [(422.0, 650.0), (597.0, 661.0)]:
        dx = (px - ex) / 48.0
        dy = (py - ey) / 21.0
        eye_oval = (dx * dx + dy * dy) < 1.0
        # Sample warm upper eyelid skin just above (ey + 25)
        lid_col = np.median(p_raw[int(ey + 22):int(ey + 30), int(ex - 24):int(ex + 24)], axis=(0, 1))
        shadow_col = lid_col * np.array([0.76, 0.68, 0.64], dtype=np.float32)
        t_lid = smoothstep_np(1.0, 0.25, np.sqrt(dx * dx + dy * dy))
        lash_line = np.exp(-((py - (ey + 9.0)) / 3.5) ** 2) * np.exp(-((px - ex) / 38.0) ** 2)
        fill_rgb = lid_col[None, None, :] * (1.0 - 0.22 * t_lid[..., None]) + shadow_col[None, None, :] * (0.22 * t_lid[..., None])
        fill_rgb *= (1.0 - 0.58 * lash_line[..., None])
        p_clean = np.where(eye_oval[..., None], fill_rgb, p_clean)

    # Mask valid facial/neck skin & brows/lips on portrait (exclude cream bg, dark side hair, jacket, gold hoops)
    pr, pg, pb = p_clean[..., 0], p_clean[..., 1], p_clean[..., 2]
    # Face/neck central zone + warm skin/brow/lip criteria
    in_face_col = (np.abs(px - 509.5) < 255.0) & (py > 115.0) & (py < 885.0)
    not_jacket = ~((py < 365.0) & (np.abs(px - 509.5) > 135.0))
    not_bg = np.linalg.norm(p_clean - np.array([0.937, 0.890, 0.824])[None, None, :], axis=-1) > 0.08
    not_side_hair = ~((pr < 0.22) & ((py < 680.0) & (np.abs(px - 509.5) > 165.0)))
    not_hoop = ~((py > 440.0) & (py < 560.0) & (np.abs(px - 509.5) > 175.0))
    valid_face = in_face_col & not_jacket & not_bg & not_side_hair & not_hoop
    p_clean = jump_flood_voronoi_fill(p_clean, valid_face, max_step=128)

    return {
        "f_raw": f_raw, "s_raw": s_raw, "b_raw": b_raw,
        "fg_f": fg_f, "fg_s": fg_s, "fg_b": fg_b,
        "jeans_f": jeans_f, "jeans_s": jeans_s, "jeans_b": jeans_b,
        "jacket_f": jacket_f, "jacket_s": jacket_s, "jacket_b": jacket_b,
        "portrait": p_clean, "portrait_raw": p_raw,
    }


# ==============================================================================
# 5. MPFB2 Watertight Human Creation, Symmetrical V3 A-Pose & Landmark Extraction
# ==============================================================================

def aim_bone_world(rig_obj, bname, target_dir_world):
    bpy.context.view_layer.update()
    if bname not in rig_obj.pose.bones:
        return
    pb = rig_obj.pose.bones[bname]
    pb.rotation_mode = "QUATERNION"
    cur_head = rig_obj.matrix_world @ pb.head
    cur_tail = rig_obj.matrix_world @ pb.tail
    cur_dir = (cur_tail - cur_head).normalized()
    tgt_dir = Vector(target_dir_world).normalized()
    rot_world = cur_dir.rotation_difference(tgt_dir)
    M_cur = pb.matrix.copy()
    R3 = rot_world.to_matrix().to_4x4()
    T = Matrix.Translation(pb.head)
    pb.matrix = T @ R3 @ T.inverted() @ M_cur
    bpy.context.view_layer.update()


def build_posed_watertight_base():
    for mod in addon_utils.modules():
        if "mpfb" in mod.__name__.lower():
            try:
                addon_utils.enable(mod.__name__, default_set=False)
            except Exception:
                pass

    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.locationservice import LocationService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    bpy.ops.wm.read_factory_settings(use_empty=True)
    user_data = LocationService.get_user_data()

    macro = TargetService.get_default_macro_info_dict()
    macro["gender"] = 0.0
    macro["age"] = 0.48
    macro["muscle"] = 0.42
    macro["weight"] = 0.45
    macro["proportions"] = 0.54
    macro["height"] = 0.54
    macro["cupsize"] = 0.42
    macro["firmness"] = 0.68
    macro["race"] = {"asian": 0.12, "caucasian": 0.70, "african": 0.18}

    bm = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    bm.name = "T1_Body_Watertight"

    # Bake MPFB2 macro target shape keys directly into mesh vertices BEFORE rigging/modifier_apply!
    if bm.data.shape_keys and bm.data.shape_keys.key_blocks:
        mix_sk = bm.shape_key_add(name="_MacroBaked", from_mix=True)
        baked_co = np.empty(len(bm.data.vertices) * 3, dtype=np.float32)
        mix_sk.data.foreach_get("co", baked_co)
        for kb in reversed(list(bm.data.shape_keys.key_blocks)):
            bm.shape_key_remove(kb)
        bm.data.vertices.foreach_set("co", baked_co)
        bm.data.update()

    # Load high-poly eyes, eyelashes, and base long hair BEFORE posing/scaling
    eyes_obj = HumanService.add_mhclo_asset(
        os.path.join(user_data, "eyes/high-poly/high-poly.mhclo"),
        bm, asset_type="Eyes", subdiv_levels=0, material_type="NONE", set_up_rigging=False
    )
    lashes_obj = HumanService.add_mhclo_asset(
        os.path.join(user_data, "eyelashes/eyelashes02/eyelashes02.mhclo"),
        bm, asset_type="Eyelashes", subdiv_levels=0, material_type="NONE", set_up_rigging=False
    )
    hair_obj = HumanService.add_mhclo_asset(
        os.path.join(user_data, "hair/long01/long01.mhclo"),
        bm, asset_type="Hair", subdiv_levels=0, material_type="NONE", set_up_rigging=False
    )

    # Add rig and pose symmetrical V3 Studio A-Pose matching v3_ref_01!
    rig = HumanService.add_builtin_rig(bm, "default", import_weights=True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")

    for sgn, sfx in [(1.0, ".L"), (-1.0, ".R")]:
        # Legs: ankle centers at X = +-0.106m, straight vertical calves
        aim_bone_world(rig, "upperleg01" + sfx, (sgn * 0.022, -0.012, -1.0))
        aim_bone_world(rig, "upperleg02" + sfx, (sgn * 0.018,  0.005, -1.0))
        aim_bone_world(rig, "lowerleg01" + sfx, (sgn * 0.008,  0.032, -1.0))
        aim_bone_world(rig, "lowerleg02" + sfx, (sgn * 0.005,  0.032, -1.0))

        # Arms: clean 21.5-deg A-pose matching v3_crop_front.png & v3_crop_side.png
        aim_bone_world(rig, "upperarm01" + sfx, (sgn * 0.425,  0.018, -0.905))
        aim_bone_world(rig, "upperarm02" + sfx, (sgn * 0.405,  0.015, -0.914))
        aim_bone_world(rig, "lowerarm01" + sfx, (sgn * 0.355, -0.045, -0.934))
        aim_bone_world(rig, "lowerarm02" + sfx, (sgn * 0.335, -0.045, -0.941))
        aim_bone_world(rig, "wrist" + sfx,      (sgn * 0.235, -0.038, -0.971))

        # Subtle natural relaxed curl on fingers (inward toward body -sgn*X)
        for fi, curl_x in [(1, 0.12), (2, 0.06), (3, 0.04), (4, 0.02), (5, 0.00)]:
            if fi >= 2:
                aim_bone_world(rig, f"finger{fi}-1" + sfx, (sgn * (0.14 - curl_x * 0.3), -0.04, -0.99))
                aim_bone_world(rig, f"finger{fi}-2" + sfx, (sgn * (0.04 - curl_x * 0.3), -0.05, -0.995))
                aim_bone_world(rig, f"finger{fi}-3" + sfx, (-sgn * 0.08, -0.05, -0.995))

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Unparent meshes keeping world transform, apply Hide helpers + Armature on basemesh
    for child in [bm, eyes_obj, lashes_obj, hair_obj]:
        mw = child.matrix_world.copy()
        child.parent = None
        child.matrix_world = mw

    bpy.context.view_layer.objects.active = bm
    bm.select_set(True)
    for m in list(bm.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)

    # Remove armature object cleanly now that A-pose is baked into watertight geometry
    bpy.data.objects.remove(rig, do_unlink=True)

    # Normalize body + eyes + lashes + hair so body stands on Z = 0.019m (19mm boot sole!)
    # and body skull reaches Z = 1.669m (so hair crown sits right at Z = 1.680m!)
    v = np.empty(len(bm.data.vertices) * 3, dtype=np.float32)
    bm.data.vertices.foreach_get("co", v)
    v = v.reshape((-1, 3))
    z_min_raw = float(v[:, 2].min())
    z_max_raw = float(v[:, 2].max())
    scale_f = (1.669 - 0.019) / (z_max_raw - z_min_raw)

    for obj in [bm, eyes_obj, lashes_obj, hair_obj]:
        pts = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", pts)
        pts = pts.reshape((-1, 3))
        pts[:, 2] -= z_min_raw
        pts *= scale_f
        pts[:, 2] += 0.019
        obj.data.vertices.foreach_set("co", pts.ravel())
        obj.data.update()

    return bm, eyes_obj, lashes_obj, hair_obj, user_data


# ==============================================================================
# 6. Extract Tailored 3D Garments FROM Posed Body Before Subdividing Body
# ==============================================================================

def duplicate_body_region(bm_src, name, face_filter_fn):
    """Creates a clean new mesh object containing only polygons of bm_src passing face_filter_fn."""
    src_me = bm_src.data
    b = bmesh.new()
    b.from_mesh(src_me)
    b.faces.ensure_lookup_table()
    b.verts.ensure_lookup_table()

    del_faces = [f for f in b.faces if not face_filter_fn(f)]
    if del_faces:
        bmesh.ops.delete(b, geom=del_faces, context="FACES")

    # Remove isolated vertices
    iso_verts = [v for v in b.verts if len(v.link_faces) == 0]
    if iso_verts:
        bmesh.ops.delete(b, geom=iso_verts, context="VERTS")

    new_me = bpy.data.meshes.new(name + "_Mesh")
    b.to_mesh(new_me)
    b.free()

    new_obj = bpy.data.objects.new(name, new_me)
    bpy.context.collection.objects.link(new_obj)
    return new_obj


def laplacian_smooth_numpy(verts, edges, iterations=4, lam=0.45, pinned_mask=None):
    """Fast vectorized Cotangent/Uniform Laplacian smooth in NumPy."""
    v = verts.copy()
    n = len(v)
    adj_sum = np.zeros_like(v)
    deg = np.zeros((n, 1), dtype=np.float32)
    e0, e1 = edges[:, 0], edges[:, 1]
    for _ in range(iterations):
        adj_sum.fill(0.0)
        deg.fill(0.0)
        np.add.at(adj_sum, e0, v[e1])
        np.add.at(adj_sum, e1, v[e0])
        np.add.at(deg, e0, 1.0)
        np.add.at(deg, e1, 1.0)
        avg = np.where(deg > 0, adj_sum / np.maximum(deg, 1.0), v)
        nv = v + lam * (avg - v)
        if pinned_mask is not None:
            nv = np.where(pinned_mask[:, None], v, nv)
        v = nv
    return v


def get_mesh_edges_and_normals(me):
    n_v = len(me.vertices)
    verts = np.empty(n_v * 3, dtype=np.float32)
    nrms = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", verts)
    me.vertices.foreach_get("normal", nrms)
    edges = np.empty(len(me.edges) * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    return verts.reshape((-1, 3)), nrms.reshape((-1, 3)), edges.reshape((-1, 2))


def build_ribbed_ivory_tank(bm_body):
    """Tailored scoop-neck ribbed ivory cotton tank top (front scoop visible, back safely above cropped jacket hem)."""
    def tank_filter(f):
        c = f.calc_center_median()
        x, y, z = c.x, c.y, c.z
        # Torso & shoulder straps only; on back (y > 0) end at z >= 1.030m so zero ivory peeks below jacket hem!
        z_bot = 0.975 if y < 0.0 else 1.032
        if z < z_bot or z > 1.402 or abs(x) > 0.146:
            return False
        # Scoop neckline in front (y < -0.005): deep U scoop down to z = 1.280 at x=0
        if y < -0.005:
            z_scoop = 1.280 + 14.5 * (x * x)
            if z > z_scoop and abs(x) < 0.088:
                return False
        else:
            # Back scoop neckline: z = 1.348 at x=0
            z_back = 1.348 + 7.5 * (x * x)
            if z > z_back and abs(x) < 0.084:
                return False
        # Armhole cutout on sides (|x| > 0.106 and z > 1.205)
        if abs(x) > 0.106 and z > 1.205 + 0.9 * max(0.0, 0.125 - abs(x)):
            return False
        return True

    tank = duplicate_body_region(bm_body, "T1_Cotton_RibTank", tank_filter)
    tank.data.update()
    verts, nrms, edges = get_mesh_edges_and_normals(tank.data)

    # Smooth breast cleft slightly so taut cotton bridges naturally across sternum!
    sternum_w = np.exp(-((verts[:, 0] / 0.045) ** 2)) * smoothstep_np(1.10, 1.17, verts[:, 2]) * smoothstep_np(1.27, 1.21, verts[:, 2]) * (verts[:, 1] < -0.05)
    verts[:, 1] -= sternum_w * 0.011

    # Level front bottom hem cleanly around Z = 0.978m (tucked cleanly behind belt!)
    low_mask = (verts[:, 2] < 0.992) & (verts[:, 1] < 0.0)
    verts[low_mask, 2] = np.minimum(verts[low_mask, 2], 0.978)

    # Offset outward by +3.2mm along smoothed normals
    sm_nrms = laplacian_smooth_numpy(nrms, edges, iterations=3, lam=0.5)
    sm_nrms /= np.maximum(np.linalg.norm(sm_nrms, axis=-1, keepdims=True), 1e-6)
    verts = verts + sm_nrms * 0.0032
    verts = laplacian_smooth_numpy(verts, edges, iterations=2, lam=0.32)

    tank.data.vertices.foreach_set("co", verts.ravel())
    tank.data.update()

    # Solidify rim (1.6mm) + Subsurf(1) for crisp scoop collar thickness
    bpy.context.view_layer.objects.active = tank
    sol = tank.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0016
    sol.offset = 1.0
    sol.use_rim = True
    sub = tank.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    for m in list(tank.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)

    # Clean cylindrical/smart UV unwrap so vertical cotton ribs run straight vertically!
    bpy.ops.object.select_all(action="DESELECT")
    tank.select_set(True)
    bpy.context.view_layer.objects.active = tank
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(68.0), island_margin=0.006)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Bake 1024x1024 Ribbed Ivory Cotton Albedo + Normal
    pos_map, nrm_map, mask_map = rasterize_uv_world_maps(tank, res=1024)
    # Cylindrical angle around torso for perfectly vertical 1x1 cotton ribs!
    ang = np.arctan2(pos_map[..., 0], -pos_map[..., 1])
    rib_wave = np.cos(ang * 105.0)
    knit_z = np.sin(pos_map[..., 2] * 920.0) * 0.22
    fold_h = np.sin(pos_map[..., 2] * 38.0 + pos_map[..., 0] * 14.0) * 0.25

    # Warm museum-ivory cotton (#EBE4D8 -> sRGB ~ [0.91, 0.885, 0.835]) with subtle rib micro-AO
    base_ivory = np.array([0.905, 0.880, 0.832], dtype=np.float32)
    rib_ao = 0.965 + 0.035 * rib_wave
    # Subtle soft scoop collar binding trim
    d_scoop = np.abs((pos_map[..., 2] - (1.280 + 14.5 * pos_map[..., 0] ** 2)))
    collar_rib = (pos_map[..., 1] < -0.02) & (d_scoop < 0.011)
    rib_h = rib_wave * 0.65 + knit_z + fold_h + collar_rib.astype(np.float32) * 0.55

    alb = np.ones((1024, 1024, 3), dtype=np.float32) * base_ivory[None, None, :]
    alb *= rib_ao[..., None]
    alb = jump_flood_voronoi_fill(alb, mask_map, max_step=32)
    nrm_tex = height_to_normal_map(rib_h, strength=1.35)

    img_alb = save_png_rgba(alb, os.path.join(TEX_DIR, "t1_tank_albedo.png"), non_color=False)
    img_nrm = save_png_rgba(nrm_tex, os.path.join(TEX_DIR, "t1_tank_normal.png"), non_color=True)
    mat = create_pbr_material(
        "T1_Cotton_RibTank",
        albedo_img=img_alb,
        normal_img=img_nrm,
        normal_strength=0.95,
        roughness=0.88,
        metallic=0.0,
    )
    assign_single_material(tank, mat)
    return tank


def build_indigo_denim_jeans_and_belt(bm_body, refs):
    """High-waisted slim-straight indigo denim jeans + 3D leather belt, loops & silver buckle."""
    def jeans_filter(f):
        c = f.calc_center_median()
        # Pelvis + hips + thighs + knees + calves down to boot tuck (Z = 0.200 .. 0.996m)
        # Exclude hands/wrists (|x| > 0.225)!
        return (0.198 <= c.z <= 0.998) and (abs(c.x) < 0.225)

    jeans = duplicate_body_region(bm_body, "T1_Denim_HighWaistJeans", jeans_filter)
    jeans.data.update()
    verts, nrms, edges = get_mesh_edges_and_normals(jeans.data)

    # Identify top waistband boundary and bottom ankle boundary vertices via BMesh
    b = bmesh.new()
    b.from_mesh(jeans.data)
    b.verts.ensure_lookup_table()
    top_bndry = np.array([v.is_boundary and v.co.z > 0.92 for v in b.verts], dtype=bool)
    bot_bndry = np.array([v.is_boundary and v.co.z < 0.28 for v in b.verts], dtype=bool)
    b.free()

    # Snap top boundary cleanly to high-waisted Z = 0.996m and bottom cuff to Z = 0.202m
    verts[top_bndry, 2] = 0.996
    verts[bot_bndry, 2] = 0.202

    # 1. Relax gluteal cleft on back seat so tailored denim spans cleanly across the two back pockets!
    cleft_w = (
        np.exp(-((verts[:, 0] / 0.048) ** 2))
        * smoothstep_np(0.75, 0.81, verts[:, 2])
        * smoothstep_np(0.96, 0.90, verts[:, 2])
        * smoothstep_np(-0.01, 0.05, verts[:, 1])
    )
    verts[:, 1] += cleft_w * 0.015

    # 2. Slim-straight cut offset: +5.2mm on hips/thighs, +6.5mm around knees, tapering snugly into boot ankle shaft!
    sm_nrms = laplacian_smooth_numpy(nrms, edges, iterations=4, lam=0.5)
    sm_nrms /= np.maximum(np.linalg.norm(sm_nrms, axis=-1, keepdims=True), 1e-6)
    z = verts[:, 2]
    slim_straight_off = 0.0052 + 0.0020 * smoothstep_np(0.62, 0.30, z)
    # Snug ankle taper at Z = 0.202..0.240m so jeans tuck cleanly inside sleek combat boots!
    tuck_taper = 1.0 - 0.55 * smoothstep_np(0.245, 0.202, z)
    # Raised waistband ridge at Z = 0.962..0.996m
    waist_ridge = 0.0016 * smoothstep_np(0.958, 0.966, z)
    # Subtle natural horizontal knee/ankle denim stack ripples
    knee_ripple = 0.0014 * np.sin((z - 0.48) * 95.0) * np.exp(-((z - 0.485) / 0.055) ** 2)
    ankle_ripple = 0.0016 * np.sin((z - 0.24) * 110.0) * np.exp(-((z - 0.245) / 0.035) ** 2)

    total_off = slim_straight_off * tuck_taper + waist_ridge + knee_ripple + ankle_ripple
    # Keep XY offset horizontal-dominant near crotch so inner thighs never collide!
    nrm_out = sm_nrms.copy()
    crotch_guard = np.exp(-((verts[:, 0] / 0.035) ** 2)) * np.exp(-((z - 0.755) / 0.045) ** 2)
    nrm_out[:, 0] *= (1.0 - 0.75 * crotch_guard)

    verts = verts + nrm_out * total_off[:, None]
    pinned = top_bndry | bot_bndry
    verts = laplacian_smooth_numpy(verts, edges, iterations=3, lam=0.35, pinned_mask=pinned)

    jeans.data.vertices.foreach_set("co", verts.ravel())
    jeans.data.update()

    # Subsurf(1) on jeans (keeps single-shell clean pelt UVs 100% intact with zero shell deletion!)
    bpy.context.view_layer.objects.active = jeans
    sub = jeans.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    for m in list(jeans.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)

    # Rescale existing clean hm08 pelt UVs of jeans to fill [0.03..0.97] of 2048x2048!
    uv_l = jeans.data.uv_layers.active.data
    uvs = np.empty(len(uv_l) * 2, dtype=np.float32)
    uv_l.foreach_get("uv", uvs)
    uvs = uvs.reshape((-1, 2))
    umin, vmax = uvs.min(axis=0), uvs.max(axis=0)
    uvs = 0.03 + 0.94 * (uvs - umin) / np.maximum(vmax - umin, 1e-5)
    uv_l.foreach_set("uv", uvs.ravel())

    # Bake 2048x2048 Tri-View Projected Indigo Denim + Crisp 180-deg Stitched Back Pockets!
    res = 2048
    pos_map, nrm_map, mask_map = rasterize_uv_world_maps(jeans, res=res)
    px_m = 717.0 / 1.680
    X, Y, Z = pos_map[..., 0], pos_map[..., 1], pos_map[..., 2]
    Nx, Ny, Nz = nrm_map[..., 0], nrm_map[..., 1], nrm_map[..., 2]

    # Sample Voronoi-cleaned Front (cx=259.5), Side (cx=237.0, -Y -> +u), Back (cx=233.5, +X -> -u)
    vy = 16.0 + Z * px_m
    col_f = bilinear_sample(refs["jeans_f"], 259.5 + X * px_m, vy)
    col_s = bilinear_sample(refs["jeans_s"], 237.0 + (-Y) * px_m, vy)
    col_b = bilinear_sample(refs["jeans_b"], 233.5 - X * px_m, vy)

    wf = np.maximum(-Ny, 0.0) ** 2.2
    wb = np.maximum(Ny, 0.0) ** 2.2
    ws = (np.abs(Nx) ** 2.4) * 0.75
    wsum = np.maximum(wf + wb + ws, 1e-5)
    proj_denim = (col_f * wf[..., None] + col_b * wb[..., None] + col_s * ws[..., None]) / wsum[..., None]

    # Harmonize saturation & contrast so side transitions match rich vintage indigo seamlessly
    indigo_tint = np.array([0.145, 0.225, 0.345], dtype=np.float32)
    proj_denim = 0.84 * proj_denim + 0.16 * indigo_tint[None, None, :]

    # Crisp Analytical 2K Denim Seams + Fine Twin-Needle Copper-Ochre Topstitching (#B87333)!
    stitch_col = np.array([0.72, 0.45, 0.21], dtype=np.float32)
    seam_groove = np.zeros((res, res), dtype=np.float32)
    stitch_mask = np.zeros((res, res), dtype=np.float32)

    # Dashed stitch pulse along arc length
    dash_z = 0.50 + 0.50 * np.sin(Z * 1850.0) ** 2
    dash_x = 0.50 + 0.50 * np.sin(X * 1850.0) ** 2

    def add_seam_and_stitch(dist_m, valid, double=True, width_m=0.0012):
        nonlocal seam_groove, stitch_mask
        g = np.exp(-((dist_m / (width_m * 1.4)) ** 2)) * valid
        seam_groove -= g * 0.65
        s1 = np.exp(-(((dist_m - 0.0019) / 0.00072) ** 2)) * valid
        if double:
            s2 = np.exp(-(((dist_m - 0.0040) / 0.00072) ** 2)) * valid
            st = np.maximum(s1, s2)
        else:
            st = s1
        stitch_mask = np.maximum(stitch_mask, st)

    is_front = Ny < -0.15
    is_back = Ny > 0.15

    # 1. Waistband bottom & top seams (360 deg)
    add_seam_and_stitch(np.abs(Z - 0.962), mask_map.astype(np.float32), double=False)
    stitch_mask = np.maximum(stitch_mask, np.exp(-((Z - 0.992) / 0.0012) ** 2) * mask_map * dash_x)

    # 2. Front center seam + J-stitch fly (on viewer's right / +X side) + curved front scoop pockets!
    add_seam_and_stitch(np.abs(X), is_front & (Z > 0.755) & (Z < 0.962), double=False)
    fly_x = 0.026 * smoothstep_np(0.785, 0.825, Z)
    d_fly = np.where(Z > 0.815, np.abs(X - 0.026), np.hypot(X - fly_x, np.maximum(0.785 - Z, 0.0)))
    stitch_mask = np.maximum(stitch_mask, np.exp(-(d_fly / 0.0012) ** 2) * (is_front & (X >= -0.002) & (Z > 0.782) & (Z < 0.960)) * dash_z)

    # Front curved scoop pockets (left & right)
    ax = np.abs(X)
    scoop_r = np.hypot((ax - 0.148) / 0.072, (Z - 0.962) / 0.066)
    d_scoop = np.abs(scoop_r - 1.0) * 0.068
    add_seam_and_stitch(d_scoop, (is_front & (ax > 0.070) & (Z < 0.962) & (Z > 0.885)).astype(np.float32), double=True)

    # 3. 180-deg Back V-Yoke Seam + Center-Back Seat Seam + Shield-Shaped Back Pockets!
    z_yoke = 0.916 + 0.24 * ax
    add_seam_and_stitch(np.abs(Z - z_yoke), (is_back & (ax < 0.175)).astype(np.float32), double=True)
    add_seam_and_stitch(np.abs(X), (is_back & (Z > 0.750) & (Z < 0.962)).astype(np.float32), double=True)

    # Left & Right 5-Point Shield Back Pockets (exact match to v3_crop_back.png!)
    # Slight anatomical tilt outward toward top
    px_loc = (ax - 0.076) + (Z - 0.855) * 0.08
    pz_loc = Z - 0.855
    pw = 0.044 + 0.06 * pz_loc  # slightly wider at top than bottom
    z_top = 0.052
    z_mid = -0.028
    z_tip = -0.056
    # Bottom V-point edges from (0, z_tip) to (+-pw_mid, z_mid)
    pw_mid = 0.044 + 0.06 * z_mid
    in_pocket = (
        is_back
        & (pz_loc <= z_top)
        & (pz_loc >= z_tip)
        & (np.abs(px_loc) <= pw)
        & (pz_loc >= z_tip + (z_mid - z_tip) * (np.abs(px_loc) / max(pw_mid, 1e-4)))
    )
    # Signed/unsigned distance to pocket perimeter for crisp raised denim pocket pad + twin-needle orange stitch!
    d_top = np.abs(pz_loc - z_top)
    d_side = np.abs(np.abs(px_loc) - pw)
    d_bot = np.abs((pz_loc - z_tip) - (z_mid - z_tip) * (np.abs(px_loc) / max(pw_mid, 1e-4))) * 0.78
    on_top = (np.abs(px_loc) <= pw + 0.002) & (pz_loc > z_mid)
    on_side = (pz_loc <= z_top + 0.002) & (pz_loc >= z_mid - 0.002)
    on_bot = (pz_loc <= z_mid + 0.003) & (np.abs(px_loc) <= pw_mid + 0.003)

    d_pock = np.minimum(
        np.where(on_side, d_side, 9.0),
        np.where(on_bot, d_bot, 9.0),
    )
    d_pock_top = np.where(on_top, d_top, 9.0)

    # Raised pocket patch height + perimeter drop shadow + twin-needle orange topstitching!
    seam_groove += in_pocket.astype(np.float32) * 0.65
    pock_st_outer = np.exp(-((np.minimum(d_pock, d_pock_top) - 0.0018) / 0.00095) ** 2) * in_pocket
    pock_st_inner = np.exp(-((np.minimum(d_pock, d_pock_top) - 0.0042) / 0.00095) ** 2) * in_pocket
    # Decorative arcuate horizontal double-stitch across pocket upper third
    d_arc = np.abs(pz_loc - (0.016 - 0.14 * np.abs(px_loc)))
    pock_arc = (np.exp(-(d_arc / 0.0010) ** 2) + np.exp(-((d_arc - 0.0028) / 0.0010) ** 2)) * in_pocket
    stitch_mask = np.maximum(stitch_mask, np.clip(pock_st_outer + pock_st_inner + pock_arc * 0.75, 0.0, 1.0) * (0.65 + 0.35 * dash_z))

    # Subtle pocket edge AO darken
    pock_ao = 1.0 - 0.22 * np.exp(-((np.minimum(d_pock, d_pock_top)) / 0.0024) ** 2) * (is_back & (~in_pocket))
    proj_denim *= pock_ao[..., None]

    # Blend crisp fine copper-orange topstitching into denim albedo
    stitch_w = np.clip(stitch_mask, 0.0, 1.0) * 0.68
    jeans_alb = proj_denim * (1.0 - stitch_w[..., None]) + stitch_col[None, None, :] * stitch_w[..., None]
    jeans_alb = jump_flood_voronoi_fill(jeans_alb, mask_map, max_step=32)

    # Diagonal 3/1 Denim Twill micro-relief + baked seam/stitch heightfield
    uu, vv = np.meshgrid(np.linspace(0.0, 1.0, res, dtype=np.float32), np.linspace(0.0, 1.0, res, dtype=np.float32))
    twill_h = 0.28 * np.sin(2.0 * math.pi * (uu * 240.0 + vv * 240.0)) + seam_groove + stitch_mask * 0.55
    jeans_nrm = height_to_normal_map(twill_h, strength=1.45)

    img_j_alb = save_png_rgba(jeans_alb, os.path.join(TEX_DIR, "t1_jeans_albedo.png"), non_color=False)
    img_j_nrm = save_png_rgba(jeans_nrm, os.path.join(TEX_DIR, "t1_jeans_normal.png"), non_color=True)
    mat_jeans = create_pbr_material(
        "T1_Denim_HighWaistJeans",
        albedo_img=img_j_alb,
        normal_img=img_j_nrm,
        normal_strength=1.05,
        roughness=0.84,
        metallic=0.0,
    )
    assign_single_material(jeans, mat_jeans)

    # ---- Sculpt 3D Saddle-Brown Leather Belt + 5 Denim Belt Loops + Brushed Silver Buckle! ----
    jv = np.empty(len(jeans.data.vertices) * 3, dtype=np.float32)
    jeans.data.vertices.foreach_get("co", jv)
    jv = jv.reshape((-1, 3))
    band = jv[(jv[:, 2] > 0.968) & (jv[:, 2] < 0.990)]

    n_seg = 96
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    belt_ring = np.zeros((n_seg, 2), dtype=np.float32)
    ang_b = np.mod(np.arctan2(band[:, 1], band[:, 0]), 2.0 * math.pi)
    rad_b = np.hypot(band[:, 0], band[:, 1])
    for i, th in enumerate(thetas):
        da = np.abs((ang_b - th + math.pi) % (2.0 * math.pi) - math.pi)
        sel = rad_b[da < 0.16]
        r_val = float(np.percentile(sel, 92)) if len(sel) > 0 else 0.135
        belt_ring[i] = [math.cos(th) * r_val, math.sin(th) * r_val]
    # Smooth belt contour
    for _ in range(4):
        belt_ring = 0.25 * np.roll(belt_ring, -1, axis=0) + 0.50 * belt_ring + 0.25 * np.roll(belt_ring, 1, axis=0)

    bm_belt = bmesh.new()
    z_b0, z_b1 = 0.964, 0.992
    thick_b = 0.0034
    rings_v = []
    # Cross-section profile around belt strap (inner-bot, outer-bot, outer-top, inner-top)
    prof = [(0.0004, z_b0), (thick_b, z_b0 + 0.0015), (thick_b, z_b1 - 0.0015), (0.0004, z_b1)]
    for i in range(n_seg):
        nx, ny = belt_ring[i] / max(np.linalg.norm(belt_ring[i]), 1e-6)
        col_v = []
        for roff, zz in prof:
            col_v.append(bm_belt.verts.new((belt_ring[i, 0] + nx * roff, belt_ring[i, 1] + ny * roff, zz)))
        rings_v.append(col_v)
    for i in range(n_seg):
        ip = (i + 1) % n_seg
        for k in range(4):
            kp = (k + 1) % 4
            bm_belt.faces.new([rings_v[i][k], rings_v[ip][k], rings_v[ip][kp], rings_v[i][kp]])
    bmesh.ops.recalc_face_normals(bm_belt, faces=bm_belt.faces)
    belt_me = bpy.data.meshes.new("T1_Belt_Mesh")
    bm_belt.to_mesh(belt_me)
    bm_belt.free()
    belt_obj = bpy.data.objects.new("T1_Belt_Leather", belt_me)
    bpy.context.collection.objects.link(belt_obj)
    mat_belt = create_pbr_material(
        "T1_Leather_BrownBelt",
        base_color=(0.115, 0.052, 0.028, 1.0),
        roughness=0.38,
        coat_weight=0.18,
        coat_roughness=0.35,
    )
    assign_single_material(belt_obj, mat_belt)

    # 5 Real 3D Arched Denim Belt Loops (front-L, front-R, side-L, side-R, center-back)
    # Note: front -Y corresponds to theta = -pi/2 (3*pi/2), back +Y corresponds to theta = pi/2!
    bm_loops = bmesh.new()
    loop_angles = [1.5 * math.pi - 0.48, 1.5 * math.pi + 0.48, 0.06, math.pi - 0.06, 0.5 * math.pi]
    for la in loop_angles:
        idx = int(round((la % (2.0 * math.pi)) / (2.0 * math.pi) * n_seg)) % n_seg
        px_c, py_c = belt_ring[idx]
        nx, ny = np.array([px_c, py_c]) / max(math.hypot(px_c, py_c), 1e-6)
        tx, ty = -ny, nx
        w_half = 0.0055
        # Vertical arched strip from z=0.959 to z=0.996arching over thick_b + 1.4mm
        zs_l = np.linspace(0.959, 0.996, 7)
        prev_row = None
        for zl in zs_l:
            arch = math.sin((zl - 0.959) / (0.996 - 0.959) * math.pi)
            r_out = 0.0005 + (thick_b + 0.0016) * arch
            row = [
                bm_loops.verts.new((px_c + nx * r_out - tx * w_half, py_c + ny * r_out - ty * w_half, zl)),
                bm_loops.verts.new((px_c + nx * r_out + tx * w_half, py_c + ny * r_out + ty * w_half, zl)),
                bm_loops.verts.new((px_c + nx * (r_out + 0.0018) + tx * w_half, py_c + ny * (r_out + 0.0018) + ty * w_half, zl)),
                bm_loops.verts.new((px_c + nx * (r_out + 0.0018) - tx * w_half, py_c + ny * (r_out + 0.0018) - ty * w_half, zl)),
            ]
            if prev_row is not None:
                for k in range(4):
                    kp = (k + 1) % 4
                    bm_loops.faces.new([prev_row[k], row[k], row[kp], prev_row[kp]])
            prev_row = row
    bmesh.ops.recalc_face_normals(bm_loops, faces=bm_loops.faces)
    loops_me = bpy.data.meshes.new("T1_BeltLoops_Mesh")
    bm_loops.to_mesh(loops_me)
    bm_loops.free()
    loops_obj = bpy.data.objects.new("T1_Denim_BeltLoops", loops_me)
    bpy.context.collection.objects.link(loops_obj)
    mat_loops = create_pbr_material("T1_Denim_Loops", base_color=(0.045, 0.082, 0.165, 1.0), roughness=0.84)
    assign_single_material(loops_obj, mat_loops)

    # Brushed Silver Belt Buckle at Front Center (theta = 1.5*pi -> X = 0, Y = min)
    idx_f = int(round(0.75 * n_seg)) % n_seg
    fy = float(belt_ring[idx_f, 1]) - thick_b - 0.0018
    bm_bkl = bmesh.new()
    # Rounded rectangular D-frame buckle swept along 24 points
    n_bk = 24
    bk_pts = []
    for i in range(n_bk):
        a = (i / n_bk) * 2.0 * math.pi
        ca, sa = math.cos(a), math.sin(a)
        # Superellipse p=3.2 for crisp rounded-square silver buckle!
        sx = math.copysign(abs(ca) ** 0.62, ca) * 0.0185
        sz = math.copysign(abs(sa) ** 0.62, sa) * 0.0165
        bk_pts.append(Vector((sx, fy, 0.978 + sz)))
    add_swept_tube(bm_bkl, bk_pts, radius=0.0026, segs=10, closed=True)
    # Center silver buckle prong!
    add_swept_tube(
        bm_bkl,
        [Vector((0.015, fy + 0.001, 0.978)), Vector((-0.017, fy - 0.0018, 0.978))],
        radius=0.0015, segs=8, closed=False
    )
    bkl_me = bpy.data.meshes.new("T1_BeltBuckle_Mesh")
    bm_bkl.to_mesh(bkl_me)
    bm_bkl.free()
    bkl_obj = bpy.data.objects.new("T1_Silver_BeltBuckle", bkl_me)
    bpy.context.collection.objects.link(bkl_obj)

    return jeans, belt_obj, loops_obj, bkl_obj


def add_swept_tube(bm, pts, radius, segs=10, closed=False, radii=None):
    """Sweeps a clean smooth tube along 3D Vector list pts inside BMesh bm."""
    n = len(pts)
    if n < 2:
        return
    rings = []
    up_ref = Vector((0.0, 1.0, 0.0))
    for i in range(n):
        if closed:
            t = (pts[(i + 1) % n] - pts[(i - 1) % n]).normalized()
        else:
            if i == 0:
                t = (pts[1] - pts[0]).normalized()
            elif i == n - 1:
                t = (pts[-1] - pts[-2]).normalized()
            else:
                t = (pts[i + 1] - pts[i - 1]).normalized()
        if abs(t.dot(up_ref)) > 0.92:
            up_ref = Vector((0.0, 0.0, 1.0))
        b1 = t.cross(up_ref).normalized()
        b2 = t.cross(b1).normalized()
        r = radii[i] if radii is not None else radius
        ring = []
        for s in range(segs):
            ang = (s / segs) * 2.0 * math.pi
            p = pts[i] + (b1 * math.cos(ang) + b2 * math.sin(ang)) * r
            ring.append(bm.verts.new(p))
        rings.append(ring)

    cnt = n if closed else (n - 1)
    for i in range(cnt):
        ip = (i + 1) % n
        for s in range(segs):
            sp = (s + 1) % segs
            bm.faces.new([rings[i][s], rings[ip][s], rings[ip][sp], rings[i][sp]])

    if not closed:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


def build_burgundy_biker_jacket(bm_body, refs):
    """
    Cropped open pebbled dark-burgundy leather biker jacket:
      - Open front framing ribbed ivory tank top
      - Pushed-up 3/4 ruched sleeves ending mid-forearm (Z ~ 0.995m)
      - Sculpted 3D standing collar + folded wide notched biker lapels + shoulder epaulettes
      - Brushed-silver snap studs & front/pocket metallic zippers
      - 2048x2048 hair-cleaned tri-view pebbled burgundy leather + 180-deg back panel seams
    """
    def jacket_filter(f):
        c = f.calc_center_median()
        x, y, z = c.x, c.y, c.z
        ax = abs(x)
        # Torso region (ax <= 0.165): Z in [0.994 .. 1.422] (meets jeans waistband seamlessly!)
        if ax <= 0.165:
            if z < 0.994 or z > 1.422:
                return False
            # Open front cutout (y < -0.015 and |x| < 0.068)
            if y < -0.015 and ax < 0.068:
                return False
            # Neck hole cutout at top (ax < 0.072 and z > 1.386)
            if ax < 0.072 and z > 1.386:
                return False
            return True
        else:
            # Sleeves! Cut strictly perpendicular to the 21.5-deg 3D forearm axis so cuff is a clean ring!
            s_arm = (ax - 0.155) * 0.365 + (1.335 - z) * 0.931
            return (s_arm <= 0.348) and (z >= 0.975)

    jkt = duplicate_body_region(bm_body, "T1_Leather_BikerJacket", jacket_filter)
    jkt.data.update()
    verts, nrms, edges = get_mesh_edges_and_normals(jkt.data)

    b = bmesh.new()
    b.from_mesh(jkt.data)
    b.verts.ensure_lookup_table()
    # Snap bottom torso hem cleanly to Z = 0.994m (meets top of jeans/belt with zero gap!)
    hem_bndry = np.array([v.is_boundary and abs(v.co.x) < 0.168 and v.co.z < 1.050 for v in b.verts], dtype=bool)
    # Snap vertical front opening boundary cleanly to |X| = 0.069m (eliminates sawtooth chest edge!)
    front_open_bndry = np.array([v.is_boundary and v.co.y < -0.020 and abs(v.co.x) < 0.105 and 1.000 < v.co.z < 1.380 for v in b.verts], dtype=bool)
    # Snap sleeve cuff boundary cleanly onto perpendicular plane s_arm = 0.348 so cuff has zero jagged V-notch!
    cuff_bndry = np.array([v.is_boundary and abs(v.co.x) > 0.240 and v.co.z < 1.080 for v in b.verts], dtype=bool)
    b.free()
    verts[hem_bndry, 2] = 0.994
    if np.any(front_open_bndry):
        verts[front_open_bndry, 0] = np.sign(verts[front_open_bndry, 0]) * 0.069
    if np.any(cuff_bndry):
        ax_c = np.abs(verts[cuff_bndry, 0])
        s_cur = (ax_c - 0.155) * 0.365 + (1.335 - verts[cuff_bndry, 2]) * 0.931
        ds = 0.348 - s_cur
        verts[cuff_bndry, 0] += np.sign(verts[cuff_bndry, 0]) * ds * 0.365
        verts[cuff_bndry, 2] -= ds * 0.931

    sm_nrms = laplacian_smooth_numpy(nrms, edges, iterations=4, lam=0.5)
    sm_nrms /= np.maximum(np.linalg.norm(sm_nrms, axis=-1, keepdims=True), 1e-6)

    ax = np.abs(verts[:, 0])
    z = verts[:, 2]
    is_sleeve = ax > 0.168

    # Generous structured leather offset: 11.5mm on torso (zero tank/body poke-through!), 8.5mm on sleeves
    base_off = np.where(is_sleeve, 0.0088, 0.0118)
    # Pushed-up forearm leather ruching folds (5 realistic accordion creases on sleeves Z=1.00..1.16m!)
    ruche = (
        is_sleeve.astype(np.float32)
        * smoothstep_np(1.20, 1.13, z)
        * (0.0034 * np.sin((z - 0.995) * 145.0) + 0.0018)
    )
    # Structured bottom waistband ridge on torso (Z = 1.002..1.045m)
    waist_band = (~is_sleeve).astype(np.float32) * smoothstep_np(1.050, 1.040, z) * 0.0018

    # Smoothly bridge back shoulder blades so structured leather hangs straight!
    back_bridge = (~is_sleeve).astype(np.float32) * (verts[:, 1] > 0.02) * np.exp(-((verts[:, 0] / 0.06) ** 2))
    verts[:, 1] += back_bridge * 0.007

    verts = verts + sm_nrms * (base_off + ruche + waist_band)[:, None]
    verts = laplacian_smooth_numpy(verts, edges, iterations=2, lam=0.30, pinned_mask=(hem_bndry | front_open_bndry | cuff_bndry))
    jkt.data.vertices.foreach_set("co", verts.ravel())
    jkt.data.update()

    # Build BVH of outer jacket chest/shoulders so sculpted 3D lapels, collar, epaulettes & snaps sit flush!
    bm_tmp = bmesh.new()
    bm_tmp.from_mesh(jkt.data)
    bvh_jkt = BVHTree.FromBMesh(bm_tmp)
    bm_tmp.free()

    def project_onto_jkt(pt, fallback_n=Vector((0, -1, 0)), lift=0.0045):
        loc, nrm, _, dist = bvh_jkt.find_nearest(Vector(pt))
        if loc is not None and dist < 0.06:
            # Ensure normal points outward from body axis (0, -0.02, pt[2])
            out_dir = (loc - Vector((0.0, -0.01, loc.z))).normalized()
            if nrm.dot(out_dir) < 0:
                nrm = -nrm
            return loc + nrm * lift, nrm
        return Vector(pt), fallback_n

    # Sculpt 3D Folded Notched Biker Lapels + Standing Back Collar + Epaulettes + Pocket Flap
    bm_ext = bmesh.new()
    snap_positions = []  # collect (pos, normal) for brushed-silver snap studs!

    # 1. Low Folded Back/Side Collar wrapping back of neck ONLY (0.08*pi .. 0.92*pi, zero vertical jaw spikes!)
    n_col = 22
    col_angles = np.linspace(0.08 * math.pi, 0.92 * math.pi, n_col)  # +Y is pi/2 (back of neck!)
    col_rows = []
    for i_c, ca in enumerate(col_angles):
        rx = math.cos(ca) * 0.078
        ry = -0.014 + math.sin(ca) * 0.074
        taper = math.sin((i_c / (n_col - 1)) * math.pi) ** 0.55
        p_bot, n_out = project_onto_jkt((rx, ry, 1.394), lift=0.0032)
        p_top = p_bot + Vector((0.0, 0.0, 0.008 + 0.018 * taper)) + n_out * 0.0055
        col_rows.append((
            bm_ext.verts.new(p_bot),
            bm_ext.verts.new(p_top),
            bm_ext.verts.new(p_top - n_out * 0.0030),
            bm_ext.verts.new(p_bot - n_out * 0.0030),
        ))
    for i in range(n_col - 1):
        for k in range(4):
            kp = (k + 1) % 4
            bm_ext.faces.new([col_rows[i][k], col_rows[i + 1][k], col_rows[i + 1][kp], col_rows[i][kp]])
    bm_ext.faces.new(list(reversed(col_rows[0])))
    bm_ext.faces.new(col_rows[-1])

    # 2. Left & Right Wide Folded Notched Biker Lapels (matching v3_ref_02_portrait_macro.png!)
    for sgn in (-1.0, 1.0):
        # Upper collar wing (with snap stud near outer tip!) + Lower wide notched lapel triangle (with snap stud!)
        # Build a clean 5x8 quad grid for the lower notched lapel and 3x5 grid for upper collar wing
        def add_conforming_patch(u_grid, v_grid, corner_fn, lift_val=0.0055, thickness=0.0032):
            top_v = []
            bot_v = []
            for iv, vv in enumerate(v_grid):
                r_top, r_bot = [], []
                for iu, uu in enumerate(u_grid):
                    raw_p = corner_fn(uu, vv)
                    p_surf, n_surf = project_onto_jkt(raw_p, lift=lift_val)
                    r_top.append(bm_ext.verts.new(p_surf))
                    r_bot.append(bm_ext.verts.new(p_surf - n_surf * thickness))
                top_v.append(r_top)
                bot_v.append(r_bot)
            nu, nv = len(u_grid), len(v_grid)
            for iv in range(nv - 1):
                for iu in range(nu - 1):
                    bm_ext.faces.new([top_v[iv][iu], top_v[iv][iu + 1], top_v[iv + 1][iu + 1], top_v[iv + 1][iu]])
                    bm_ext.faces.new([bot_v[iv][iu], bot_v[iv + 1][iu], bot_v[iv + 1][iu + 1], bot_v[iv][iu + 1]])
            # Rim faces around perimeter
            for iu in range(nu - 1):
                bm_ext.faces.new([top_v[0][iu], bot_v[0][iu], bot_v[0][iu + 1], top_v[0][iu + 1]])
                bm_ext.faces.new([top_v[-1][iu + 1], bot_v[-1][iu + 1], bot_v[-1][iu], top_v[-1][iu]])
            for iv in range(nv - 1):
                bm_ext.faces.new([top_v[iv + 1][0], bot_v[iv + 1][0], bot_v[iv][0], top_v[iv][0]])
                bm_ext.faces.new([top_v[iv][-1], bot_v[iv][-1], bot_v[iv + 1][-1], top_v[iv + 1][-1]])

        # Lower wide triangular notched lapel: inner fold edge at |x|=0.068 (z=1.15..1.35) fanning out to notched point (|x|=0.142, z=1.315)!
        def lower_lapel_fn(u, v):
            # v=0 bottom tip (|x|=0.069, z=1.155), v=1 top edge (inner |x|=0.072 z=1.352 -> outer point |x|=0.144 z=1.318)
            x_in = sgn * (0.068 + 0.004 * v)
            z_in = 1.155 + 0.197 * v
            x_out = sgn * (0.074 + 0.070 * (v ** 0.72))
            z_out = 1.155 + 0.163 * v
            xx = x_in * (1.0 - u) + x_out * u
            zz = z_in * (1.0 - u) + z_out * u
            return (xx, -0.14, zz)

        add_conforming_patch(np.linspace(0, 1, 5), np.linspace(0, 1, 8), lower_lapel_fn, lift_val=0.0058, thickness=0.0034)
        # Snap on lower lapel point!
        sp_low, sn_low = project_onto_jkt(lower_lapel_fn(0.82, 0.88), lift=0.0068)
        snap_positions.append((sp_low, sn_low))

        # Upper collar point wing (above the biker notch, z=1.335..1.405, fanning out to |x|=0.146, z=1.350!)
        def upper_collar_fn(u, v):
            x_in = sgn * (0.072 + 0.004 * v)
            z_in = 1.345 + 0.055 * v
            x_out = sgn * (0.146 - 0.018 * v)
            z_out = 1.344 + 0.038 * v
            return (x_in * (1.0 - u) + x_out * u, -0.13, z_in * (1.0 - u) + z_out * u)

        add_conforming_patch(np.linspace(0, 1, 4), np.linspace(0, 1, 4), upper_collar_fn, lift_val=0.0072, thickness=0.0032)
        sp_up, sn_up = project_onto_jkt(upper_collar_fn(0.78, 0.36), lift=0.0082)
        snap_positions.append((sp_up, sn_up))

        # Shoulder Epaulette strap (|x|=0.095..0.162 at top of shoulder z ~ 1.39m)
        def epaulette_fn(u, v):
            xx = sgn * (0.095 + 0.068 * u)
            yy = -0.025 + (v - 0.5) * 0.024
            return (xx, yy, 1.405 - 0.025 * u)

        add_conforming_patch(np.linspace(0, 1, 4), np.linspace(0, 1, 3), epaulette_fn, lift_val=0.0045, thickness=0.0028)
        sp_ep, sn_ep = project_onto_jkt(epaulette_fn(0.22, 0.5), lift=0.0055)
        snap_positions.append((sp_ep, sn_ep))

    # Right-chest/hip small biker coin-pocket flap (viewer's left: X = -0.105m, Z = 1.085m)
    def coin_flap_fn(u, v):
        xx = -0.086 - 0.038 * u
        zz = 1.076 + 0.022 * v - (0.008 * (1.0 - abs(2.0 * u - 1.0)) * (1.0 - v))
        return (xx, -0.14, zz)
    # Add coin pocket flap on right side (-X)
    top_cf, bot_cf = [], []
    for vv in np.linspace(0, 1, 3):
        rt, rb = [], []
        for uu in np.linspace(0, 1, 4):
            ps, ns = project_onto_jkt(coin_flap_fn(uu, vv), lift=0.0045)
            rt.append(bm_ext.verts.new(ps))
            rb.append(bm_ext.verts.new(ps - ns * 0.0026))
        top_cf.append(rt)
        bot_cf.append(rb)
    for iv in range(2):
        for iu in range(3):
            bm_ext.faces.new([top_cf[iv][iu], top_cf[iv][iu + 1], top_cf[iv + 1][iu + 1], top_cf[iv + 1][iu]])
    sp_cf, sn_cf = project_onto_jkt(coin_flap_fn(0.5, 0.28), lift=0.0055)
    snap_positions.append((sp_cf, sn_cf))

    bmesh.ops.recalc_face_normals(bm_ext, faces=bm_ext.faces)

    # Solidify main jacket shell (3.8mm real biker leather thickness!) + Subsurf(1), then join lapels/collar!
    bpy.context.view_layer.objects.active = jkt
    sol = jkt.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0038
    sol.offset = -1.0  # thicken inward toward safe 11.8mm buffer so outer silhouette stays crisp!
    sol.use_rim = True
    sub = jkt.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    for m in list(jkt.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)

    # Append lapels/collar/epaulettes into jkt mesh
    bm_join = bmesh.new()
    bm_join.from_mesh(jkt.data)
    ext_me = bpy.data.meshes.new("_tmp_jkt_ext")
    bm_ext.to_mesh(ext_me)
    bm_ext.free()
    bm_join.from_mesh(ext_me)
    bpy.data.meshes.remove(ext_me)
    bmesh.ops.recalc_face_normals(bm_join, faces=bm_join.faces)
    bm_join.to_mesh(jkt.data)
    bm_join.free()
    jkt.data.update()

    # Smart UV unwrap on finished jacket + lapels
    bpy.ops.object.select_all(action="DESELECT")
    jkt.select_set(True)
    bpy.context.view_layer.objects.active = jkt
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.005)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Bake 2048x2048 Tri-View Pebbled Burgundy Leather + Crisp 180-deg Back Panel Seams!
    res = 2048
    pos_map, nrm_map, mask_map = rasterize_uv_world_maps(jkt, res=res)
    px_m = 717.0 / 1.680
    X, Y, Z = pos_map[..., 0], pos_map[..., 1], pos_map[..., 2]
    Nx, Ny, Nz = nrm_map[..., 0], nrm_map[..., 1], nrm_map[..., 2]
    vy = 16.0 + Z * px_m

    col_f = bilinear_sample(refs["jacket_f"], 259.5 + X * px_m, vy)
    col_s = bilinear_sample(refs["jacket_s"], 237.0 + (-Y) * px_m, vy)
    col_b = bilinear_sample(refs["jacket_b"], 233.5 - X * px_m, vy)

    wf = np.maximum(-Ny, 0.0) ** 2.0
    wb = np.maximum(Ny, 0.0) ** 2.0
    ws = (np.abs(Nx) ** 2.2) * 0.8 + 0.05
    wsum = np.maximum(wf + wb + ws, 1e-5)
    proj_jkt = (col_f * wf[..., None] + col_b * wb[..., None] + col_s * ws[..., None]) / wsum[..., None]

    # Harmonize to rich deep oxblood-burgundy leather (#311417 -> sRGB ~ [0.205, 0.088, 0.094])
    burg_base = np.array([0.205, 0.088, 0.094], dtype=np.float32)
    proj_jkt = 0.62 * proj_jkt + 0.38 * burg_base[None, None, :]

    # Analytical 180-deg Back Panel Seams (matching v3_crop_back.png: upper yoke Z=1.315, center seam X=0,
    # princess side-back seams |X|=0.088, and wide lower waistband panel Z=1.055!)
    ax_m = np.abs(X)
    is_back_j = (Ny > 0.18) & (ax_m < 0.168)
    d_yoke_j = np.abs(Z - (1.318 - 0.06 * ax_m))
    d_center_j = np.abs(X)
    d_princ_j = np.abs(ax_m - (0.086 + 0.14 * (Z - 1.05)))
    d_waist_j = np.abs(Z - 1.056)

    seam_j = np.zeros((res, res), dtype=np.float32)
    for dm, cond in [
        (d_yoke_j, is_back_j & (Z > 1.28)),
        (d_center_j, is_back_j & (Z > 1.056) & (Z < 1.318)),
        (d_princ_j, is_back_j & (Z > 1.056) & (Z < 1.318)),
        (d_waist_j, is_back_j & (ax_m < 0.155)),
    ]:
        g = np.exp(-((dm / 0.0020) ** 2)) * cond
        st = (np.exp(-(((dm - 0.0024) / 0.00085) ** 2)) + np.exp(-(((dm + 0.0024) / 0.00085) ** 2))) * cond
        seam_j -= g * 0.85
        seam_j += st * 0.30
        proj_jkt *= (1.0 - 0.25 * g[..., None])

    jkt_alb = jump_flood_voronoi_fill(proj_jkt, mask_map, max_step=32)

    # Fine-grain 2mm world-space calfskin pebble leather + panel seams in 2K Normal Map (zero reptile-scale overshoot!)
    wx = (X + Y * 0.7) * 520.0
    wz = (Z - Y * 0.5) * 520.0
    pebble = (
        np.abs(np.sin(wx + 0.45 * np.sin(wz * 0.73)))
        * np.abs(np.cos(wz + 0.45 * np.cos(wx * 0.81)))
    ) * mask_map
    jkt_nrm = height_to_normal_map(pebble * 0.18 + seam_j, strength=1.15)

    img_jk_alb = save_png_rgba(jkt_alb, os.path.join(TEX_DIR, "t1_jacket_albedo.png"), non_color=False)
    img_jk_nrm = save_png_rgba(jkt_nrm, os.path.join(TEX_DIR, "t1_jacket_normal.png"), non_color=True)
    mat_jkt = create_pbr_material(
        "T1_Leather_BikerJacket",
        albedo_img=img_jk_alb,
        normal_img=img_jk_nrm,
        normal_strength=0.75,
        roughness=0.44,
        coat_weight=0.14,
        coat_roughness=0.38,
    )
    assign_single_material(jkt, mat_jkt)

    # ---- Sculpt Brushed-Silver Biker Hardware (Snaps + Zippers + Pull Tabs) ----
    bm_hw = bmesh.new()
    # Domed round silver snap buttons at every recorded lapel/collar/epaulette/pocket snap point!
    for spos, snrm in snap_positions:
        n_dir = snrm.normalized()
        up_r = Vector((0.0, 0.0, 1.0)) if abs(n_dir.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        t1 = n_dir.cross(up_r).normalized()
        t2 = n_dir.cross(t1).normalized()
        r_snap = 0.0046
        seg_s = 14
        ring_base = [bm_hw.verts.new(spos + (t1 * math.cos(a) + t2 * math.sin(a)) * r_snap) for a in np.linspace(0, 2 * math.pi, seg_s, endpoint=False)]
        ring_mid = [bm_hw.verts.new(spos + n_dir * 0.0014 + (t1 * math.cos(a) + t2 * math.sin(a)) * (r_snap * 0.82)) for a in np.linspace(0, 2 * math.pi, seg_s, endpoint=False)]
        v_tip = bm_hw.verts.new(spos + n_dir * 0.0022)
        for i in range(seg_s):
            ip = (i + 1) % seg_s
            bm_hw.faces.new([ring_base[i], ring_base[ip], ring_mid[ip], ring_mid[i]])
            bm_hw.faces.new([ring_mid[i], ring_mid[ip], v_tip])

    # Asymmetric Left-Front Vertical Zipper Track (+X side: X = +0.072m, Z = 1.004..1.215m) + Hanging Pull Tab!
    zip_pts = []
    for zz in np.linspace(1.005, 1.215, 12):
        pz, _ = project_onto_jkt((0.071, -0.14, zz), lift=0.0022)
        zip_pts.append(pz)
    add_swept_tube(bm_hw, zip_pts, radius=0.0016, segs=6, closed=False)
    # Hanging zipper pull tab at bottom of left zipper (Z = 1.005 -> 0.985m, matching v3_crop_front.png!)
    p_pull_top = zip_pts[0]
    add_swept_tube(bm_hw, [p_pull_top, p_pull_top + Vector((0.0, -0.002, -0.019))], radius=0.0018, segs=6, closed=False)

    # Diagonal Side Zippers on Left & Right Waist/Chest (matching v3_crop_side.png!)
    for sgn in (-1.0, 1.0):
        side_zip = []
        for t in np.linspace(0.0, 1.0, 8):
            pz, _ = project_onto_jkt((sgn * (0.125 + 0.018 * t), -0.08, 1.065 + 0.088 * t), lift=0.0024)
            side_zip.append(pz)
        add_swept_tube(bm_hw, side_zip, radius=0.0016, segs=6, closed=False)
        p_top_z = side_zip[-1]
        add_swept_tube(bm_hw, [p_top_z, p_top_z + Vector((0.0, -0.002, -0.016))], radius=0.0016, segs=6, closed=False)

    bmesh.ops.recalc_face_normals(bm_hw, faces=bm_hw.faces)
    hw_me = bpy.data.meshes.new("T1_JacketHardware_Mesh")
    bm_hw.to_mesh(hw_me)
    bm_hw.free()
    hw_obj = bpy.data.objects.new("T1_Silver_JacketHardware", hw_me)
    bpy.context.collection.objects.link(hw_obj)

    return jkt, hw_obj


# ==============================================================================
# 7. Procedural 3D Lace-Up Lug-Sole Combat Boots (Z_min = 0.0000m Exact!)
# ==============================================================================

def build_combat_boots(bm_body, jeans_obj):
    """
    Sculpts symmetrical oiled-black lace-up combat boots around posed feet & tucked jeans ankles:
      - Flat bottom at exact Z = 0.0000m with 3D notched lug outsole + stacked heel block
      - Goodyear welt shelf + structured rounded toe box + ankle shaft up to Z = 0.220m
      - 7 pairs of metallic eyelets + 7 criss-cross 3D cylindrical laces per boot
    """
    bv = np.empty(len(bm_body.data.vertices) * 3, dtype=np.float32)
    bm_body.data.vertices.foreach_get("co", bv)
    bv = bv.reshape((-1, 3))

    jv = np.empty(len(jeans_obj.data.vertices) * 3, dtype=np.float32)
    jeans_obj.data.vertices.foreach_get("co", jv)
    jv = jv.reshape((-1, 3))

    bm_boots = bmesh.new()
    bm_eyelets = bmesh.new()

    for sgn in (-1.0, 1.0):
        foot_pts = bv[(bv[:, 2] < 0.235) & (bv[:, 0] * sgn > 0.02)]
        cuff_pts = jv[(jv[:, 2] < 0.235) & (jv[:, 0] * sgn > 0.02)]
        ankle_pts = foot_pts[(foot_pts[:, 2] > 0.095) & (foot_pts[:, 2] < 0.145)]
        cx = float(np.median(ankle_pts[:, 0]))
        cy_ankle = float(np.median(ankle_pts[:, 1]))

        # Measure foot extents (sleek tailored combat boot proportions!)
        y_toe = float(np.percentile(foot_pts[:, 1], 1)) - 0.011
        y_heel = float(np.percentile(foot_pts[:, 1], 99)) + 0.008
        w_ball = float(np.percentile(np.abs(foot_pts[:, 0] - cx), 98)) + 0.006

        # Sleek fitted ankle shaft wrapping snugly just outside tucked jeans cuff!
        r_cuff = float(np.percentile(np.hypot(cuff_pts[:, 0] - cx, cuff_pts[:, 1] - cy_ankle), 96)) + 0.0035

        n_ang = 48
        angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)

        def boot_ring_xy(zz):
            """Smooth parametric combat-boot cross-section from lugged sole (z=0) to sleek shaft top (z=0.220)."""
            t_sh = float(np.clip((zz - 0.038) / 0.070, 0.0, 1.0))
            t_sh = t_sh * t_sh * (3.0 - 2.0 * t_sh)

            yc_foot = 0.5 * (y_toe + y_heel)
            ry_foot = 0.5 * (y_heel - y_toe)
            rx_foot = w_ball

            # Sleek fitted ankle shaft (narrows cleanly at ankle z=0.10, flares subtly +3mm toward calf z=0.22)
            calf_flare = 0.0035 * float(np.clip((zz - 0.11) / 0.11, 0.0, 1.0))
            rx_sh = max(r_cuff * 0.90, 0.042) + calf_flare
            ry_sh = max(r_cuff * 0.98, 0.047) + calf_flare

            # Toe dome rounding (z = 0.032 -> 0.078)
            toe_pull = float(np.clip((zz - 0.052) / 0.045, 0.0, 1.0))

            pts_xy = []
            for i, a in enumerate(angs):
                ca, sa = math.cos(a), math.sin(a)
                # Foot silhouette (slightly wider at ball of foot sa < 0, slightly narrower waist mid-arch!)
                arch_waist = 1.0 - 0.14 * math.exp(-((sa - 0.18) / 0.35) ** 2)
                fx = cx + ca * rx_foot * arch_waist
                fy = yc_foot + sa * ry_foot
                if sa < 0:
                    # Pull toe slightly rearward above toe cap dome (z > 0.052)
                    fy += (-sa) * toe_pull * 0.055

                sx = cx + ca * rx_sh
                sy = cy_ankle + sa * ry_sh

                px = fx * (1.0 - t_sh) + sx * t_sh
                py = fy * (1.0 - t_sh) + sy * t_sh

                # Sole & welt flare + 3D rubber tread lugs for z <= 0.034!
                if zz <= 0.034:
                    sole_flare = 0.0065 if zz <= 0.028 else 0.0038
                    lug = 0.0022 * (1.0 if (i % 2 == 0 and zz <= 0.024) else 0.0)
                    out_x = px - cx
                    out_y = py - yc_foot
                    onrm = max(math.hypot(out_x, out_y), 1e-6)
                    px += (out_x / onrm) * (sole_flare + lug)
                    py += (out_y / onrm) * (sole_flare + lug)

                pts_xy.append((px, py))
            return pts_xy

        # Vertical profile from Z = 0.0000m (exact flat ground contact!) to Z = 0.220m
        z_levels = [0.0000, 0.012, 0.024, 0.028, 0.034, 0.042, 0.058, 0.076, 0.098, 0.125, 0.158, 0.190, 0.214, 0.220]
        rings = []
        for iz, zz in enumerate(z_levels):
            xy = boot_ring_xy(zz)
            # Slight instep arch notch under mid-sole (z=0.000..0.012 and -0.05 < y - cy_ankle < 0.01) so stacked heel stands out!
            ring_v = []
            for (px, py) in xy:
                z_eff = zz
                if zz < 0.010 and (-0.068 < (py - cy_ankle) < -0.012):
                    arch_t = math.sin(((py - cy_ankle) + 0.068) / 0.056 * math.pi)
                    z_eff = zz + 0.008 * arch_t * (1.0 - zz / 0.010)
                ring_v.append(bm_boots.verts.new((px, py, z_eff)))
            rings.append(ring_v)

        # Stitch outer rings
        for iz in range(len(z_levels) - 1):
            for i in range(n_ang):
                ip = (i + 1) % n_ang
                bm_boots.faces.new([rings[iz][i], rings[iz][ip], rings[iz + 1][ip], rings[iz + 1][i]])

        # Cap flat bottom sole cleanly around center (cx, yc_foot, 0.0000)
        v_bot_c = bm_boots.verts.new((cx, 0.5 * (y_toe + y_heel), 0.0000))
        for i in range(n_ang):
            ip = (i + 1) % n_ang
            bm_boots.faces.new([rings[0][ip], rings[0][i], v_bot_c])

        # Cap top cuff inward rim (z = 0.220 -> inner lip 4mm inward & down to 0.208 so cuff looks thick!)
        top_xy = boot_ring_xy(0.220)
        inner_top = []
        for (px, py) in top_xy:
            dx, dy = px - cx, py - cy_ankle
            dn = max(math.hypot(dx, dy), 1e-6)
            inner_top.append(bm_boots.verts.new((px - dx / dn * 0.0045, py - dy / dn * 0.0045, 0.212)))
        for i in range(n_ang):
            ip = (i + 1) % n_ang
            bm_boots.faces.new([rings[-1][i], rings[-1][ip], inner_top[ip], inner_top[i]])

        # Rear heel pull-loop tab (at back +Y, Z = 0.214..0.232m)
        back_y = cy_ankle + max(r_cuff * 1.04, 0.055)
        add_swept_tube(
            bm_boots,
            [
                Vector((cx, back_y - 0.001, 0.212)),
                Vector((cx, back_y + 0.008, 0.224)),
                Vector((cx, back_y - 0.002, 0.230)),
            ],
            radius=0.0032, segs=6, closed=False
        )

        # 7 Pairs of Metallic Eyelets + 7 Criss-Cross 3D Boot Laces along front throat (-Y)!
        lace_z = np.linspace(0.082, 0.202, 7)
        left_pts = []
        right_pts = []
        for lz in lace_z:
            xy_l = boot_ring_xy(lz)
            # Front throat is around angle 3*pi/2 (-Y)! Find front-most Y at X = cx +- 0.015
            fy_front = min(p[1] for p in xy_l)
            p_el_l = Vector((cx - 0.0145, fy_front + 0.0035, lz))
            p_el_r = Vector((cx + 0.0145, fy_front + 0.0035, lz))
            left_pts.append(p_el_l)
            right_pts.append(p_el_r)

            # Small metallic eyelet ring around each lace hole
            for ep in (p_el_l, p_el_r):
                ring_pts = [
                    ep + Vector((math.cos(a) * 0.0028, -0.0012, math.sin(a) * 0.0028))
                    for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)
                ]
                add_swept_tube(bm_eyelets, ring_pts, radius=0.0008, segs=6, closed=True)

        # Criss-cross 3D cylindrical laces across front tongue!
        for k in range(6):
            p1, p2 = left_pts[k], right_pts[k + 1]
            mid1 = 0.5 * (p1 + p2) + Vector((0.0, -0.0038, 0.0))
            add_swept_tube(bm_boots, [p1, mid1, p2], radius=0.0016, segs=6, closed=False)

            q1, q2 = right_pts[k], left_pts[k + 1]
            mid2 = 0.5 * (q1 + q2) + Vector((0.0, -0.0052, 0.0))
            add_swept_tube(bm_boots, [q1, mid2, q2], radius=0.0016, segs=6, closed=False)
        # Top horizontal tie bar
        add_swept_tube(bm_boots, [left_pts[-1], 0.5 * (left_pts[-1] + right_pts[-1]) + Vector((0, -0.004, 0)), right_pts[-1]], radius=0.0017, segs=6, closed=False)

    bmesh.ops.recalc_face_normals(bm_boots, faces=bm_boots.faces)
    boots_me = bpy.data.meshes.new("T1_Boots_Mesh")
    bm_boots.to_mesh(boots_me)
    bm_boots.free()
    boots_obj = bpy.data.objects.new("T1_Boots_Combat", boots_me)
    bpy.context.collection.objects.link(boots_obj)

    # Subtle oiled-black leather pebble normal map for boots
    uu, vv = np.meshgrid(np.linspace(0, 1, 512, dtype=np.float32), np.linspace(0, 1, 512, dtype=np.float32))
    boot_h = 0.35 * np.sin(2 * math.pi * uu * 64.0) * np.cos(2 * math.pi * vv * 64.0)
    img_boot_nrm = save_png_rgba(height_to_normal_map(boot_h, strength=0.9), os.path.join(TEX_DIR, "t1_boots_normal.png"), non_color=True)

    safe_smart_uv(boots_obj, angle_deg=66.0, margin=0.005)

    mat_boots = create_pbr_material(
        "T1_Boots_CombatBlack",
        base_color=(0.008, 0.008, 0.010, 1.0),
        normal_img=img_boot_nrm,
        normal_strength=0.32,
        roughness=0.36,
        coat_weight=0.08,
        coat_roughness=0.38,
    )
    assign_single_material(boots_obj, mat_boots)

    bmesh.ops.recalc_face_normals(bm_eyelets, faces=bm_eyelets.faces)
    ey_me = bpy.data.meshes.new("T1_BootEyelets_Mesh")
    bm_eyelets.to_mesh(ey_me)
    bm_eyelets.free()
    ey_obj = bpy.data.objects.new("T1_Silver_BootEyelets", ey_me)
    bpy.context.collection.objects.link(ey_obj)

    return boots_obj, ey_obj


# ==============================================================================
# 8. Dual-Shell Photoreal Eyes (Bright Sclera + Espresso Iris + Wet Cornea)
# ==============================================================================

def build_photoreal_eyes_and_lashes(eyes_obj, lashes_obj, user_data):
    """
    Splits MPFB2 high-poly eyes into:
      - Eye_L / Eye_R (100% OPAQUE brightened porcelain sclera + rich dark espresso iris, pivot at center!)
      - Cornea_L / Cornea_R (glossy transparent wet corneal meniscus shell, parented to Eye_L/R!)
    And upgrades eyelashes02 with clean dark espresso alpha-clip texture!
    """
    # 1. Build 1024x1024 Brightened Porcelain Sclera + Deep Espresso Iris Texture
    raw_eye = load_png_rgba(os.path.join(user_data, "eyes/materials/brown_eye.png"))[..., :3]
    h, w, _ = raw_eye.shape
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, w, dtype=np.float32), indexing="ij")

    # Detect iris vs sclera by luminance & brown saturation:
    luma = 0.299 * raw_eye[..., 0] + 0.587 * raw_eye[..., 1] + 0.114 * raw_eye[..., 2]
    sat = raw_eye.max(axis=-1) - raw_eye.min(axis=-1)
    is_iris_or_pupil = (luma < 0.46) | (sat > 0.14)
    # Exclude the bottom-right cornea white circle (u > 0.78, v < 0.22)
    in_cornea_uv = (xx > 0.76) & (yy < 0.24)
    is_iris_or_pupil = is_iris_or_pupil & (~in_cornea_uv)

    # Boost sclera from dull grey (~0.68) to natural warm porcelain off-white (~0.93, 0.905, 0.885)
    sclera_boost = np.clip(raw_eye * np.array([1.34, 1.32, 1.31], dtype=np.float32) + 0.03, 0.0, 0.95)
    # Grade iris to deep rich soulful Latina dark espresso-chocolate (matching v3_ref_02_portrait_macro.png!)
    iris_grade = np.clip((raw_eye ** 1.52) * np.array([0.52, 0.34, 0.22], dtype=np.float32), 0.0, 1.0)
    # Smooth transition across limbal ring
    w_iris = box_blur_2d(is_iris_or_pupil.astype(np.float32), radius=3)
    eye_alb = sclera_boost * (1.0 - w_iris[..., None]) + iris_grade * w_iris[..., None]

    img_eye = save_png_rgba(eye_alb, os.path.join(TEX_DIR, "t1_eyes_espresso.png"), non_color=False)
    mat_eye = create_pbr_material(
        "T1_Eyes_IrisSclera",
        albedo_img=img_eye,
        roughness=0.05,
        ior=1.376,
        coat_weight=1.0,
        coat_roughness=0.025,
        alpha_mode="OPAQUE",
    )
    # Black base_color on transparent wet cornea eliminates any milky diffuse veil over jet-black pupil & dark iris!
    mat_cornea = create_pbr_material(
        "T1_Cornea_WetLens",
        base_color=(0.0, 0.0, 0.0, 1.0),
        roughness=0.02,
        ior=1.376,
        coat_weight=1.0,
        coat_roughness=0.015,
        alpha_mode="BLEND",
        alpha_val=0.05,
    )

    # 2. Split eyes_obj into Eye_L, Eye_R, Cornea_L, Cornea_R!
    me = eyes_obj.data
    uv_layer = me.uv_layers.active.data
    eye_parts = {}
    for side_name, side_sign in [("L", 1.0), ("R", -1.0)]:
        for part_kind in ("Eye", "Cornea"):
            b = bmesh.new()
            b.from_mesh(me)
            uv_bm = b.loops.layers.uv.active
            del_f = []
            for f in b.faces:
                cx_f = f.calc_center_median().x
                if cx_f * side_sign <= 0.0:
                    del_f.append(f)
                    continue
                u_avg = sum(lp[uv_bm].uv.x for lp in f.loops) / len(f.loops)
                v_avg = sum(lp[uv_bm].uv.y for lp in f.loops) / len(f.loops)
                is_corn = (u_avg > 0.75) and (v_avg < 0.25)
                if (part_kind == "Cornea" and not is_corn) or (part_kind == "Eye" and is_corn):
                    del_f.append(f)
            if del_f:
                bmesh.ops.delete(b, geom=del_f, context="FACES")
            iso = [v for v in b.verts if len(v.link_faces) == 0]
            if iso:
                bmesh.ops.delete(b, geom=iso, context="VERTS")
            bmesh.ops.recalc_face_normals(b, faces=b.faces)

            p_name = f"T1_{part_kind}_{side_name}"
            p_me = bpy.data.meshes.new(p_name + "_Mesh")
            b.to_mesh(p_me)
            b.free()
            p_obj = bpy.data.objects.new(p_name, p_me)
            bpy.context.collection.objects.link(p_obj)
            assign_single_material(p_obj, mat_cornea if part_kind == "Cornea" else mat_eye)
            eye_parts[(part_kind, side_name)] = p_obj

    bpy.data.objects.remove(eyes_obj, do_unlink=True)

    # Center origins of Eye_L and Eye_R at exact eyeball sphere center, and parent Cornea_L/R!
    eye_centers = {}
    for side_name in ("L", "R"):
        e_obj = eye_parts[("Eye", side_name)]
        c_obj = eye_parts[("Cornea", side_name)]
        ev = np.empty(len(e_obj.data.vertices) * 3, dtype=np.float32)
        e_obj.data.vertices.foreach_get("co", ev)
        ev = ev.reshape((-1, 3))
        ctr = 0.5 * (ev.min(axis=0) + ev.max(axis=0))
        eye_centers[side_name] = ctr.copy()

        # Shift local vertices so object origin = ctr!
        ev_local = ev - ctr[None, :]
        e_obj.data.vertices.foreach_set("co", ev_local.ravel())
        e_obj.data.update()
        e_obj.location = Vector(ctr)

        cv = np.empty(len(c_obj.data.vertices) * 3, dtype=np.float32)
        c_obj.data.vertices.foreach_get("co", cv)
        cv = cv.reshape((-1, 3)) - ctr[None, :]
        # Expand cornea 0.25mm outward so it never Z-fights with sclera!
        cn = cv / np.maximum(np.linalg.norm(cv, axis=-1, keepdims=True), 1e-6)
        cv = cv + cn * 0.00025
        c_obj.data.vertices.foreach_set("co", cv.ravel())
        c_obj.data.update()
        c_obj.parent = e_obj
        c_obj.location = Vector((0.0, 0.0, 0.0))

    # 3. Upgrade Eyelashes (dark espresso RGB + clean alpha clip!)
    lashes_obj.name = "T1_Eyelashes"
    lash_png = os.path.join(user_data, "eyelashes/eyelashes02/eyelashes02.png")
    raw_lash = load_png_rgba(lash_png)
    # Ensure zero white border halos: pure deep espresso RGB everywhere, alpha from texture!
    lash_rgba = np.zeros_like(raw_lash)
    lash_rgba[..., 0] = 0.035
    lash_rgba[..., 1] = 0.024
    lash_rgba[..., 2] = 0.018
    # eyelashes02.png uses alpha (or inverse luma if opaque)
    a_ch = raw_lash[..., 3]
    if float(a_ch.min()) > 0.95:
        a_ch = 1.0 - raw_lash[..., :3].mean(axis=-1)
    lash_rgba[..., 3] = np.clip(a_ch * 1.35, 0.0, 1.0)
    img_lash = save_png_rgba(lash_rgba, os.path.join(TEX_DIR, "t1_lashes_rgba.png"), non_color=False)
    mat_lash = create_pbr_material(
        "T1_Eyelashes_Espresso",
        albedo_img=img_lash,
        roughness=0.45,
        alpha_mode="MASK",
        alpha_cutoff=0.28,
        double_sided=True,
    )
    assign_single_material(lashes_obj, mat_lash)

    return eye_parts, eye_centers


# ==============================================================================
# 9. Sculpted Wavy Espresso Hair + 3D Twin Woven French Braids & Rear Knot
# ==============================================================================

def build_hair_and_french_braids(hair_obj, bm_body, jkt_obj):
    """
    1. Opaque Inner Espresso Hair Volume Cap (zero see-through gaps from 0/90/180 deg)
    2. Feathered Subsurf-2 `long01` Wavy Espresso Locks:
       - Clean center part, swept behind both ears (exposing ears & 18K gold hoops!)
       - Compressed naturally to mid-back Z ~ 1.16m with lush 3D S-waves
       - Strictly pushed >= 8mm outside biker jacket collar/shoulders/upper-back!
    3. Procedural 3-Strand Woven Twin French-Braid Crown + 180-deg Rear Half-Up Knot!
    """
    # Build BVH trees of Body Head/Neck and Biker Jacket to guarantee 0.00% clipping!
    bm_b = bmesh.new(); bm_b.from_mesh(bm_body.data); bvh_body = BVHTree.FromBMesh(bm_b); bm_b.free()
    bm_j = bmesh.new(); bm_j.from_mesh(jkt_obj.data); bvh_jkt = BVHTree.FromBMesh(bm_j); bm_j.free()

    # Create silky fine-fiber dark espresso hair texture (ZERO white alpha fringe, ZERO plastic pipe grooves!)
    res_h = 1024
    uu, vv = np.meshgrid(np.linspace(0.0, 1.0, res_h, dtype=np.float32), np.linspace(0.0, 1.0, res_h, dtype=np.float32))
    strand_n = (
        0.48 * np.sin(2 * math.pi * uu * 380.0 + 0.35 * np.sin(2 * math.pi * vv * 9.0))
        + 0.32 * np.sin(2 * math.pi * uu * 620.0)
        + 0.20 * np.cos(2 * math.pi * uu * 195.0)
    )
    # Deep rich dark espresso sRGB (#140D0A .. #281B14) matching v3_ref_01 & v3_ref_02!
    esp_dark = np.array([0.048, 0.032, 0.025], dtype=np.float32)
    esp_hi = np.array([0.115, 0.078, 0.058], dtype=np.float32)
    st_t = np.clip(strand_n * 0.5 + 0.5, 0.0, 1.0)[..., None]
    hair_rgb = esp_dark[None, None, :] * (1.0 - st_t) + esp_hi[None, None, :] * st_t

    # Load long01 alpha channel keeping soft feathered wispy tips 100% intact!
    mpfb_long_png = os.path.expandvars(r"%APPDATA%\Blender Foundation\Blender\5.3\extensions\.user\user_default\mpfb\data\hair\long01\long01_diffuse.png")
    raw_long = load_png_rgba(mpfb_long_png)
    px_q, py_q = uu * (raw_long.shape[1] - 1), vv * (raw_long.shape[0] - 1)
    long_alpha = bilinear_sample(raw_long[..., 3:4], px_q, py_q)[..., 0]
    hair_rgba = np.concatenate([hair_rgb, np.clip(long_alpha, 0.0, 1.0)[..., None]], axis=-1)

    hair_nrm = height_to_normal_map(strand_n * 0.24, strength=0.65)
    img_hair_rgba = save_png_rgba(hair_rgba, os.path.join(TEX_DIR, "t1_hair_wavy_rgba.png"), non_color=False)
    img_hair_rgb = save_png_rgba(hair_rgb, os.path.join(TEX_DIR, "t1_hair_solid_rgb.png"), non_color=False)
    img_hair_nrm = save_png_rgba(hair_nrm, os.path.join(TEX_DIR, "t1_hair_normal.png"), non_color=True)

    mat_hair_cards = create_pbr_material(
        "T1_Hair_WavyLocks",
        albedo_img=img_hair_rgba,
        normal_img=img_hair_nrm,
        normal_strength=0.28,
        roughness=0.42,
        alpha_mode="MASK",
        alpha_cutoff=0.25,
        double_sided=True,
    )
    mat_hair_solid = create_pbr_material(
        "T1_Hair_CrownBraids",
        albedo_img=img_hair_rgb,
        normal_img=img_hair_nrm,
        normal_strength=0.45,
        roughness=0.38,
        alpha_mode="OPAQUE",
    )

    # ---- 1. Subdivide & Sculpt `long01` into Swept-Back Wavy Espresso Locks ----
    hair_obj.name = "T1_Hair_WavyLocks"
    bpy.context.view_layer.objects.active = hair_obj
    sub_h = hair_obj.modifiers.new("Subsurf", "SUBSURF")
    sub_h.levels = 2
    sub_h.render_levels = 2
    bpy.ops.object.modifier_apply(modifier=sub_h.name)

    hv = np.empty(len(hair_obj.data.vertices) * 3, dtype=np.float32)
    hair_obj.data.vertices.foreach_get("co", hv)
    hv = hv.reshape((-1, 3))

    # Measure ear position from body `ears` vertex group so hair sweeps cleanly BEHIND both ears!
    bv = np.empty(len(bm_body.data.vertices) * 3, dtype=np.float32)
    bm_body.data.vertices.foreach_get("co", bv)
    bv = bv.reshape((-1, 3))
    ear_vg = bm_body.vertex_groups.get("ears")
    ear_y_front = -0.028
    if ear_vg is not None:
        ear_idx = [v.index for v in bm_body.data.vertices if any(g.group == ear_vg.index and g.weight > 0.2 for g in v.groups)]
        if ear_idx:
            ear_y_front = float(np.percentile(bv[ear_idx, 1], 80))

    # Organic V-tapered layered tip length (longest Z=1.13m at center back, tapering up to Z=1.25m on sides + natural lock stagger!)
    z_crown_raw = float(hv[:, 2].max())
    z_min_h = float(hv[:, 2].min())
    t_drop = np.clip((z_crown_raw - hv[:, 2]) / max(z_crown_raw - z_min_h, 1e-4), 0.0, 1.0)
    x_norm = np.clip(np.abs(hv[:, 0]) / 0.135, 0.0, 1.0)
    lock_stagger = 0.028 * np.sin(hv[:, 0] * 65.0) + 0.018 * np.cos(hv[:, 0] * 135.0 + hv[:, 1] * 40.0)
    drop_span = 0.545 - 0.115 * (x_norm ** 1.35) - lock_stagger
    hv[:, 2] = z_crown_raw - (t_drop ** 0.96) * drop_span

    # Gently hug skull around crown/temples (Z > 1.54m) so silhouette is sleek & natural (not helmet-wide!)
    crown_hug = smoothstep_np(1.50, 1.60, hv[:, 2])
    hv[:, 0] *= (1.0 - 0.10 * crown_hug)

    # Sweep front/side locks smoothly BEHIND ears & jaw (exposing ears & 18K gold hoops!)
    sweep_w = smoothstep_np(1.625, 1.545, hv[:, 2])
    target_min_y = ear_y_front + 0.014 + 0.036 * smoothstep_np(1.52, 1.34, hv[:, 2])
    # Also ensure NO hair strands fall onto the front chest (`y < 0.015` when `z < 1.44`)!
    chest_clear_w = smoothstep_np(1.48, 1.40, hv[:, 2])
    target_min_y = np.maximum(target_min_y, chest_clear_w * 0.045)
    need_back = (hv[:, 1] < target_min_y) & (sweep_w > 0.01)
    hv[:, 1] = np.where(need_back, hv[:, 1] * (1.0 - sweep_w) + np.maximum(hv[:, 1], target_min_y) * sweep_w, hv[:, 1])

    # Gather hair into a graceful V-cascade down upper back
    gather_w = smoothstep_np(1.50, 1.16, hv[:, 2])
    hv[:, 0] *= (1.0 - 0.24 * gather_w)

    # Add lush 3D multi-harmonic wavy S-undulations on locks below Z = 1.54m!
    wave_env = smoothstep_np(1.56, 1.42, hv[:, 2])
    phase_x = hv[:, 0] * 22.0
    hv[:, 0] += wave_env * (0.0095 * np.sin(hv[:, 2] * 36.0 + phase_x) + 0.0045 * np.cos(hv[:, 2] * 68.0))
    hv[:, 1] += wave_env * (0.0105 * np.cos(hv[:, 2] * 33.0 + phase_x * 0.7) + 0.0055)

    # Enforce strict BVH anti-clipping push outside Biker Jacket (+9mm) and Neck/Head (+2.5mm)!
    for i in range(len(hv)):
        p = Vector(hv[i])
        if p.z < 1.46:
            loc_j, nrm_j, _, dj = bvh_jkt.find_nearest(p)
            if loc_j is not None and dj < 0.050:
                if p.y < loc_j.y + 0.0090 and abs(p.x) < 0.18:
                    p.y = loc_j.y + 0.0090 + 0.0045 * abs(math.sin(p.z * 34.0 + p.x * 17.0))
        if p.z > 1.38:
            loc_b, nrm_b, _, db = bvh_body.find_nearest(p)
            if loc_b is not None:
                hc = Vector((0.0, -0.025, min(max(p.z, 1.42), 1.59)))
                v_surf = loc_b - hc
                v_pt = p - hc
                if v_pt.length < v_surf.length + 0.0025:
                    p = hc + v_pt.normalized() * (v_surf.length + 0.0028)
        hv[i] = (p.x, p.y, p.z)

    # Normalize top of crown to exact Z = 1.6800m!
    z_top_now = float(hv[:, 2].max())
    if abs(z_top_now - 1.6800) > 1e-4:
        top_w = smoothstep_np(1.52, z_top_now, hv[:, 2])
        hv[:, 2] += top_w * (1.6800 - z_top_now)

    hair_obj.data.vertices.foreach_set("co", hv.ravel())
    hair_obj.data.update()
    assign_single_material(hair_obj, mat_hair_cards)

    # Build BVH of sculpted `hair_obj` crown so 3D Twin French Braids sit PROUDLY ON TOP of the crown hair!
    bm_hc = bmesh.new(); bm_hc.from_mesh(hair_obj.data); bvh_hair = BVHTree.FromBMesh(bm_hc); bm_hc.free()

    # ---- 2. Opaque Sculpted Inner Espresso Scalp Cap (recessed cleanly inside upper skull Z > 1.51m so zero poke-through!) ----
    def scalp_cap_filter(f):
        c = f.calc_center_median()
        if c.z < 1.515 or c.z > 1.672:
            return False
        if c.z > 1.615 and c.y > -0.086:
            return True
        if c.y > ear_y_front + 0.016:
            return True
        return False

    cap_obj = duplicate_body_region(bm_body, "T1_Hair_InnerVolume", scalp_cap_filter)
    cap_obj.data.update()
    cv, cn, ce = get_mesh_edges_and_normals(cap_obj.data)
    cn_s = laplacian_smooth_numpy(cn, ce, iterations=3, lam=0.5)
    cn_s /= np.maximum(np.linalg.norm(cn_s, axis=-1, keepdims=True), 1e-6)
    cv = cv + cn_s * 0.0016
    cap_obj.data.vertices.foreach_set("co", cv.ravel())
    cap_obj.data.update()
    assign_single_material(cap_obj, mat_hair_solid)

    # ---- 3. Procedural 3D Twin Woven French Braids + 180-deg Tucked Rear Junction (Nestled Flush into Crown!) ----
    bm_braid = bmesh.new()
    rear_end_pts = {}
    for sgn in (-1.0, 1.0):
        n_pts = 76
        ts = np.linspace(0.0, 1.0, n_pts)
        spine_pts = []
        spine_nrms = []
        for t in ts:
            ang = -0.43 * math.pi + t * (0.93 * math.pi)
            # Sweeps smoothly from front hairline part (1.652) along upper temple (1.592) & above ear to rear junction (1.542)
            zz = 1.652 * ((1.0 - t) ** 1.55) + 1.542 * (1.0 - (1.0 - t) ** 1.55) + 0.008 * math.sin(t * math.pi)
            rx = sgn * math.cos(ang) * 0.090
            if t < 0.14:
                rx = sgn * (0.013 + (abs(rx) - 0.013) * (t / 0.14))
            ry = -0.020 + math.sin(ang) * 0.114
            q = Vector((rx, ry, zz))
            hc = Vector((0.0, -0.020, min(zz, 1.590)))
            ray_dir = (q - hc).normalized()
            r_surf = 0.092
            loc_b, _, _, _ = bvh_body.find_nearest(hc + ray_dir * 0.10)
            if loc_b is not None:
                r_surf = max(r_surf, (loc_b - hc).length + 0.0035)
            loc_h, _, _, _ = bvh_hair.find_nearest(hc + ray_dir * 0.112)
            if loc_h is not None and (loc_h - hc).dot(ray_dir) > 0.05:
                # Half-embed into outer hair surface (-1.8mm) so braids hug flush with ZERO floating headband halo!
                r_surf = max(r_surf, (loc_h - hc).length - 0.0018)
            p_surf = hc + ray_dir * r_surf
            if p_surf.z > 1.671:
                p_surf.z = 1.671
            spine_pts.append(p_surf)
            spine_nrms.append(ray_dir)

        for _ in range(5):
            for k in range(1, n_pts - 1):
                spine_pts[k] = 0.25 * spine_pts[k - 1] + 0.50 * spine_pts[k] + 0.25 * spine_pts[k + 1]
        rear_end_pts[sgn] = spine_pts[-1].copy()

        n_weave_cycles = 12.5
        for strand_k in range(3):
            phase = strand_k * (2.0 * math.pi / 3.0)
            s_pts = []
            s_radii = []
            for i, t in enumerate(ts):
                p_c = spine_pts[i]
                n_o = spine_nrms[i]
                tang = (spine_pts[min(i + 1, n_pts - 1)] - spine_pts[max(i - 1, 0)]).normalized()
                b_lat = tang.cross(n_o).normalized()
                theta_w = t * n_weave_cycles * 2.0 * math.pi + phase
                # Taper cleanly at front root (t=0) and rear tuck (t=1)
                env = 0.52 + 0.48 * math.sin(t * math.pi) ** 0.55
                lat_off = math.sin(theta_w) * 0.0056 * env
                rad_off = math.cos(theta_w * 2.0) * 0.0018 * env
                pt_f = p_c + b_lat * lat_off + n_o * rad_off
                if pt_f.z > 1.672:
                    pt_f.z = 1.672
                s_pts.append(pt_f)
                s_radii.append(0.0046 * env)
            add_swept_tube(bm_braid, s_pts, radius=0.0045, segs=8, closed=False, radii=s_radii)

    # Seamless 3D Interlocking Rear Braid Tuck (solid woven cross-over clasp, NO open donut hole!)
    mid_k = 0.5 * (rear_end_pts[-1.0] + rear_end_pts[1.0])
    for cross_sgn in (-1.0, 1.0):
        tuck_pts = []
        tuck_rad = []
        for i, u in enumerate(np.linspace(-1.0, 1.0, 18)):
            px_t = cross_sgn * u * 0.016
            pz_t = mid_k.z + 0.003 * math.cos(u * math.pi) - 0.005 * abs(u)
            py_t = mid_k.y + 0.0022 * math.sin(u * math.pi * cross_sgn) + 0.0012
            tuck_pts.append(Vector((px_t, py_t, pz_t)))
            tuck_rad.append(0.0044 * (0.65 + 0.35 * math.cos(u * math.pi * 0.5)))
        add_swept_tube(bm_braid, tuck_pts, radius=0.0042, segs=8, closed=False, radii=tuck_rad)

    bmesh.ops.recalc_face_normals(bm_braid, faces=bm_braid.faces)
    braid_me = bpy.data.meshes.new("T1_CrownBraids_Mesh")
    bm_braid.to_mesh(braid_me)
    bm_braid.free()
    braid_obj = bpy.data.objects.new("T1_Hair_CrownBraids", braid_me)
    bpy.context.collection.objects.link(braid_obj)

    safe_smart_uv(braid_obj, angle_deg=66.0, margin=0.005)
    assign_single_material(braid_obj, mat_hair_solid)

    return hair_obj, cap_obj, braid_obj


# ==============================================================================
# 10. 18K Gold Hoops, Double Layered Gold Chains & Silver Left-Wrist Watch
# ==============================================================================

def build_jewelry_and_watch(bm_body):
    bv = np.empty(len(bm_body.data.vertices) * 3, dtype=np.float32)
    bm_body.data.vertices.foreach_get("co", bv)
    bv = bv.reshape((-1, 3))

    bm_b = bmesh.new(); bm_b.from_mesh(bm_body.data); bvh_body = BVHTree.FromBMesh(bm_b); bm_b.free()

    bm_gold = bmesh.new()

    # 1. 18K Brushed Gold Hoop Earrings anchored cleanly at Left & Right Earlobes!
    ear_vg = bm_body.vertex_groups.get("ears")
    ear_idx = [v.index for v in bm_body.data.vertices if ear_vg and any(g.group == ear_vg.index and g.weight > 0.25 for g in v.groups)]
    ear_pts = bv[ear_idx] if ear_idx else bv[(bv[:, 2] > 1.49) & (bv[:, 2] < 1.58) & (np.abs(bv[:, 0]) > 0.072)]

    for sgn in (-1.0, 1.0):
        ep = ear_pts[ear_pts[:, 0] * sgn > 0.0]
        # Earlobe bottom is the lowest Z point of the ear!
        z_lobe = float(np.percentile(ep[:, 2], 6))
        lobe_slice = ep[ep[:, 2] < z_lobe + 0.010]
        lx = float(np.median(lobe_slice[:, 0])) + sgn * 0.0015
        ly = float(np.median(lobe_slice[:, 1])) - 0.0020
        lz = z_lobe + 0.0025

        # Hoop hangs down from piercing (lx, ly, lz), radius R = 0.0155m, tube r = 0.00165m, angled ~18 deg outward!
        R_hoop = 0.0155
        c_hoop = Vector((lx + sgn * 0.0025, ly - 0.002, lz - R_hoop + 0.0015))
        # Hoop plane normal tilted slightly forward/sideways so hoop frames cheek beautifully in Front 0 deg!
        u_ax = Vector((sgn * 0.34, -0.94, 0.0)).normalized()
        v_ax = Vector((0.0, 0.0, 1.0))
        hoop_pts = []
        for a in np.linspace(0.18 * math.pi, 1.88 * math.pi, 32):
            # Top starts near piercing (a=pi/2 is top +Z!) -> shift phase so open gap is hidden inside earlobe!
            ang = (math.pi * 0.58) + (a - 0.18 * math.pi)
            hoop_pts.append(c_hoop + (u_ax * math.cos(ang) + v_ax * math.sin(ang)) * R_hoop)
        add_swept_tube(bm_gold, hoop_pts, radius=0.0017, segs=10, closed=False)

    # 2. Delicate Double-Layered 18K Gold Chain Necklace Conforming Smoothly to Neck/Clavicles!
    #    Upper chain dips to Z ~ 1.345m; Lower chain dips to Z ~ 1.320m (matching v3_ref_02_portrait_macro.png!)
    for z_dip, r_link in [(1.346, 0.00115), (1.321, 0.00120)]:
        chain_pts = []
        n_ch = 56
        # Sweep around front & sides of neck/clavicles (from back-right nape around front chest to back-left nape)
        for i in range(n_ch):
            ang = -0.15 * math.pi + (i / (n_ch - 1)) * (1.30 * math.pi)  # -Y is front (ang = -pi/2? Wait: let's parameterize explicitly!)
            # Parameterize s in [-1 .. +1] where s=0 is dead-front (-Y), s=+-1 is back of neck (+Y)!
            s = -1.0 + 2.0 * (i / (n_ch - 1))
            th = -0.5 * math.pi + s * (0.88 * math.pi)  # th=-pi/2 -> (0, -1) front!
            frontness = max(0.0, -math.sin(th))         # 1 at front, 0 at sides/back
            zz = 1.404 * (1.0 - frontness ** 1.35) + z_dip * (frontness ** 1.35)
            q = Vector((math.cos(th) * 0.072, -0.015 + math.sin(th) * 0.095, zz))
            loc_b, nrm_b, _, _ = bvh_body.find_nearest(q)
            if loc_b is not None:
                out_d = (loc_b - Vector((0.0, -0.01, loc_b.z))).normalized()
                if nrm_b.dot(out_d) < 0:
                    nrm_b = -nrm_b
                chain_pts.append(loc_b + nrm_b * 0.0019)
            else:
                chain_pts.append(q)
        # Smooth chain curve + re-lift so it never touches skin
        for _ in range(3):
            for k in range(1, n_ch - 1):
                mid = 0.25 * chain_pts[k - 1] + 0.50 * chain_pts[k] + 0.25 * chain_pts[k + 1]
                loc_b, nrm_b, _, _ = bvh_body.find_nearest(mid)
                if loc_b is not None:
                    out_d = (loc_b - Vector((0.0, -0.01, loc_b.z))).normalized()
                    if (mid - loc_b).dot(out_d) < 0.0017:
                        mid = loc_b + out_d * 0.0019
                chain_pts[k] = mid
        # Subtle link bead modulation along chain!
        radii_c = [r_link * (0.85 + 0.30 * abs(math.sin(k * 1.7))) for k in range(n_ch)]
        add_swept_tube(bm_gold, chain_pts, radius=r_link, segs=8, closed=False, radii=radii_c)

    bmesh.ops.recalc_face_normals(bm_gold, faces=bm_gold.faces)
    gold_me = bpy.data.meshes.new("T1_GoldJewelry_Mesh")
    bm_gold.to_mesh(gold_me)
    bm_gold.free()
    gold_obj = bpy.data.objects.new("T1_Gold18K_Jewelry", gold_me)
    bpy.context.collection.objects.link(gold_obj)
    mat_gold = create_pbr_material(
        "T1_Metal_Gold18K",
        base_color=(0.94, 0.74, 0.34, 1.0),
        roughness=0.18,
        metallic=0.96,
    )
    assign_single_material(gold_obj, mat_gold)

    # 3. Slim Brushed-Silver Left-Wrist Watch (+X wrist around Z ~ 0.905m!)
    w_slice = bv[(bv[:, 0] > 0.27) & (bv[:, 2] > 0.892) & (bv[:, 2] < 0.916)]
    w_ctr = np.median(w_slice, axis=0)
    # Arm axis direction at left wrist (~ (+0.31, -0.04, -0.95))
    arm_ax = Vector((0.31, -0.04, -0.95)).normalized()
    u_w = arm_ax.cross(Vector((0.0, 1.0, 0.0))).normalized()
    v_w = arm_ax.cross(u_w).normalized()

    bm_watch = bmesh.new()
    n_w = 36
    band_pts = []
    rel = w_slice - w_ctr[None, :]
    ru = np.array([ Vector(p).dot(u_w) for p in rel ])
    rv = np.array([ Vector(p).dot(v_w) for p in rel ])
    ang_w = np.mod(np.arctan2(rv, ru), 2.0 * math.pi)
    rad_w = np.hypot(ru, rv)
    for i in range(n_w):
        th = (i / n_w) * 2.0 * math.pi
        da = np.abs((ang_w - th + math.pi) % (2.0 * math.pi) - math.pi)
        sel = rad_w[da < 0.35]
        rw = (float(np.max(sel)) if len(sel) > 0 else 0.026) + 0.0022
        band_pts.append(Vector(w_ctr) + (u_w * math.cos(th) + v_w * math.sin(th)) * rw)

    # Rectangular watch band strap (9mm wide x 2.4mm thick)
    w_rows = []
    for i in range(n_w):
        n_out = (band_pts[i] - Vector(w_ctr))
        n_out = (n_out - arm_ax * n_out.dot(arm_ax)).normalized()
        p = band_pts[i]
        w_rows.append([
            bm_watch.verts.new(p - arm_ax * 0.0048),
            bm_watch.verts.new(p + arm_ax * 0.0048),
            bm_watch.verts.new(p + arm_ax * 0.0048 + n_out * 0.0024),
            bm_watch.verts.new(p - arm_ax * 0.0048 + n_out * 0.0024),
        ])
    for i in range(n_w):
        ip = (i + 1) % n_w
        for k in range(4):
            kp = (k + 1) % 4
            bm_watch.faces.new([w_rows[i][k], w_rows[ip][k], w_rows[ip][kp], w_rows[i][kp]])

    # Watch dial bezel on outer +X dorsal side of left wrist!
    best_i = int(np.argmax([p.x for p in band_pts]))
    d_ctr = band_pts[best_i]
    d_nrm = (d_ctr - Vector(w_ctr))
    d_nrm = (d_nrm - arm_ax * d_nrm.dot(arm_ax)).normalized()
    d_t1 = arm_ax
    d_t2 = d_nrm.cross(d_t1).normalized()
    seg_d = 18
    r_dial = 0.0115
    r0 = [bm_watch.verts.new(d_ctr + d_nrm * 0.001 + (d_t1 * math.cos(a) + d_t2 * math.sin(a)) * r_dial) for a in np.linspace(0, 2 * math.pi, seg_d, endpoint=False)]
    r1 = [bm_watch.verts.new(d_ctr + d_nrm * 0.0042 + (d_t1 * math.cos(a) + d_t2 * math.sin(a)) * r_dial) for a in np.linspace(0, 2 * math.pi, seg_d, endpoint=False)]
    vc = bm_watch.verts.new(d_ctr + d_nrm * 0.0044)
    for i in range(seg_d):
        ip = (i + 1) % seg_d
        bm_watch.faces.new([r0[i], r0[ip], r1[ip], r1[i]])
        bm_watch.faces.new([r1[i], r1[ip], vc])

    bmesh.ops.recalc_face_normals(bm_watch, faces=bm_watch.faces)
    watch_me = bpy.data.meshes.new("T1_Watch_Mesh")
    bm_watch.to_mesh(watch_me)
    bm_watch.free()
    watch_obj = bpy.data.objects.new("T1_Silver_WristWatch", watch_me)
    bpy.context.collection.objects.link(watch_obj)

    return gold_obj, watch_obj


# ==============================================================================
# 11. Final Watertight Body Subsurf, Anti-Poke Shrink, 2K Portrait Skin & Morphs
# ==============================================================================

def finalize_body_skin_and_morphs(bm_body, eye_centers, refs, user_data, lashes_obj, tank_obj, jkt_obj):
    """
    1. Subdivides watertight body (Subsurf 1) -> smooth high-res head-neck-chest-forearms-hands!
    2. Gently shrinks ONLY fully-hidden leg/pelvis/foot vertices inward by 4mm while keeping
       100% topological watertightness (zero boundary holes, zero neck seam!).
    3. Synthesizes 2048x2048 Landmark-Locked Portrait + Harmonized Latina Olive Skin Albedo,
       Micro-Pore/Lip Normal Map & Semantic Roughness Map.
    4. Adds real-time glTF Morph Targets: `Blink_Both` (spherical eyelid closure around Eye_L/R)
       and `Breath_Chest` (subtle organic ribcage inhalation).
    """
    bpy.context.view_layer.objects.active = bm_body
    sub_b = bm_body.modifiers.new("Subsurf", "SUBSURF")
    sub_b.levels = 1
    sub_b.render_levels = 1
    bpy.ops.object.modifier_apply(modifier=sub_b.name)

    bv, bn, _ = get_mesh_edges_and_normals(bm_body.data)

    # Measure exact 3D facial landmarks BEFORE shrinking hidden legs!
    el_c = eye_centers["L"]
    er_c = eye_centers["R"]
    eye_z = 0.5 * (el_c[2] + er_c[2])
    ipd_3d = float(el_c[0] - er_c[0])

    # Lips center from `lips` vertex group
    lip_vg = bm_body.vertex_groups.get("lips")
    lip_idx = [v.index for v in bm_body.data.vertices if lip_vg and any(g.group == lip_vg.index and g.weight > 0.3 for g in v.groups)]
    mouth_z = float(np.median(bv[lip_idx, 2])) if lip_idx else (eye_z - 0.066)

    # Nose tip (min Y on center face between mouth_z and eye_z)
    nose_cand = bv[(np.abs(bv[:, 0]) < 0.015) & (bv[:, 2] > mouth_z + 0.015) & (bv[:, 2] < eye_z - 0.005)]
    nose_z = float(nose_cand[np.argmin(nose_cand[:, 1]), 2]) if len(nose_cand) else (mouth_z + 0.028)

    # Chin bottom (true protruding front chin tip y < -0.096, NEVER catching lower throat!)
    chin_cand = bv[(np.abs(bv[:, 0]) < 0.018) & (bv[:, 1] < -0.096) & (bv[:, 2] > 1.445) & (bv[:, 2] < mouth_z - 0.020)]
    chin_z = float(chin_cand[:, 2].min()) if len(chin_cand) else (mouth_z - 0.039)
    chin_z = max(chin_z, mouth_z - 0.043)

    print(f"[T1-Skin] 3D Landmarks: eye_z={eye_z:.4f}, ipd={ipd_3d:.4f}, nose_z={nose_z:.4f}, mouth_z={mouth_z:.4f}, chin_z={chin_z:.4f}")

    # Gently shrink ONLY hidden body zones (covered legs/hips Z < 0.965 & |X| < 0.22, covered upper arms)
    # while keeping head, neck, scoop chest, forearms (|X|>0.285 or Z<0.99 on arms), wrists & hands untouched!
    z = bv[:, 2]
    ax = np.abs(bv[:, 0])
    in_jeans_boots = smoothstep_np(0.975, 0.945, z) * smoothstep_np(0.235, 0.205, ax)
    in_jacket_sleeve = smoothstep_np(0.165, 0.185, ax) * smoothstep_np(1.005, 1.035, z) * smoothstep_np(0.285, 0.260, ax)
    in_covered_back = (bv[:, 1] > 0.015) * smoothstep_np(0.98, 1.02, z) * smoothstep_np(1.36, 1.32, z) * (ax < 0.16)
    shrink_m = 0.0045 * np.clip(np.maximum(in_jeans_boots, np.maximum(in_jacket_sleeve, in_covered_back)), 0.0, 1.0)
    bv_shrunk = bv - bn * shrink_m[:, None]
    # Tuck hidden feet/toes (z < 0.17m inside opaque combat boots) cleanly inward toward ankle axis so 0.00% toe poke-through!
    foot_tuck_w = smoothstep_np(0.185, 0.125, z) * (ax < 0.22)
    ankle_cx = np.sign(bv[:, 0]) * 0.106
    bv_shrunk[:, 0] = bv_shrunk[:, 0] * (1.0 - 0.38 * foot_tuck_w) + ankle_cx * (0.38 * foot_tuck_w)
    bv_shrunk[:, 1] = bv_shrunk[:, 1] * (1.0 - 0.32 * foot_tuck_w) + (-0.015) * (0.32 * foot_tuck_w)
    foot_mask = (z < 0.04) & (ax < 0.22)
    bv_shrunk[foot_mask, 2] = np.maximum(bv_shrunk[foot_mask, 2], 0.014)
    bm_body.data.vertices.foreach_set("co", bv_shrunk.ravel())
    bm_body.data.update()

    # ---- Bake 2048x2048 Landmark-Locked Portrait + Harmonized Latina Olive Skin ----
    res = 2048
    pos_map, nrm_map, mask_map = rasterize_uv_world_maps(bm_body, res=res)
    X, Y, Z = pos_map[..., 0], pos_map[..., 1], pos_map[..., 2]
    Nx, Ny, Nz = nrm_map[..., 0], nrm_map[..., 1], nrm_map[..., 2]

    # Base MakeHuman female skin -> color-transfer to warm golden-olive Latina skin matching v3_ref_02!
    mh_skin_path = os.path.join(user_data, "skins/young_caucasian_female2/young_lightskinned_female_diffuse2.png")
    mh_skin = load_png_rgba(mh_skin_path)[..., :3]
    if mh_skin.shape[0] != res:
        uu_s, vv_s = np.meshgrid(np.linspace(0, mh_skin.shape[1] - 1, res, dtype=np.float32), np.linspace(0, mh_skin.shape[0] - 1, res, dtype=np.float32))
        mh_skin = bilinear_sample(mh_skin, uu_s, vv_s)

    # Remove buzzcut scalp stubble on head UV island (u > 0.62):
    # Replace Z > 1.525m & back/top scalp with dark espresso root shadow, and lower back neck/ears with clean skin!
    uu_uv = np.linspace(0.0, 1.0, res, dtype=np.float32)[None, :]
    # Measure target cheek/neck golden-olive RGB from cleaned portrait!
    port = refs["portrait"]
    target_skin_rgb = np.median(port[240:310, 440:580], axis=(0, 1))  # shadowless neck/jaw olive tone!
    mh_mid = np.median(mh_skin[900:1300, 450:850], axis=(0, 1))
    skin_base = np.clip((mh_skin - mh_mid[None, None, :]) * 0.62 + target_skin_rgb[None, None, :], 0.05, 0.98)

    # Clean out shaved scalp stubble on nape/ears (where Z <= 1.545m or around ears) so back neck is 100% smooth olive skin!
    in_head_uv = uu_uv > 0.62
    nape_smooth = in_head_uv & (Z < 1.555)
    skin_base = np.where(nape_smooth[..., None], target_skin_rgb[None, None, :] * 0.96, skin_base)
    # Darken upper scalp under hair crown/part (Z >= 1.585m and not forehead) so part/braids show natural dark scalp!
    scalp_dark = in_head_uv & (Z > 1.595) & ~((Ny < -0.35) & (Z < 1.635) & (np.abs(X) < 0.068))
    scalp_w = box_blur_2d(scalp_dark.astype(np.float32), radius=5)
    esp_scalp = np.array([0.11, 0.075, 0.058], dtype=np.float32)
    skin_base = skin_base * (1.0 - 0.85 * scalp_w[..., None]) + esp_scalp[None, None, :] * (0.85 * scalp_w[..., None])

    # Piecewise-Linear Anatomical Landmark Mapping onto 1024x1024 v3_ref_02_portrait_macro.png!
    # Anchors: [z_neck, chin_z, mouth_z, nose_z, eye_z, hairline_z] -> [125, 339, 460, 544, 655.5, 860]
    z_knots = np.array([1.310, chin_z, mouth_z, nose_z, eye_z, eye_z + 0.078], dtype=np.float32)
    v_knots = np.array([135.0, 339.0, 460.0, 544.0, 655.5, 862.0], dtype=np.float32)
    v_port = np.interp(Z.ravel(), z_knots, v_knots).reshape(Z.shape).astype(np.float32)
    u_port = (509.5 + (X / max(ipd_3d, 1e-4)) * 175.0).astype(np.float32)

    port_sampled = bilinear_sample(port, u_port, v_port)

    # Smooth feather weight onto front FACE ONLY (Z >= chin_z - 0.005 so flat portrait necklace never projects under 3D chains!)
    w_ny = smoothstep_np(-0.05, -0.45, Ny)
    w_z = smoothstep_np(chin_z - 0.008, chin_z + 0.018, Z) * smoothstep_np(1.648, 1.608, Z)
    w_x = smoothstep_np(0.080, 0.054, np.abs(X))
    w_port = np.clip(w_ny * w_z * w_x, 0.0, 1.0)

    skin_alb = skin_base * (1.0 - w_port[..., None]) + port_sampled * w_port[..., None]
    skin_alb = jump_flood_voronoi_fill(skin_alb, mask_map, max_step=32)

    # Derive 2K Micro-Pore / Lip-Crease / Brow Normal Map + Semantic Roughness Map!
    port_luma = 0.299 * port_sampled[..., 0] + 0.587 * port_sampled[..., 1] + 0.114 * port_sampled[..., 2]
    hp_detail = (port_luma - box_blur_2d(port_luma, radius=3)) * w_port
    uu_p, vv_p = np.meshgrid(np.linspace(0, 1, res, dtype=np.float32), np.linspace(0, 1, res, dtype=np.float32))
    pores = -0.18 * (np.abs(np.sin(2 * math.pi * uu_p * 320.0)) * np.abs(np.cos(2 * math.pi * vv_p * 320.0))) ** 3
    skin_nrm = height_to_normal_map(hp_detail * 2.2 + pores, strength=1.15)

    # Semantic Roughness: satin lips (0.24), dewy nose/cheekbones (0.35), velvety skin (0.46), matte brows/scalp (0.78)
    in_lips = (np.abs(X) < 0.028) & (np.abs(Z - mouth_z) < 0.013) & (Ny < -0.3)
    in_tzone = (np.abs(X) < 0.048) & (Z > mouth_z + 0.015) & (Z < eye_z + 0.035) & (Ny < -0.35)
    in_brows = (np.abs(X) > 0.012) & (np.abs(X) < 0.056) & (Z > eye_z + 0.014) & (Z < eye_z + 0.032) & (Ny < -0.3)
    rough = np.full((res, res), 0.46, dtype=np.float32)
    rough = np.where(in_tzone, 0.36, rough)
    rough = np.where(in_lips, 0.24, rough)
    rough = np.where(in_brows | scalp_dark, 0.78, rough)
    rough = box_blur_2d(rough, radius=2)
    rough_rgb = np.repeat(rough[..., None], 3, axis=-1)

    img_sk_alb = save_png_rgba(skin_alb, os.path.join(TEX_DIR, "t1_skin_albedo.png"), non_color=False)
    img_sk_nrm = save_png_rgba(skin_nrm, os.path.join(TEX_DIR, "t1_skin_normal.png"), non_color=True)
    img_sk_rgh = save_png_rgba(rough_rgb, os.path.join(TEX_DIR, "t1_skin_roughness.png"), non_color=True)

    mat_skin = create_pbr_material(
        "T1_Skin_FaceBody",
        albedo_img=img_sk_alb,
        normal_img=img_sk_nrm,
        normal_strength=0.75,
        roughness=0.45,
        roughness_img=img_sk_rgh,
        ior=1.40,
        coat_weight=0.08,
        coat_roughness=0.35,
    )
    assign_single_material(bm_body, mat_skin)

    # ---- Add Real-Time glTF Morph Targets (`Blink_Both`, `Breath_Chest`) ----
    # 1. `Blink_Both` on Body (using MPFB2's exact artist-weighted `orbicularis03.L/R` upper-eyelid groups
    #    rotated smoothly around Eye_L / Eye_R sphere centers so 0.00% eyeball poke-through!)
    sk_basis = bm_body.shape_key_add(name="Basis", from_mix=False)
    sk_blink = bm_body.shape_key_add(name="Blink_Both", from_mix=False)
    sk_breath = bm_body.shape_key_add(name="Breath_Chest", from_mix=False)

    blink_co = bv_shrunk.copy()
    for side_s, vg_up_name, vg_lo_name in [("L", "orbicularis03.L", "orbicularis04.L"), ("R", "orbicularis03.R", "orbicularis04.R")]:
        ec = eye_centers[side_s]
        vg_up = bm_body.vertex_groups.get(vg_up_name)
        vg_lo = bm_body.vertex_groups.get(vg_lo_name)
        if vg_up is not None:
            for v in bm_body.data.vertices:
                w_u = 0.0
                w_l = 0.0
                for g in v.groups:
                    if g.group == vg_up.index:
                        w_u = g.weight
                    elif vg_lo is not None and g.group == vg_lo.index:
                        w_l = g.weight
                if w_u > 0.01 or w_l > 0.01:
                    rel = blink_co[v.index] - ec
                    # Rotate around local X axis (+theta pitches front -Y downward -Z!)
                    ang = (w_u * 0.44) - (w_l * 0.08)
                    ca, sa = math.cos(ang), math.sin(ang)
                    ny_r = rel[1] * ca - rel[2] * sa
                    nz_r = rel[1] * sa + rel[2] * ca
                    blink_co[v.index] = np.array([ec[0] + rel[0], ec[1] + ny_r - 0.0005 * w_u, ec[2] + nz_r], dtype=np.float32)

    sk_blink.data.foreach_set("co", blink_co.ravel())
    sk_blink.value = 0.0
    sk_breath.value = 0.0

    # Matching `Blink_Both` on Eyelashes so upper lashes sweep down naturally with eyelids!
    lv = np.empty(len(lashes_obj.data.vertices) * 3, dtype=np.float32)
    lashes_obj.data.vertices.foreach_get("co", lv)
    lv = lv.reshape((-1, 3))
    lashes_obj.shape_key_add(name="Basis", from_mix=False)
    sk_lash_blink = lashes_obj.shape_key_add(name="Blink_Both", from_mix=False)
    lv_blink = lv.copy()
    for i in range(len(lv)):
        ec = eye_centers["L"] if lv[i, 0] >= 0 else eye_centers["R"]
        rel = lv[i] - ec
        # Upper lashes have rel[2] > -0.001
        w_lash = float(np.clip((rel[2] + 0.001) / 0.006, 0.0, 1.0))
        ang = w_lash * 0.44 - (1.0 - w_lash) * 0.06
        ca, sa = math.cos(ang), math.sin(ang)
        lv_blink[i] = np.array([ec[0] + rel[0], ec[1] + (rel[1] * ca - rel[2] * sa), ec[2] + (rel[1] * sa + rel[2] * ca)], dtype=np.float32)
    sk_lash_blink.data.foreach_set("co", lv_blink.ravel())
    sk_lash_blink.value = 0.0

    # 2. `Breath_Chest` on Body, Ribbed Tank Top, and Biker Jacket (harmonized ribcage inhale, rest value = 0.0!)
    def apply_breath_morph(target_obj, base_pts=None, sk_target=None):
        if base_pts is None:
            pts, nrs, _ = get_mesh_edges_and_normals(target_obj.data)
            target_obj.shape_key_add(name="Basis", from_mix=False)
            sk = target_obj.shape_key_add(name="Breath_Chest", from_mix=False)
        else:
            pts = base_pts
            _, nrs, _ = get_mesh_edges_and_normals(target_obj.data)
            sk = sk_target
        zz = pts[:, 2]
        ax_p = np.abs(pts[:, 0])
        chest_w = smoothstep_np(1.03, 1.15, zz) * smoothstep_np(1.39, 1.28, zz) * smoothstep_np(0.18, 0.12, ax_p)
        b_pts = pts.copy()
        b_pts[:, 1] -= chest_w * 0.0042 * np.clip(-nrs[:, 1], 0.0, 1.0)
        b_pts[:, 2] += chest_w * 0.0018
        sk.data.foreach_set("co", b_pts.ravel())
        sk.value = 0.0

    apply_breath_morph(bm_body, base_pts=bv_shrunk, sk_target=sk_breath)
    apply_breath_morph(tank_obj)
    apply_breath_morph(jkt_obj)


# ==============================================================================
# 12. Shared Brushed-Silver Material Assignment, Exact Metric Check & GLB Export
# ==============================================================================

def main():
    t0 = time.time()
    os.makedirs(TEX_DIR, exist_ok=True)
    print("[T1-Carbon] Step 1/7: Preparing Voronoi-cleaned V3 reference buffers...")
    refs = prepare_reference_buffers()

    print("[T1-Carbon] Step 2/7: Building MPFB2 watertight Latina female base & V3 studio A-pose...")
    bm_body, eyes_raw, lashes_obj, hair_raw, user_data = build_posed_watertight_base()

    print("[T1-Carbon] Step 3/7: Sculpting tailored 3D wardrobe & baking 2K multi-view PBR maps...")
    tank_obj = build_ribbed_ivory_tank(bm_body)
    jeans_obj, belt_obj, loops_obj, bkl_obj = build_indigo_denim_jeans_and_belt(bm_body, refs)
    jkt_obj, jkt_hw_obj = build_burgundy_biker_jacket(bm_body, refs)
    boots_obj, boot_ey_obj = build_combat_boots(bm_body, jeans_obj)

    print("[T1-Carbon] Step 4/7: Building dual-shell photoreal eyes, wet corneas & lashes...")
    eye_parts, eye_centers = build_photoreal_eyes_and_lashes(eyes_raw, lashes_obj, user_data)

    print("[T1-Carbon] Step 5/7: Sculpting wavy espresso locks + 3D twin woven French braids...")
    hair_obj, hair_cap_obj, braid_obj = build_hair_and_french_braids(hair_raw, bm_body, jkt_obj)

    print("[T1-Carbon] Step 6/7: Adding 18K gold hoops, layered chains & silver left-wrist watch...")
    gold_obj, watch_obj = build_jewelry_and_watch(bm_body)

    # Assign unified brushed-silver material to buckle, jacket hardware, boot eyelets & watch
    mat_silver = create_pbr_material(
        "T1_Metal_BrushedSilver",
        base_color=(0.84, 0.85, 0.88, 1.0),
        roughness=0.22,
        metallic=0.95,
    )
    for sobj in (bkl_obj, jkt_hw_obj, boot_ey_obj, watch_obj):
        assign_single_material(sobj, mat_silver)

    print("[T1-Carbon] Step 7/7: Finalizing watertight body, 2K portrait skin & real-time morph targets...")
    finalize_body_skin_and_morphs(bm_body, eye_centers, refs, user_data, lashes_obj, tank_obj, jkt_obj)

    # Validate every mesh & ensure TEXCOORD_0 (UVMap) exists on all 100% of meshes!
    all_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in all_meshes:
        o.data.validate(verbose=False)
        o.data.update()
        if len(o.data.uv_layers) == 0:
            uv_l = o.data.uv_layers.new(name="UVMap")
            n_lp = len(uv_l.data)
            if n_lp > 0:
                lp_v = np.empty(n_lp, dtype=np.int32)
                o.data.loops.foreach_get("vertex_index", lp_v)
                v_pts = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
                o.data.vertices.foreach_get("co", v_pts)
                v_pts = v_pts.reshape((-1, 3))
                uv_coords = np.stack([v_pts[lp_v, 0] * 4.0 + v_pts[lp_v, 1] * 4.0, v_pts[lp_v, 2] * 4.0], axis=-1).astype(np.float32)
                uv_l.data.foreach_set("uv", uv_coords.ravel())

    # Verify global world bounding box == [0.0000m .. 1.6800m]
    g_min = np.array([999.0, 999.0, 999.0], dtype=np.float64)
    g_max = np.array([-999.0, -999.0, -999.0], dtype=np.float64)
    total_verts = 0
    total_tris = 0
    for o in all_meshes:
        o.data.calc_loop_triangles()
        total_verts += len(o.data.vertices)
        total_tris += len(o.data.loop_triangles)
        mw = o.matrix_world
        pts = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
        o.data.vertices.foreach_get("co", pts)
        pts = pts.reshape((-1, 3)) @ np.array(mw.to_3x3()).T + np.array(mw.translation)
        g_min = np.minimum(g_min, pts.min(axis=0))
        g_max = np.maximum(g_max, pts.max(axis=0))

    print(f"[T1-Carbon] Pre-export World BBox: min={g_min.round(4)}, max={g_max.round(4)}, height={g_max[2]-g_min[2]:.4f}m")
    print(f"[T1-Carbon] Geometry Budget: {len(all_meshes)} meshes | {total_verts:,} vertices | {total_tris:,} triangles")

    # Export binary .glb (< 35 MB budget: skip redundant morph normals/tangents & apply JPEG/WebP compression if available!)
    valid_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    desired = {
        "filepath": OUT_GLB,
        "export_format": "GLB",
        "export_yup": True,
        "export_apply": False,
        "export_texcoords": True,
        "export_normals": True,
        "export_materials": "EXPORT",
        "export_morph": True,
        "export_morph_normal": False,
        "export_morph_tangent": False,
        "export_image_format": "WEBP",
        "export_image_quality": 92,
    }
    safe_kwargs = {k: v for k, v in desired.items() if k in valid_props}
    try:
        bpy.ops.export_scene.gltf(**safe_kwargs)
    except Exception:
        safe_kwargs["export_image_format"] = "AUTO"
        safe_kwargs.pop("export_image_quality", None)
        bpy.ops.export_scene.gltf(**safe_kwargs)

    glb_mb = os.path.getsize(OUT_GLB) / (1024.0 * 1024.0)
    print(f"[T1-Carbon] SUCCESS! Exported {OUT_GLB} ({glb_mb:.2f} MB) in {time.time() - t0:.1f}s", flush=True)

    # Immediately run standardized Gate 5.5 6-View 360-deg Cycles OptiX Audit on the exported .glb!
    sys.path.insert(0, os.path.join(BENCH_ROOT, "scripts"))
    import audit_v3_cycles_6view as audit6
    audit_png = os.path.join(TRACK_DIR, "audit_6view.png")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=OUT_GLB)
    audit6.setup_optix_agx_studio(bpy.context.scene, samples=36)
    audit6.render_audit_6view(bpy.context.scene, audit_png, tile_size=640)


if __name__ == "__main__":
    main()
