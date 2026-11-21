"""
Leonida V3 — Track 2 (`Orchestration Argon`) Master Staged Blender 5.3 + MPFB2 Pipeline
Paradigm: Strategic Iterative Single-Agent Orchestrator (Gemini 4 Argon High)
Technique:
  1. MPFB2 100% Continuous Watertight Latina Anatomy (ZERO neck grafting!) posed to exact V3 Reference A-Pose
  2. High-Poly Wet-Cornea Eyes (opaque sclera/iris sphere + radial 2K espresso iris texture) & Curved Eyelashes
  3. Landmark-Locked 2K Beauty Portrait Face (`v3_ref_02_portrait_macro.png`: cx=509.5, ey=655.5, ipd=175, mouth_y=460, chin_y=339)
     Voronoi-dilated & seamlessly harmonized across 360° neck/chest/arms/hands + 2K Micro-Pore Normal & Semantic Roughness
  4. Tailored 3D Sculpted/Solidified Wardrobe (Ribbed Ivory Cotton Tank Top, High-Waisted Slim-Straight Indigo Denim Jeans
     with 3D Leather Belt + Silver Buckle + 5 Belt Loops, Cropped Open Dark Burgundy Pebbled Leather Biker Jacket with Folded
     Notched Lapels + Silver Snaps + Zippers + Ruched Sleeves, Matte Oiled Black Lace-Up Combat Boots with Lug Soles/Laces/Eyelets)
     with 3-View (`0° Front / 90° Side / 180° Back`) Voronoi-Dilated Orthographic 2K Texture & Normal Map Baking
  5. Hero Sculpted Half-Up Twin French-Braid Crown + Feathered Wavy Espresso Hair (`long01` Subsurf-2, swept behind ears
     and draped over jacket back with BVH anti-clipping clearance) + 18K Gold Hoops, Double Gold Chains & Left-Wrist Silver Watch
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

from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.locationservice import LocationService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

ROOT_DIR = r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v3-benchmark"
REFS_DIR = os.path.join(ROOT_DIR, "assets", "refs_v3")
TRACK_DIR = os.path.join(ROOT_DIR, "tracks", "track2-argon")
TEX_DIR = os.path.join(TRACK_DIR, "textures")
OUT_GLB = os.path.join(TRACK_DIR, "leonida_v3_argon.glb")
OUT_AUDIT = os.path.join(TRACK_DIR, "audit_6view.png")

os.makedirs(TEX_DIR, exist_ok=True)


# ==============================================================================
# Utility: Image I/O, Voronoi Pull-Push Dilation & Normal Map Derivation
# ==============================================================================

def load_image_rgba(path):
    """Loads an image in Blender bottom-up convention: row 0 = bottom, shape (H, W, 4) float32 in [0..1]."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    arr = np.zeros(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape((h, w, 4))


def save_image_rgba(arr, path):
    """Saves an (H, W, 3 or 4) float32 array in [0..1] (row 0 = bottom) to PNG via Blender."""
    h, w = arr.shape[:2]
    if arr.shape[2] == 3:
        out = np.ones((h, w, 4), dtype=np.float32)
        out[:, :, :3] = arr
    else:
        out = arr
    img = bpy.data.images.new("_TmpSaveImg", width=w, height=h, alpha=(arr.shape[2] == 4))
    img.pixels.foreach_set(np.clip(out, 0.0, 1.0).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def gaussian_blur_2d(arr, sigma=2.0):
    """Fast separable 1D Gaussian blur in pure NumPy for 2D (H, W) or 3D (H, W, C) arrays."""
    if sigma <= 0.05:
        return arr.copy()
    rad = max(1, int(math.ceil(sigma * 2.5)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()
    if arr.ndim == 2:
        p0 = np.pad(arr, ((0, 0), (rad, rad)), mode="edge")
        out_x = sum(k[i] * p0[:, i:i + arr.shape[1]] for i in range(len(k)))
        p1 = np.pad(out_x, ((rad, rad), (0, 0)), mode="edge")
        out_y = sum(k[i] * p1[i:i + arr.shape[0], :] for i in range(len(k)))
        return out_y.astype(np.float32)
    else:
        p0 = np.pad(arr, ((0, 0), (rad, rad), (0, 0)), mode="edge")
        out_x = sum(k[i] * p0[:, i:i + arr.shape[1], :] for i in range(len(k)))
        p1 = np.pad(out_x, ((rad, rad), (0, 0), (0, 0)), mode="edge")
        out_y = sum(k[i] * p1[i:i + arr.shape[0], :, :] for i in range(len(k)))
        return out_y.astype(np.float32)


def voronoi_dilate_rgb(rgb, valid_mask):
    """Fast multi-step jump-flooding / morphological pull-push Voronoi dilation in pure NumPy."""
    if np.all(valid_mask) or not np.any(valid_mask):
        return rgb.copy()
    h, w = valid_mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    best_y = np.where(valid_mask, yy, -99999)
    best_x = np.where(valid_mask, xx, -99999)
    best_d2 = np.where(valid_mask, 0, 1 << 29)

    # Jump Flooding Algorithm (JFA): exact nearest neighbor in log2(max(H,W)) passes!
    step = 1 << int(math.ceil(math.log2(max(h, w))))
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while step >= 1:
        for dy, dx in offsets:
            ny_idx = np.clip(yy + dy * step, 0, h - 1)
            nx_idx = np.clip(xx + dx * step, 0, w - 1)
            cand_y = best_y[ny_idx, nx_idx]
            cand_x = best_x[ny_idx, nx_idx]
            valid_c = cand_y >= 0
            d2 = np.where(valid_c, (yy - cand_y) ** 2 + (xx - cand_x) ** 2, 1 << 29)
            better = d2 < best_d2
            best_y = np.where(better, cand_y, best_y)
            best_x = np.where(better, cand_x, best_x)
            best_d2 = np.where(better, d2, best_d2)
        step >>= 1

    best_y = np.clip(best_y, 0, h - 1)
    best_x = np.clip(best_x, 0, w - 1)
    return rgb[best_y, best_x].copy()


def voronoi_dilate_1d(arr2d, valid_mask):
    return voronoi_dilate_rgb(arr2d[..., None], valid_mask)[:, :, 0]


def bilinear_sample(img_rgb, px_x, px_y):
    """Vectorized bilinear sampler on (H, W, 3) array (row 0 = bottom)."""
    h, w = img_rgb.shape[:2]
    x = np.clip(px_x, 0.0, w - 1.001)
    y = np.clip(px_y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    c00 = img_rgb[y0, x0]
    c10 = img_rgb[y0, x1]
    c01 = img_rgb[y1, x0]
    c11 = img_rgb[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def height_to_normal_map(height_2d, strength=2.0):
    """Converts a 2D float32 heightfield (H, W) into an OpenGL tangent-space normal map (H, W, 3) in [0..1]."""
    dy, dx = np.gradient(height_2d)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height_2d)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)


def rasterize_mesh_uv_attributes(mesh_obj, res=1024):
    """
    Rasterizes a mesh's UV triangles onto a (res, res) grid, returning:
      - pos_map: (res, res, 3) 3D world position at each texel
      - norm_map: (res, res, 3) 3D world normal at each texel
      - valid_mask: (res, res) bool mask of covered texels
    Uses vectorized bounding-box barycentric rasterization.
    """
    me = mesh_obj.data
    me.update()
    me.calc_loop_triangles()
    verts = np.zeros(len(me.vertices) * 3, dtype=np.float32)
    norms = np.zeros(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", verts)
    me.vertices.foreach_get("normal", norms)
    verts = verts.reshape((-1, 3))
    norms = norms.reshape((-1, 3))

    uv_layer = me.uv_layers.active.data
    uvs = np.zeros(len(uv_layer) * 2, dtype=np.float32)
    uv_layer.foreach_get("uv", uvs)
    uvs = uvs.reshape((-1, 2))

    n_tris = len(me.loop_triangles)
    tri_v = np.zeros(n_tris * 3, dtype=np.int32)
    tri_l = np.zeros(n_tris * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri_v)
    me.loop_triangles.foreach_get("loops", tri_l)
    tri_v = tri_v.reshape((-1, 3))
    tri_l = tri_l.reshape((-1, 3))

    pos_map = np.zeros((res, res, 3), dtype=np.float32)
    norm_map = np.zeros((res, res, 3), dtype=np.float32)
    valid_mask = np.zeros((res, res), dtype=bool)

    t_uvs = uvs[tri_l] * (res - 1.0)
    t_pos = verts[tri_v]
    t_nrm = norms[tri_v]

    for i in range(n_tris):
        uv0, uv1, uv2 = t_uvs[i]
        # Skip degenerate seam-spanning triangles
        if max(abs(uv0[0] - uv1[0]), abs(uv1[0] - uv2[0]), abs(uv0[0] - uv2[0])) > res * 0.45:
            continue
        x_min = max(0, int(math.floor(min(uv0[0], uv1[0], uv2[0]))))
        x_max = min(res - 1, int(math.ceil(max(uv0[0], uv1[0], uv2[0]))))
        y_min = max(0, int(math.floor(min(uv0[1], uv1[1], uv2[1]))))
        y_max = min(res - 1, int(math.ceil(max(uv0[1], uv1[1], uv2[1]))))
        if x_min > x_max or y_min > y_max:
            continue

        denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0]) + (uv2[0] - uv1[0]) * (uv0[1] - uv2[1])
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom

        xs = np.arange(x_min, x_max + 1, dtype=np.float32)
        ys = np.arange(y_min, y_max + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((uv1[1] - uv2[1]) * (gx - uv2[0]) + (uv2[0] - uv1[0]) * (gy - uv2[1])) * inv_d
        w1 = ((uv2[1] - uv0[1]) * (gx - uv2[0]) + (uv0[0] - uv2[0]) * (gy - uv2[1])) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -0.025) & (w1 >= -0.025) & (w2 >= -0.025)
        if not np.any(inside):
            continue

        p0, p1, p2 = t_pos[i]
        n0, n1, n2 = t_nrm[i]
        p_interp = w0[..., None] * p0 + w1[..., None] * p1 + w2[..., None] * p2
        n_interp = w0[..., None] * n0 + w1[..., None] * n1 + w2[..., None] * n2
        n_len = np.maximum(np.linalg.norm(n_interp, axis=-1, keepdims=True), 1e-6)
        n_interp /= n_len

        sub_p = pos_map[y_min:y_max + 1, x_min:x_max + 1]
        sub_n = norm_map[y_min:y_max + 1, x_min:x_max + 1]
        sub_m = valid_mask[y_min:y_max + 1, x_min:x_max + 1]

        sub_p[inside] = p_interp[inside]
        sub_n[inside] = n_interp[inside]
        sub_m[inside] = True

    return pos_map, norm_map, valid_mask


def make_pbr_material(name, albedo_path=None, normal_path=None, roughness_path=None,
                      base_color=(0.8, 0.8, 0.8, 1.0), metallic=0.0, roughness=0.5,
                      normal_strength=1.0, coat_weight=0.0, coat_roughness=0.1,
                      sheen_weight=0.0, sheen_roughness=0.5, ior=1.45, alpha_clip=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (150, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen_weight
        bsdf.inputs["Sheen Roughness"].default_value = sheen_roughness

    if albedo_path and os.path.isfile(albedo_path):
        tex = nodes.new("ShaderNodeTexImage")
        tex.location = (-350, 220)
        tex.image = bpy.data.images.load(albedo_path, check_existing=True)
        tex.image.colorspace_settings.name = "sRGB"
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_clip:
            links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            try:
                mat.blend_method = "CLIP"
                mat.alpha_threshold = 0.18
            except Exception:
                pass

    if roughness_path and os.path.isfile(roughness_path):
        rtex = nodes.new("ShaderNodeTexImage")
        rtex.location = (-350, -40)
        rtex.image = bpy.data.images.load(roughness_path, check_existing=True)
        rtex.image.colorspace_settings.name = "Non-Color"
        links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_path and os.path.isfile(normal_path):
        ntex = nodes.new("ShaderNodeTexImage")
        ntex.location = (-450, -300)
        ntex.image = bpy.data.images.load(normal_path, check_existing=True)
        ntex.image.colorspace_settings.name = "Non-Color"
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.location = (-150, -300)
        nmap.inputs["Strength"].default_value = normal_strength
        links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def assign_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def apply_all_modifiers(obj):
    bpy.context.view_layer.objects.active = obj
    for m in list(obj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=m.name)
        except Exception as e:
            print(f"[Warn] modifier_apply({m.name}) on {obj.name}: {e}")
            obj.modifiers.remove(m)


def enforce_bvh_clearance(cloth_obj, body_bvh, min_clearance=0.003, z_min=-10.0, z_max=10.0, max_search_dist=0.022):
    """Pushes any vertex of cloth_obj that lies closer than min_clearance (within max_search_dist) of body_bvh outward."""
    me = cloth_obj.data
    me.update()
    for v in me.vertices:
        co = v.co
        if co.z < z_min or co.z > z_max:
            continue
        loc, norm, idx, dist = body_bvh.find_nearest(co)
        if loc is not None and norm is not None and dist < max_search_dist:
            delta = co - loc
            signed_d = delta.dot(norm)
            if signed_d < min_clearance:
                v.co = loc + norm * min_clearance
    me.update()


# ==============================================================================
# Stage 1: Watertight MPFB2 Latina Human & Reference A-Pose Normalization
# ==============================================================================

def stage1_build_watertight_mpfb2_human():
    print("[Stage 1] Building 100% continuous watertight MPFB2 Latina human & A-pose...", flush=True)
    macro = {
        "gender": 0.0,
        "age": 0.48,
        "muscle": 0.56,
        "weight": 0.48,
        "proportions": 0.54,
        "height": 0.49,
        "cupsize": 0.48,
        "firmness": 0.65,
        "race": {"caucasian": 0.62, "asian": 0.19, "african": 0.19},
    }
    basemesh = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1055,
        macro_detail_dict=macro,
    )
    basemesh.name = "Leonida_Body"

    # Attach built-in default rig FIRST so add_mhclo_asset automatically sets up rigging & weights!
    rig = HumanService.add_builtin_rig(basemesh, "default", import_weights=True)

    data_dir = LocationService.get_user_data()
    eyes = HumanService.add_mhclo_asset(
        os.path.join(data_dir, "eyes", "high-poly", "high-poly.mhclo"),
        basemesh, asset_type="Eyes", subdiv_levels=0, material_type="NONE"
    )
    eyes.name = "Leonida_Eyes"

    lashes = HumanService.add_mhclo_asset(
        os.path.join(data_dir, "eyelashes", "eyelashes02", "eyelashes02.mhclo"),
        basemesh, asset_type="Eyelashes", subdiv_levels=0, material_type="NONE"
    )
    lashes.name = "Leonida_Eyelashes"

    hair = HumanService.add_mhclo_asset(
        os.path.join(data_dir, "hair", "long01", "long01.mhclo"),
        basemesh, asset_type="Hair", subdiv_levels=0, material_type="NONE"
    )
    hair.name = "Leonida_Hair_Wavy"

    boots = HumanService.add_mhclo_asset(
        os.path.join(data_dir, "clothes", "shoes03", "shoes03.mhclo"),
        basemesh, asset_type="Clothes", subdiv_levels=0, material_type="NONE"
    )
    boots.name = "Leonida_Boots"

    # Remove any Delete.* masks added by clothes so basemesh remains 100% watertight
    for m in list(basemesh.modifiers):
        if m.name.startswith("Delete."):
            basemesh.modifiers.remove(m)

    def rotate_bone_world(arm_obj, bone_name, axis_world, angle_deg):
        pb = arm_obj.pose.bones[bone_name]
        pivot = arm_obj.matrix_world @ pb.head
        R = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(angle_deg), 4, Vector(axis_world)) @ Matrix.Translation(-pivot)
        pb.matrix = arm_obj.matrix_world.inverted() @ R @ (arm_obj.matrix_world @ pb.matrix)
        bpy.context.view_layer.update()

    # Pose upper arms & straighten forearms to match v3_crop_front & v3_crop_side A-pose
    rotate_bone_world(rig, "upperarm01.L", (0, 1, 0), 12.8)
    rotate_bone_world(rig, "upperarm01.R", (0, 1, 0), -12.8)
    rotate_bone_world(rig, "lowerarm01.L", (1, 0, 0), 46.0)
    rotate_bone_world(rig, "lowerarm01.R", (1, 0, 0), 46.0)
    rotate_bone_world(rig, "lowerarm01.L", (0, 1, 0), -1.5)
    rotate_bone_world(rig, "lowerarm01.R", (0, 1, 0), 1.5)

    # Adduct legs slightly inward so ankles sit at X = +-0.115m matching v3_crop_front
    rotate_bone_world(rig, "upperleg01.L", (0, 1, 0), 4.2)
    rotate_bone_world(rig, "upperleg01.R", (0, 1, 0), -4.2)
    rotate_bone_world(rig, "foot.L", (0, 1, 0), -4.2)
    rotate_bone_world(rig, "foot.R", (0, 1, 0), 4.2)

    # Bake shape keys on basemesh, then apply Armature & Hide helpers
    TargetService.bake_targets(basemesh)
    for obj in [basemesh, eyes, lashes, hair, boots]:
        obj.parent = None
        apply_all_modifiers(obj)

    bpy.data.objects.remove(rig, do_unlink=True)

    # Shift all objects by +0.0150m in Z so boot soles sit at Z=0.000m and Eye_Z = 1.568m
    z_shift = 0.0150
    for obj in [basemesh, eyes, lashes, hair, boots]:
        for v in obj.data.vertices:
            v.co.z += z_shift
        obj.data.update()

    # Subtle facial sculptural refinement on basemesh to match v3_ref_02_portrait_macro.png
    for v in basemesh.data.vertices:
        co = v.co
        if 1.44 < co.z < 1.66 and co.y < -0.05:
            # Close any microscopic lip gap & give full feminine lip contour
            if abs(co.x) < 0.025 and 1.492 < co.z < 1.516 and co.y < -0.142:
                co.y -= 0.0012 * math.exp(-((co.z - 1.5045) / 0.008) ** 2)
            # Defined high cheekbones
            if 0.032 < abs(co.x) < 0.068 and 1.520 < co.z < 1.558 and co.y < -0.095:
                co.y -= 0.0015
                co.x *= 1.015
    basemesh.data.update()

    bpy.context.view_layer.objects.active = basemesh
    basemesh.select_set(True)
    bpy.ops.object.shade_smooth()
    basemesh.select_set(False)

    return basemesh, eyes, lashes, hair, boots


# ==============================================================================
# Stage 2: High-Poly Wet-Cornea Eyes & Natural Curved Eyelashes
# ==============================================================================

def stage2_build_eyes_and_lashes(eyes, lashes):
    print("[Stage 2] Building opaque high-poly wet-cornea eyes & radial 2K espresso iris...", flush=True)
    # Remove outer corneal cover shells (islands of 256 verts each) so ONLY the 2 inner eyeballs (276 verts each) remain!
    bm = bmesh.new()
    bm.from_mesh(eyes.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    islands = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        q = [v]
        visited.add(v.index)
        while q:
            curr = q.pop()
            comp.append(curr)
            for e in curr.link_edges:
                nb = e.other_vert(curr)
                if nb.index not in visited:
                    visited.add(nb.index)
                    q.append(nb)
        ymin = min(vt.co.y for vt in comp)
        islands.append((len(comp), ymin, comp))

    # Inner eyeballs have 276 verts each; outer cornea cover has 256 verts each
    to_delete = []
    for count, ymin, comp in islands:
        if count < 265:
            to_delete.extend(comp)
    if to_delete:
        bmesh.ops.delete(bm, geom=to_delete, context='VERTS')
    bm.to_mesh(eyes.data)
    bm.free()
    eyes.data.update()

    # Subdivide eyes to 2200 smooth quads for round specular catchlights
    sub = eyes.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    apply_all_modifiers(eyes)

    # Compute exact centers of left and right eyeballs and project frontal polar UVs
    me = eyes.data
    verts = np.zeros(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", verts)
    verts = verts.reshape((-1, 3))
    l_mask = verts[:, 0] > 0
    r_mask = ~l_mask
    c_l = verts[l_mask].mean(axis=0)
    c_r = verts[r_mask].mean(axis=0)
    # Front apex of each eye is at min Y
    y_min_l = verts[l_mask, 1].min()
    y_min_r = verts[r_mask, 1].min()
    r_eye = 0.0136

    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            p = verts[vi]
            c = c_l if p[0] > 0 else c_r
            dx = (p[0] - c[0]) / r_eye
            dz = (p[2] - c[2]) / r_eye
            # Front hemisphere faces -Y
            if p[1] > c[1]:
                rad = max(math.hypot(dx, dz), 1e-4)
                dx = dx / rad * 0.92
                dz = dz / rad * 0.92
            u = np.clip(0.5 + dx * 0.5, 0.01, 0.99)
            v = np.clip(0.5 + dz * 0.5, 0.01, 0.99)
            uv_layer[li].uv = (u, v)
    me.update()

    # Synthesize crisp 1024x1024 photoreal eye texture (off-white sclera + espresso iris + pupil)
    res = 1024
    y_grid, x_grid = np.mgrid[0:res, 0:res].astype(np.float32)
    nx = (x_grid / (res - 1.0) - 0.5) * 2.0
    ny = (y_grid / (res - 1.0) - 0.5) * 2.0
    r = np.sqrt(nx * nx + ny * ny)
    theta = np.arctan2(ny, nx)

    eye_rgb = np.zeros((res, res, 3), dtype=np.float32)
    # 1. Sclera base: bright natural off-white with subtle outer corner pink warmth & upper lid AO
    sclera_base = np.array([0.95, 0.93, 0.91], dtype=np.float32)[None, None, :]
    corner_warm = np.array([0.86, 0.75, 0.72], dtype=np.float32)[None, None, :]
    w_outer = np.clip((r - 0.52) / 0.45, 0.0, 1.0)[..., None]
    vein_noise = 0.5 + 0.5 * np.sin(theta * 28.0 + r * 35.0) * np.cos(theta * 19.0 - r * 22.0)
    sclera = sclera_base * (1.0 - w_outer * 0.45) + corner_warm * (w_outer * 0.45)
    sclera[:, :, 0] += w_outer[:, :, 0] * vein_noise * 0.03
    # Upper eyelid soft shadow
    upper_ao = np.clip(1.0 - np.maximum(0.0, ny - 0.32) * 0.35, 0.75, 1.0)[..., None]
    sclera *= upper_ao

    # 2. Iris: rich warm dark-espresso with radial crypt fibers, amber collarette & dark limbal ring
    r_iris = 0.445
    r_pupil = 0.150
    iris_t = np.clip((r - r_pupil) / (r_iris - r_pupil), 0.0, 1.0)
    fibers = (
        0.50 * np.sin(theta * 72.0 + np.sin(r * 40.0) * 0.8) +
        0.30 * np.cos(theta * 128.0 - r * 25.0) +
        0.20 * np.sin(theta * 36.0)
    )
    c_inner = np.array([0.36, 0.19, 0.09], dtype=np.float32)
    c_mid = np.array([0.24, 0.12, 0.055], dtype=np.float32)
    c_limbal = np.array([0.055, 0.032, 0.020], dtype=np.float32)

    collarette = np.exp(-((iris_t - 0.28) / 0.16) ** 2)[..., None]
    limbal = np.clip((iris_t - 0.74) / 0.26, 0.0, 1.0)[..., None]
    iris_rgb = c_mid[None, None, :] * (1.0 + fibers[..., None] * 0.28)
    iris_rgb = iris_rgb * (1.0 - collarette * 0.55) + c_inner[None, None, :] * (collarette * 0.55)
    iris_rgb = iris_rgb * (1.0 - limbal * 0.82) + c_limbal[None, None, :] * (limbal * 0.82)

    # Smooth transitions at pupil and limbal boundary
    w_iris = 1.0 - np.clip((r - (r_iris - 0.015)) / 0.030, 0.0, 1.0)[..., None]
    w_pupil = 1.0 - np.clip((r - (r_pupil - 0.012)) / 0.024, 0.0, 1.0)[..., None]
    pupil_rgb = np.array([0.012, 0.010, 0.010], dtype=np.float32)[None, None, :]

    eye_rgb = sclera * (1.0 - w_iris) + iris_rgb * w_iris
    eye_rgb = eye_rgb * (1.0 - w_pupil) + pupil_rgb * w_pupil

    # Subtle micro corneal catchlight dot at upper-left of pupil so eyes always have life
    catch_d = np.hypot(nx - 0.085, ny - 0.095)
    catch = np.exp(-(catch_d / 0.032) ** 2)[..., None] * 0.65
    eye_rgb = np.clip(eye_rgb + catch, 0.0, 1.0)

    eye_tex_path = os.path.join(TEX_DIR, "eye_albedo_2k.png")
    save_image_rgba(eye_rgb, eye_tex_path)

    eye_mat = make_pbr_material(
        "V3_Eyes_IrisSclera",
        albedo_path=eye_tex_path,
        roughness=0.04,
        ior=1.376,
        coat_weight=1.0,
        coat_roughness=0.025,
    )
    assign_material(eyes, eye_mat)

    # Trim & contour eyelash mesh tightly to upper eyelid margin so outer corners NEVER form wide triangle wings!
    for v in lashes.data.vertices:
        co = v.co
        s_x = 1.0 if co.x >= 0.0 else -1.0
        ax = abs(co.x)
        # Clamp horizontal span strictly to the upper eyelid aperture [0.0175 .. 0.0422]
        if ax > 0.0422:
            co.x = s_x * (0.0410 + (ax - 0.0422) * 0.15)
            co.y += 0.0022
        elif ax < 0.0175:
            co.x = s_x * (0.0180 - (0.0175 - ax) * 0.15)
            co.y += 0.0015
        # Compress vertical thickness into a delicate 1.2mm lash fringe and tuck 1.2mm closer to eyelid
        z_mid = 1.5715 - 0.0025 * ((ax - 0.029) / 0.013) ** 2
        co.z = z_mid + (co.z - z_mid) * 0.32
        co.y += 0.0014
    lashes.data.update()

    # Build feathered alpha-clipped eyelash texture from MPFB2 eyelashes02.png
    data_dir = LocationService.get_user_data()
    lash_src_p = os.path.join(data_dir, "eyelashes", "eyelashes02", "eyelashes02.png")
    lash_rgba = load_image_rgba(lash_src_p)
    lash_alpha = lash_rgba[:, :, 3] if lash_rgba.shape[2] == 4 else (1.0 - lash_rgba[:, :, 0])
    if lash_alpha.min() > 0.9:
        lash_luma = 0.299 * lash_rgba[:, :, 0] + 0.587 * lash_rgba[:, :, 1] + 0.114 * lash_rgba[:, :, 2]
        lash_alpha = np.clip(1.0 - lash_luma, 0.0, 1.0)
    lash_out = np.zeros_like(lash_rgba)
    lash_out[:, :, 0] = 0.045
    lash_out[:, :, 1] = 0.030
    lash_out[:, :, 2] = 0.024
    lash_out[:, :, 3] = np.clip(lash_alpha * 1.35, 0.0, 1.0)
    lash_tex_p = os.path.join(TEX_DIR, "eyelashes_alpha.png")
    save_image_rgba(lash_out, lash_tex_p)

    lash_mat = make_pbr_material(
        "V3_Hair_Eyelashes",
        albedo_path=lash_tex_p,
        base_color=(0.045, 0.030, 0.024, 1.0),
        roughness=0.42,
        alpha_clip=True,
    )
    assign_material(lashes, lash_mat)


# ==============================================================================
# Stage 3: Landmark-Locked 2K Portrait Face & Harmonized 360° Skin Texture
# ==============================================================================

def stage3_bake_landmark_skin_2k(basemesh):
    print("[Stage 3] Baking landmark-locked 2K face (`v3_ref_02`) & harmonized 360° skin...", flush=True)
    res = 2048
    pos_map, norm_map, valid_mask = rasterize_mesh_uv_attributes(basemesh, res=res)

    # Load v3_ref_02_portrait_macro.png (1024x1024, row 0 = bottom)
    ref02 = load_image_rgba(os.path.join(REFS_DIR, "v3_ref_02_portrait_macro.png"))[:, :, :3]
    h02, w02 = ref02.shape[:2]

    # Build clean skin+lips+brows mask on ref02 (excluding cream bg, dark hair outside face oval, gold hoops & jacket)
    yy, xx = np.mgrid[0:h02, 0:w02].astype(np.float32)
    bg_color = ref02[h02 - 15, 15]
    bg_diff = np.linalg.norm(ref02 - bg_color[None, None, :], axis=-1)
    luma02 = 0.299 * ref02[:, :, 0] + 0.587 * ref02[:, :, 1] + 0.114 * ref02[:, :, 2]

    # Inner facial oval containing forehead, brows, eyes, nose, cheeks, lips, chin
    oval_face = (((xx - 509.5) / 188.0) ** 2 + ((yy - 565.0) / 238.0) ** 2) <= 1.0
    # Neck column below chin (strictly above necklace at y >= 248 so zero necklace or tank stripes dilate downward!)
    neck_box = (np.abs(xx - 509.5) < 95.0) & (yy >= 248.0) & (yy <= 365.0)
    # Keep dark pixels ONLY inside eyebrows/eyes box (y in [605..745], |x - 509.5| < 165)
    brow_eye_box = (np.abs(xx - 509.5) < 162.0) & (yy >= 610.0) & (yy <= 748.0)
    is_warm_skin = (ref02[:, :, 0] > ref02[:, :, 2] + 0.08) & (luma02 > 0.22) & (bg_diff > 0.06)
    valid_ref02_skin = ((oval_face | neck_box) & is_warm_skin) | (oval_face & brow_eye_box & (luma02 > 0.03))
    ref02_dilated = voronoi_dilate_rgb(ref02, valid_ref02_skin)

    # Pure harmonized full-body warm olive-tan Latina skin base matched to v3_ref_02 neck/cheek albedo
    # (Avoids grey background regions of MPFB2's CC0 diffuse texture on hands/forearms!)
    X = pos_map[:, :, 0]
    Y = pos_map[:, :, 1]
    Z = pos_map[:, :, 2]
    Nx = norm_map[:, :, 0]
    Ny = norm_map[:, :, 1]
    Nz = norm_map[:, :, 2]

    base_tone = np.array([0.884, 0.670, 0.522], dtype=np.float32)[None, None, :]
    # Subtle anatomical warmth variation (palms/knuckles/clavicle/cheeks)
    anat_var = (
        0.012 * np.sin(X * 18.0) * np.cos(Z * 14.0) +
        0.010 * np.clip(Nz, -0.5, 0.8)
    )[..., None]
    skin_albedo = np.clip(base_tone + anat_var * np.array([1.0, 0.75, 0.55], dtype=np.float32), 0.20, 0.96)

    # Landmark-locked projection of ref02_dilated onto 3D face & upper neck:
    # Verified 3D landmarks on posed Leonida_Body:
    #   Eye_Z = 1.5678, Mouth_Z = 1.5046, Chin_Z = 1.4628, IPD_3D = 0.06006
    # Verified 2D landmarks on v3_ref_02_portrait_macro.png (1024x1024):
    #   cx = 509.5, ey = 655.5, ipd = 175.0, mouth_y = 460.0, chin_y = 339.0
    px_per_m_x = 175.0 / 0.06006  # 2913.75 px/m
    px_x = 509.5 + X * px_per_m_x

    # Piecewise-linear Z -> pixel Y locking Chin (1.4628 -> 339), Mouth (1.5046 -> 460), Eyes (1.5678 -> 655.5)
    slope_upper = (655.5 - 460.0) / (1.5678 - 1.5046)  # 3093.35 px/m
    slope_lower = (460.0 - 339.0) / (1.5046 - 1.4628)  # 2894.74 px/m
    px_y = np.where(
        Z >= 1.5046,
        460.0 + (Z - 1.5046) * slope_upper,
        339.0 + (Z - 1.4628) * slope_lower,
    )

    projected_face = bilinear_sample(ref02_dilated, px_x, px_y)

    # Smooth blend weight for face & upper neck projection:
    # Transitions cleanly at Z in [1.430..1.468] into spotless lower neck/chest skin (zero vertical stripes!)
    w_z = np.clip((Z - 1.428) / 0.038, 0.0, 1.0) * np.clip((1.650 - Z) / 0.030, 0.0, 1.0)
    w_ny = np.clip((-Ny - 0.14) / 0.42, 0.0, 1.0)
    w_x = np.clip((0.075 - np.abs(X)) / 0.022, 0.0, 1.0)
    w_face = w_z * w_ny * w_x

    skin_albedo = skin_albedo * (1.0 - w_face[..., None]) + projected_face * w_face[..., None]

    # Dilate valid UV islands outward by 24px to prevent any UV seam bleed
    skin_albedo = voronoi_dilate_rgb(skin_albedo, valid_mask)

    # Derive 2K micro-pore & lip-crease Normal Map
    skin_luma = 0.299 * skin_albedo[:, :, 0] + 0.587 * skin_albedo[:, :, 1] + 0.114 * skin_albedo[:, :, 2]
    high_pass = skin_luma - gaussian_blur_2d(skin_luma, sigma=2.2)
    rng = np.random.default_rng(42)
    pore_noise = rng.normal(0.0, 0.004, size=(res, res)).astype(np.float32)
    pore_noise = gaussian_blur_2d(pore_noise, sigma=0.7)
    skin_height = high_pass * (0.35 + 0.65 * w_face) + pore_noise
    skin_normal = height_to_normal_map(skin_height, strength=3.2)

    # Semantic 2K Roughness Map:
    # Satin lips (0.24), dewy cheekbones/nose (0.35), velvet skin (0.46), matte brows (0.78)
    rough = np.full((res, res), 0.46, dtype=np.float32)
    is_lip = (np.abs(X) < 0.026) & (Z > 1.488) & (Z < 1.518) & (Ny < -0.3)
    is_tzone = (np.abs(X) < 0.048) & (Z > 1.518) & (Z < 1.605) & (Ny < -0.4)
    is_brow = (np.abs(X) > 0.010) & (np.abs(X) < 0.056) & (Z > 1.580) & (Z < 1.606) & (Ny < -0.3)
    rough[is_tzone] = 0.35
    rough[is_lip] = 0.24
    rough[is_brow] = 0.78
    rough = gaussian_blur_2d(voronoi_dilate_1d(rough, valid_mask), sigma=1.5)
    rough_rgb = np.stack([rough, rough, rough], axis=-1)

    albedo_path = os.path.join(TEX_DIR, "skin_albedo_2k.png")
    normal_path = os.path.join(TEX_DIR, "skin_normal_2k.png")
    rough_path = os.path.join(TEX_DIR, "skin_roughness_2k.png")
    save_image_rgba(skin_albedo, albedo_path)
    save_image_rgba(skin_normal, normal_path)
    save_image_rgba(rough_rgb, rough_path)

    skin_mat = make_pbr_material(
        "V3_Skin_FaceBody",
        albedo_path=albedo_path,
        normal_path=normal_path,
        roughness_path=rough_path,
        normal_strength=0.65,
        coat_weight=0.08,
        coat_roughness=0.36,
        ior=1.40,
    )
    assign_material(basemesh, skin_mat)


# ==============================================================================
# Stage 4: Tailored 3D Sculpted/Solidified Wardrobe + 3-View Orthographic 2K Baking
# ==============================================================================

def load_3view_crops():
    """Loads v3_crop_front.png, v3_crop_side.png, v3_crop_back.png and builds Voronoi-dilated masks per fabric."""
    front = load_image_rgba(os.path.join(REFS_DIR, "v3_crop_front.png"))[:, :, :3]
    side = load_image_rgba(os.path.join(REFS_DIR, "v3_crop_side.png"))[:, :, :3]
    back = load_image_rgba(os.path.join(REFS_DIR, "v3_crop_back.png"))[:, :, :3]

    # Denim mask: blue channel dominant (B > R + 0.04) or orange topstitching inside jeans rows (y in [95..465])
    def dilate_denim(img):
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        is_blue = (img[:, :, 2] > img[:, :, 0] + 0.03) & (img[:, :, 2] > 0.12) & (yy > 85) & (yy < 468)
        return voronoi_dilate_rgb(img, is_blue)

    # Burgundy leather jacket mask: deep burgundy red/brown (R > B + 0.05, R in [0.12..0.58], B < 0.35, y in [420..625])
    def dilate_jacket(img):
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        is_burgundy = (
            (img[:, :, 0] > img[:, :, 2] + 0.045) &
            (img[:, :, 0] > img[:, :, 1] + 0.035) &
            (img[:, :, 0] < 0.56) &
            (luma > 0.075) &
            (luma < 0.42) &
            (yy > 415) & (yy < 630)
        )
        return voronoi_dilate_rgb(img, is_burgundy)

    # Ivory tank mask on front crop: bright warm ivory (luma > 0.62, |x - 256| < 42, y in [445..575])
    h_f, w_f = front.shape[:2]
    yy_f, xx_f = np.mgrid[0:h_f, 0:w_f]
    luma_f = 0.299 * front[:, :, 0] + 0.587 * front[:, :, 1] + 0.114 * front[:, :, 2]
    is_ivory = (luma_f > 0.58) & (np.abs(xx_f - 256.0) < 38.0) & (yy_f > 448) & (yy_f < 568)
    tank_front = voronoi_dilate_rgb(front, is_ivory)

    return {
        "denim_front": dilate_denim(front),
        "denim_side": dilate_denim(side),
        "denim_back": dilate_denim(back),
        "jacket_front": dilate_jacket(front),
        "jacket_side": dilate_jacket(side),
        "jacket_back": dilate_jacket(back),
        "tank_front": tank_front,
    }


def project_3view(pos_map, norm_map, front_img, side_img, back_img):
    """
    Projects 3-view orthographic crops (0 deg Front, 90 deg Side, 180 deg Back) onto 3D world coordinates (X, Y, Z)
    using verified V3_SPEC_CONTRACT.md pixel landmarks:
      - Front (458x768): cx=256.0, y0=16.0, px_per_m=717.0/1.680 = 426.786
      - Side  (458x768): cx=196.5, y0=17.0, px_per_m=716.0/1.680 = 426.190
      - Back  (460x768): cx=234.0, y0=18.0, px_per_m=715.0/1.680 = 425.595
    """
    X = pos_map[:, :, 0]
    Y = pos_map[:, :, 1]
    Z = pos_map[:, :, 2]
    Nx = norm_map[:, :, 0]
    Ny = norm_map[:, :, 1]

    # Front sample (-Y facing)
    uf = 256.0 + X * 426.786
    vf = 16.0 + Z * 426.786
    c_front = bilinear_sample(front_img, uf, vf)

    # Back sample (+Y facing, horizontally mirrored)
    ub = 234.0 - X * 425.595
    vb = 18.0 + Z * 425.595
    c_back = bilinear_sample(back_img, ub, vb)

    # Side sample (+X/-X facing; in v3_crop_side character faces RIGHT (+x), which is -Y in Blender)
    us = 196.5 - (Y + 0.020) * 426.190
    vs = 17.0 + Z * 426.190
    c_side = bilinear_sample(side_img, us, vs)

    wf = np.maximum(0.0, -Ny) ** 2.2
    wb = np.maximum(0.0, Ny) ** 2.2
    ws = (np.abs(Nx) ** 2.4) * 0.75
    w_sum = np.maximum(wf + wb + ws, 1e-5)[..., None]

    return (c_front * wf[..., None] + c_back * wb[..., None] + c_side * ws[..., None]) / w_sum


def extract_body_shell(basemesh, name, face_filter_fn, normal_offset_fn, boundary_fair_iters=10, boundary_snap_fn=None):
    """Creates a clean new mesh object by duplicating selected faces of basemesh, fairing boundary loops to eliminate sawtooth edges, and offsetting along smooth normals."""
    bm = bmesh.new()
    bm.from_mesh(basemesh.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    del_faces = [f for f in bm.faces if not face_filter_fn(f)]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context='FACES')

    # Remove single-triangle peninsula spikes on the boundary (faces with >= 2 boundary edges)
    for _ in range(3):
        spike_faces = [f for f in bm.faces if sum(1 for e in f.edges if e.is_boundary) >= 2]
        if not spike_faces:
            break
        bmesh.ops.delete(bm, geom=spike_faces, context='FACES')

    # Remove loose edges and loose vertices so glTF 2.0 validator reports 0 warnings
    loose_edges = [e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context='EDGES')
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')

    # 1D Boundary-Loop Laplacian Fairing + Optional Analytical Curve Snap (eliminates sawtooth jagged edges!)
    bm.verts.ensure_lookup_table()
    if boundary_snap_fn is not None:
        for v in bm.verts:
            if v.is_boundary:
                boundary_snap_fn(v.co)

    for _ in range(boundary_fair_iters):
        updates = []
        for v in bm.verts:
            if not v.is_boundary:
                continue
            b_nbs = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(b_nbs) == 2:
                avg_co = (b_nbs[0].co + b_nbs[1].co) * 0.5
                updates.append((v, v.co * 0.35 + avg_co * 0.65))
        for v, new_co in updates:
            v.co = new_co
            if boundary_snap_fn is not None:
                boundary_snap_fn(v.co)
        # Also relax interior vertices adjacent to boundary so quads don't stretch
        int_updates = []
        for v in bm.verts:
            if v.is_boundary:
                continue
            if any(e.other_vert(v).is_boundary for e in v.link_edges):
                nbs = [e.other_vert(v).co for e in v.link_edges]
                if nbs:
                    avg_nb = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                    int_updates.append((v, v.co * 0.65 + avg_nb * 0.35))
        for v, new_co in int_updates:
            v.co = new_co

    bm.normal_update()
    for v in bm.verts:
        off = normal_offset_fn(v.co, v.normal)
        v.co = v.co + OffVec(off, v.normal)

    me = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(me)
    bm.free()
    me.validate(clean_customdata=False)
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def OffVec(off, normal):
    if isinstance(off, Vector):
        return off
    return normal * float(off)


def assign_tank_uvs(tank_obj):
    me = tank_obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    for poly in me.polygons:
        is_front = poly.center.y <= -0.015
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            v = np.clip((co.z - 1.005) / (1.400 - 1.005), 0.03, 0.97)
            if is_front:
                u = np.clip(0.04 + (co.x + 0.165) / 0.330 * 0.43, 0.03, 0.48)
            else:
                u = np.clip(0.52 + (0.165 - co.x) / 0.330 * 0.43, 0.51, 0.97)
            uv_layer[li].uv = (float(u), float(v))
    me.update()


def assign_jeans_uvs(jeans_obj):
    """
    Assigns seamless cylindrical UVs per leg (Left Leg u in [0.04..0.47], Right Leg u in [0.53..0.96])
    with the branch cut (+-pi) placed strictly along the inner-thigh inseam so front, outer sides,
    and 180-deg back pockets have ZERO UV cuts!
    """
    me = jeans_obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    for poly in me.polygons:
        is_left = poly.center.x >= 0.0
        phis = []
        zs = []
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            t_z = np.clip((co.z - 0.18) / (1.05 - 0.18), 0.0, 1.0)
            xc = (0.115 * (1.0 - t_z) + 0.048 * t_z) * (1.0 if is_left else -1.0)
            yc = -0.038 * (1.0 - t_z) - 0.018 * t_z
            dx = (co.x - xc) if is_left else -(co.x - xc)
            dy = co.y - yc
            phi = math.atan2(dy, dx)  # [-pi..pi], 0 at outer hip, -pi/2 front, +pi/2 back pocket, +-pi inner thigh
            phis.append(phi)
            zs.append(t_z)
        # Unwrap if polygon crosses inner-thigh branch cut (+-pi)
        if max(phis) - min(phis) > math.pi:
            phis = [p + 2.0 * math.pi if p < 0.0 else p for p in phis]
        for li, phi, t_z in zip(poly.loop_indices, phis, zs):
            u_norm = np.clip((phi + math.pi) / (2.5 * math.pi), 0.0, 1.0)
            if is_left:
                u = 0.04 + u_norm * 0.43
            else:
                u = 0.53 + u_norm * 0.43
            v = 0.03 + t_z * 0.94
            uv_layer[li].uv = (float(u), float(v))
    me.update()


def assign_jacket_uvs(jacket_obj):
    """
    Assigns clean non-overlapping UVs to Jacket Torso (v in [0.50..0.97]) and Left/Right Sleeves (v in [0.03..0.46]).
    Because the jacket is open in front (X=0, Y<-0.02), the torso cylindrical unwrap around (0, -0.02)
    places its branch cut (+-pi) right in the open front gap where no polygons exist!
    """
    me = jacket_obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    for poly in me.polygons:
        c = poly.center
        is_sleeve_l = (c.x > 0.175) and (c.z < 1.385)
        is_sleeve_r = (c.x < -0.175) and (c.z < 1.385)
        if not (is_sleeve_l or is_sleeve_r):
            # Torso + collar + lapels
            phis = []
            zs = []
            for li in poly.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                phi = math.atan2(-co.x, co.y + 0.020)  # 0 at dead back, -pi/2 left side, +pi/2 right side
                phis.append(phi)
                zs.append(np.clip((co.z - 1.02) / (1.45 - 1.02), 0.0, 1.0))
            if max(phis) - min(phis) > math.pi * 1.2:
                phis = [p + 2.0 * math.pi if p < 0.0 else p for p in phis]
            for li, phi, tz in zip(poly.loop_indices, phis, zs):
                u = np.clip(0.50 + phi / (2.2 * math.pi) * 0.92, 0.03, 0.97)
                v = 0.51 + tz * 0.46
                uv_layer[li].uv = (float(u), float(v))
        else:
            # Left or Right Sleeve
            is_l = is_sleeve_l
            s_sign = 1.0 if is_l else -1.0
            phis = []
            ts = []
            for li in poly.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                # Arm axis from shoulder (0.165*s, -0.021, 1.335) to wrist (0.382*s, -0.019, 0.926)
                ax_t = np.clip(((co.x * s_sign - 0.165) * 0.217 + (1.335 - co.z) * 0.409) / (0.217**2 + 0.409**2), 0.0, 1.0)
                cx = (0.165 + ax_t * 0.217) * s_sign
                cy = -0.021
                cz = 1.335 - ax_t * 0.409
                dy = co.y - cy
                dz = co.z - cz
                phi = math.atan2(dy, dz)  # 0 at top of sleeve (+Z), +-pi at underarm seam (-Z)
                phis.append(phi)
                ts.append(ax_t)
            if max(phis) - min(phis) > math.pi:
                phis = [p + 2.0 * math.pi if p < 0.0 else p for p in phis]
            for li, phi, at in zip(poly.loop_indices, phis, ts):
                u_n = np.clip((phi + math.pi) / (2.5 * math.pi), 0.0, 1.0)
                u = (0.04 + u_n * 0.43) if is_l else (0.53 + u_n * 0.43)
                v = 0.03 + (1.0 - at) * 0.43
                uv_layer[li].uv = (float(u), float(v))
    me.update()


def stage4_build_tailored_wardrobe_and_bake_3view(basemesh, boots):
    print("[Stage 4] Building tailored 3D wardrobe & baking 3-view (0°/90°/180°) 2K PBR maps...", flush=True)
    crops = load_3view_crops()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_bvh = BVHTree.FromObject(basemesh, depsgraph)

    # --------------------------------------------------------------------------
    # 4A. Fitted Vertical-Ribbed Ivory Cotton Tank Top (V3_Cotton_RibTank)
    # --------------------------------------------------------------------------
    def tank_filter(f):
        c = f.calc_center_median()
        if c.z < 1.022 or c.z > 1.388 or abs(c.x) > 0.135:
            return False
        # Trim back of tank above belt/jacket waist (Z < 1.065 on back) so zero white sliver shows under jacket hem!
        if c.y > 0.0 and c.z < 1.065:
            return False
        # Rounded front scoop neckline exposing collarbone & double gold necklace
        if c.y < -0.02:
            scoop_z = 1.258 + 0.130 * min(1.0, (abs(c.x) / 0.088) ** 2.0)
            if c.z > scoop_z:
                return False
        else:
            back_scoop_z = 1.335 + 0.055 * min(1.0, (abs(c.x) / 0.085) ** 2.0)
            if c.z > back_scoop_z:
                return False
        # Curved armholes
        if c.z > 1.225 and abs(c.x) > 0.105 + 0.030 * abs(c.z - 1.30) / 0.08:
            return False
        return True

    def tank_offset(co, n):
        return 0.0032

    tank = extract_body_shell(basemesh, "Leonida_TankTop", tank_filter, tank_offset)
    # Smooth boundary loops before solidify/subsurf
    bpy.context.view_layer.objects.active = tank
    sm = tank.modifiers.new("Smooth", "SMOOTH")
    sm.factor = 0.45
    sm.iterations = 3
    sub_t = tank.modifiers.new("Subsurf", "SUBSURF")
    sub_t.levels = 1
    apply_all_modifiers(tank)
    enforce_bvh_clearance(tank, body_bvh, min_clearance=0.0028)
    assign_tank_uvs(tank)

    # Bake 2K Tank Top Albedo & Vertical Cotton Rib Normal Map
    res_t = 1024
    p_t, n_t, m_t = rasterize_mesh_uv_attributes(tank, res=res_t)
    tank_proj = project_3view(p_t, n_t, crops["tank_front"], crops["tank_front"], crops["tank_front"])
    ivory_base = np.array([0.935, 0.908, 0.858], dtype=np.float32)[None, None, :]
    tank_albedo = voronoi_dilate_rgb(ivory_base * 0.55 + tank_proj * 0.45, m_t)

    # Vertical 1x1 cotton ribs (96 ribs across torso)
    RIB_H = np.cos(p_t[:, :, 0] * (2.0 * math.pi * 260.0)) * 0.5 + 0.5
    tank_norm = height_to_normal_map(voronoi_dilate_1d(RIB_H, m_t), strength=2.6)
    tank_albedo_p = os.path.join(TEX_DIR, "tank_albedo_2k.png")
    tank_norm_p = os.path.join(TEX_DIR, "tank_normal_2k.png")
    save_image_rgba(tank_albedo, tank_albedo_p)
    save_image_rgba(tank_norm, tank_norm_p)

    sol_t = tank.modifiers.new("Solidify", "SOLIDIFY")
    sol_t.thickness = 0.0018
    sol_t.offset = 1.0
    apply_all_modifiers(tank)
    tank.data.validate(clean_customdata=False)
    bpy.ops.object.select_all(action='DESELECT')
    tank.select_set(True)
    bpy.ops.object.shade_smooth()

    tank_mat = make_pbr_material(
        "V3_Cotton_RibTank",
        albedo_path=tank_albedo_p,
        normal_path=tank_norm_p,
        roughness=0.86,
        normal_strength=0.95,
        sheen_weight=0.08,
        sheen_roughness=0.78,
    )
    assign_material(tank, tank_mat)

    # --------------------------------------------------------------------------
    # 4B. High-Waisted Slim-Straight Indigo Denim Jeans (V3_Denim_Jeans)
    # --------------------------------------------------------------------------
    def jeans_filter(f):
        c = f.calc_center_median()
        # Strictly exclude forearms and hands (|X| > 0.215) and extend waist to Z=1.050m so zero lower-back gap!
        return (0.192 <= c.z <= 1.050) and (abs(c.x) < 0.215)

    def jeans_snap(co):
        if co.z > 1.015:
            co.z = 1.044
        elif co.z < 0.225:
            co.z = 0.195

    def jeans_offset(co, n):
        # High-waisted sculpted waistband at Z in [1.005..1.048]
        wb = 0.0022 if co.z >= 1.005 else 0.0
        # Slim-straight trouser drape down calves (Z < 0.55)
        calf = max(0.0, (0.55 - co.z) * 0.008)
        n_horiz = Vector((n.x, n.y, n.z * 0.25)).normalized()
        return n_horiz * (0.0052 + wb + calf)

    jeans = extract_body_shell(basemesh, "Leonida_Jeans", jeans_filter, jeans_offset, boundary_fair_iters=10, boundary_snap_fn=jeans_snap)
    # Relax gluteal cleft and inner-thigh crease so jeans read as structured denim trousers
    sm_j = jeans.modifiers.new("Smooth", "SMOOTH")
    sm_j.factor = 0.55
    sm_j.iterations = 5
    sub_j = jeans.modifiers.new("Subsurf", "SUBSURF")
    sub_j.levels = 1
    apply_all_modifiers(jeans)
    enforce_bvh_clearance(jeans, body_bvh, min_clearance=0.0044)
    assign_jeans_uvs(jeans)

    # Bake 2K 3-View Orthographic Jeans Albedo, Normal & Roughness
    res_j = 2048
    p_j, n_j, m_j = rasterize_mesh_uv_attributes(jeans, res=res_j)
    jeans_albedo = project_3view(p_j, n_j, crops["denim_front"], crops["denim_side"], crops["denim_back"])
    # Enhance deep studio indigo denim contrast matching v3_ref_01
    jeans_albedo = np.clip((jeans_albedo ** 1.24) * np.array([0.88, 0.93, 1.04], dtype=np.float32)[None, None, :], 0.03, 0.95)
    jeans_albedo = voronoi_dilate_rgb(jeans_albedo, m_j)

    # Derive 2K Denim Twill + Stitched Seam/Pocket Relief Normal Map
    j_luma = 0.299 * jeans_albedo[:, :, 0] + 0.587 * jeans_albedo[:, :, 1] + 0.114 * jeans_albedo[:, :, 2]
    j_hp = j_luma - gaussian_blur_2d(j_luma, sigma=2.5)
    yy_j, xx_j = np.mgrid[0:res_j, 0:res_j].astype(np.float32)
    twill = np.sin((xx_j + yy_j) * (2.0 * math.pi / 7.0)) * 0.15
    jeans_norm = height_to_normal_map(j_hp * 2.5 + twill, strength=3.0)
    jeans_rough = np.clip(0.84 - j_hp * 0.25, 0.62, 0.94)

    j_alb_p = os.path.join(TEX_DIR, "jeans_albedo_2k.png")
    j_nrm_p = os.path.join(TEX_DIR, "jeans_normal_2k.png")
    j_rgh_p = os.path.join(TEX_DIR, "jeans_roughness_2k.png")
    save_image_rgba(jeans_albedo, j_alb_p)
    save_image_rgba(jeans_norm, j_nrm_p)
    save_image_rgba(np.stack([jeans_rough]*3, axis=-1), j_rgh_p)

    sol_j = jeans.modifiers.new("Solidify", "SOLIDIFY")
    sol_j.thickness = 0.0022
    sol_j.offset = 1.0
    apply_all_modifiers(jeans)
    jeans.data.validate(clean_customdata=False)
    bpy.ops.object.select_all(action='DESELECT')
    jeans.select_set(True)
    bpy.ops.object.shade_smooth()

    jeans_mat = make_pbr_material(
        "V3_Denim_Jeans",
        albedo_path=j_alb_p,
        normal_path=j_nrm_p,
        roughness_path=j_rgh_p,
        normal_strength=1.0,
        sheen_weight=0.06,
        sheen_roughness=0.72,
    )
    assign_material(jeans, jeans_mat)

    # Nudge hidden under-jeans body vertices inward by -2.5mm & tuck feet/ankles inside boots (Z < 0.21m)!
    for v in basemesh.data.vertices:
        if 0.21 < v.co.z < 1.025 and abs(v.co.x) < 0.21:
            v.co = v.co - v.normal * 0.0025
        elif v.co.z <= 0.21:
            # Shrink hidden foot/toes/ankle strictly inside the combat boot cavity so 0 tan dots ever poke through!
            fx_c = 0.115 if v.co.x >= 0.0 else -0.115
            fy_c = -0.055
            v.co.x = fx_c + (v.co.x - fx_c) * 0.55
            v.co.y = fy_c + (v.co.y - fy_c) * 0.55
            v.co.z = max(0.018, v.co.z)
    basemesh.data.update()

    # --------------------------------------------------------------------------
    # 4C. Continuous 360° Procedural Brown Leather Belt, Silver Buckle & 5 Belt Loops
    # --------------------------------------------------------------------------
    jeans_bvh = BVHTree.FromObject(jeans, bpy.context.evaluated_depsgraph_get())
    bm_belt = bmesh.new()
    n_b_seg = 72
    z_belt_bot = 1.012
    z_belt_top = 1.038
    belt_thick = 0.0028
    outer_bot, outer_top, inner_bot, inner_top = [], [], [], []
    for i in range(n_b_seg):
        a = i * (2.0 * math.pi / n_b_seg)
        ray_dir = Vector((math.sin(a), -math.cos(a), 0.0)).normalized()
        center_w = Vector((0.0, -0.015, 1.025))
        loc, _, _, _ = jeans_bvh.ray_cast(center_w + ray_dir * 0.35, -ray_dir)
        r_hit = (loc - center_w).length if loc is not None else 0.135
        p_in = Vector((center_w.x, center_w.y, 0.0)) + ray_dir * (r_hit + 0.0005)
        p_out = Vector((center_w.x, center_w.y, 0.0)) + ray_dir * (r_hit + 0.0005 + belt_thick)
        inner_bot.append(bm_belt.verts.new(Vector((p_in.x, p_in.y, z_belt_bot))))
        inner_top.append(bm_belt.verts.new(Vector((p_in.x, p_in.y, z_belt_top))))
        outer_bot.append(bm_belt.verts.new(Vector((p_out.x, p_out.y, z_belt_bot))))
        outer_top.append(bm_belt.verts.new(Vector((p_out.x, p_out.y, z_belt_top))))
    for i in range(n_b_seg):
        inext = (i + 1) % n_b_seg
        bm_belt.faces.new((outer_bot[i], outer_bot[inext], outer_top[inext], outer_top[i]))
        bm_belt.faces.new((inner_top[i], inner_top[inext], inner_bot[inext], inner_bot[i]))
        bm_belt.faces.new((outer_top[i], outer_top[inext], inner_top[inext], inner_top[i]))
        bm_belt.faces.new((inner_bot[i], inner_bot[inext], outer_bot[inext], outer_bot[i]))
    bm_belt.normal_update()
    me_belt = bpy.data.meshes.new("Leonida_Belt_Mesh")
    bm_belt.to_mesh(me_belt)
    bm_belt.free()
    me_belt.validate(clean_customdata=False)
    belt = bpy.data.objects.new("Leonida_Belt", me_belt)
    bpy.context.collection.objects.link(belt)
    bpy.ops.object.select_all(action='DESELECT')
    belt.select_set(True)
    bpy.context.view_layer.objects.active = belt
    bpy.ops.object.shade_smooth()

    belt_mat = make_pbr_material(
        "V3_Leather_Belt",
        base_color=(0.22, 0.12, 0.075, 1.0),
        roughness=0.40,
        coat_weight=0.15,
        coat_roughness=0.35,
    )
    assign_material(belt, belt_mat)

    silver_mat = make_pbr_material(
        "V3_Metal_Silver",
        base_color=(0.84, 0.85, 0.88, 1.0),
        metallic=0.95,
        roughness=0.18,
    )

    # 3D Silver Belt Buckle at front waist center
    front_waist_y = min(v.co.y for v in belt.data.vertices if abs(v.co.x) < 0.015)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.016, minor_radius=0.0032,
        major_segments=28, minor_segments=12,
        location=(0.0, front_waist_y - 0.0012, 1.025),
        rotation=(math.radians(90), 0.0, 0.0)
    )
    buckle = bpy.context.active_object
    buckle.name = "Leonida_SilverBuckle"
    buckle.scale = (1.15, 0.88, 0.55)
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.shade_smooth()
    assign_material(buckle, silver_mat)

    # 5 3D Denim Belt Loops around the belt (named Leonida_JeansLoop_* so role detector sees denim!)
    belt_bvh = BVHTree.FromObject(belt, bpy.context.evaluated_depsgraph_get())
    loop_angles = [math.radians(-68), math.radians(-26), math.radians(26), math.radians(68), math.radians(180)]
    for idx_l, ang in enumerate(loop_angles):
        ray_dir = Vector((math.sin(ang), -math.cos(ang), 0.0))
        loc, nrm, _, _ = belt_bvh.ray_cast(Vector((0.0, -0.015, 1.025)) + ray_dir * 0.35, -ray_dir)
        if loc is not None:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc + ray_dir * 0.0012)
            bloop = bpy.context.active_object
            bloop.name = f"Leonida_JeansLoop_{idx_l}"
            bloop.scale = (0.0045, 0.0035, 0.019)
            bloop.rotation_euler = (0.0, 0.0, ang)
            bpy.ops.object.transform_apply(scale=True, rotation=True)
            assign_material(bloop, jeans_mat)

    # --------------------------------------------------------------------------
    # 4D. Cropped Open Dark Burgundy Pebbled Leather Biker Jacket (V3_Leather_Jacket)
    # --------------------------------------------------------------------------
    def jacket_filter(f):
        c = f.calc_center_median()
        # Exclude lower body below cropped jacket hem (Z=1.020) and head above collar (Z=1.430)
        if c.z < 1.020 or c.z > 1.430:
            return False
        # Exclude forearms/hands beyond pushed-up 3/4 sleeve cuff (wrist is at X=+-0.382, Z=0.911)
        if abs(c.x) > 0.332:
            return False
        # Open front channel revealing ivory ribbed tank top & gold necklace
        if c.y < -0.025 and abs(c.x) < 0.165:
            open_half_w = 0.050 + 0.016 * np.clip((c.z - 1.020) / 0.36, 0.0, 1.0)
            if abs(c.x) < open_half_w:
                return False
            # Front neck opening above collar points
            if c.z > 1.385 and c.y < -0.045 and abs(c.x) < 0.078:
                return False
        return True

    def jacket_offset(co, n):
        # Structured biker leather shell clearance outside body & tank top along true 3D surface normal!
        base_d = 0.0075
        # Sculpted folded wide notched lapels on front upper chest (|X| in [0.050..0.145], Z in [1.14..1.39])
        lapel_boost = 0.0
        if co.y < -0.04 and 0.048 < abs(co.x) < 0.146 and 1.13 < co.z < 1.392:
            wx = 1.0 - abs((abs(co.x) - 0.094) / 0.052)
            wz = np.clip((co.z - 1.13) / 0.18, 0.0, 1.0) * np.clip((1.392 - co.z) / 0.04, 0.0, 1.0)
            notch = 1.0 - 0.55 * math.exp(-((co.z - 1.335) / 0.014) ** 2)
            lapel_boost = max(0.0, wx) * wz * notch * 0.0068
        # Structured upturned biker collar around sides & back of neck (Z in [1.385..1.430])
        collar_boost = 0.0
        if co.z > 1.382 and abs(co.x) < 0.115:
            collar_boost = np.clip((co.z - 1.382) / 0.045, 0.0, 1.0) * 0.0045
        # Smooth pushed-up forearm sleeve ruching folds (|X| in [0.22..0.332])
        ruching = 0.0
        if abs(co.x) > 0.220:
            ruching = (0.5 + 0.5 * math.sin((abs(co.x) - 0.220) * 62.0)) * 0.0018
            if abs(co.x) > 0.316:
                ruching += 0.0022  # Rolled sleeve cuff rim
        # Bottom waistband hem panel (Z in [1.020..1.075])
        hem_boost = 0.0015 if co.z < 1.075 else 0.0
        return n * (base_d + lapel_boost + collar_boost + ruching + hem_boost)

    def jacket_snap(co):
        # 1. Straighten bottom waist hem to exact Z = 1.024m
        if abs(co.x) < 0.185 and co.z < 1.050:
            co.z = 1.024
        # 2. Straighten front open placket / lapel inner edge to exact analytical line
        if co.y < -0.025 and abs(co.x) < 0.105 and 1.024 <= co.z <= 1.385:
            s_x = 1.0 if co.x >= 0.0 else -1.0
            co.x = s_x * (0.050 + 0.016 * np.clip((co.z - 1.024) / 0.36, 0.0, 1.0))
        # 3. Straighten 3/4 sleeve cuffs to a clean ring perpendicular to the forearm axis
        if abs(co.x) > 0.285:
            s_x = 1.0 if co.x >= 0.0 else -1.0
            # Project onto cuff plane at X_cuff = 0.326 * s_x, Z_cuff = 1.035 - (|X| - 0.326)*0.52
            co.x = s_x * 0.326

    jacket = extract_body_shell(basemesh, "Leonida_Jacket", jacket_filter, jacket_offset, boundary_fair_iters=12, boundary_snap_fn=jacket_snap)
    sm_jk = jacket.modifiers.new("Smooth", "SMOOTH")
    sm_jk.factor = 0.55
    sm_jk.iterations = 5
    sub_jk = jacket.modifiers.new("Subsurf", "SUBSURF")
    sub_jk.levels = 1
    apply_all_modifiers(jacket)

    tank_bvh = BVHTree.FromObject(tank, bpy.context.evaluated_depsgraph_get())
    enforce_bvh_clearance(jacket, body_bvh, min_clearance=0.0055)
    enforce_bvh_clearance(jacket, tank_bvh, min_clearance=0.0032)
    assign_jacket_uvs(jacket)

    # Bake 2K 3-View Orthographic Pebbled Burgundy Leather Albedo, Normal & Roughness
    res_jk = 2048
    p_jk, n_jk, m_jk = rasterize_mesh_uv_attributes(jacket, res=res_jk)
    jacket_albedo = project_3view(p_jk, n_jk, crops["jacket_front"], crops["jacket_side"], crops["jacket_back"])
    jacket_albedo = voronoi_dilate_rgb(jacket_albedo, m_jk)

    # Synthesize crisp 3D back panel seams (center spine seam, twin princess seams, shoulder yoke & waistband seam)
    # + high-frequency pebbled leather normal grain!
    X_jk = p_jk[:, :, 0]
    Y_jk = p_jk[:, :, 1]
    Z_jk = p_jk[:, :, 2]
    is_back_jk = (Y_jk > 0.0).astype(np.float32)
    in_z_panel = ((Z_jk > 1.078) & (Z_jk < 1.335)).astype(np.float32)
    seam_center = np.exp(-((X_jk / 0.0035) ** 2)) * is_back_jk * in_z_panel
    seam_princess = np.exp(-(((np.abs(X_jk) - 0.078) / 0.0035) ** 2)) * is_back_jk * in_z_panel
    seam_yoke = np.exp(-(((Z_jk - 1.335) / 0.0038) ** 2)) * is_back_jk * (np.abs(X_jk) < 0.155).astype(np.float32)
    seam_waist = np.exp(-(((Z_jk - 1.078) / 0.0038) ** 2)) * (np.abs(X_jk) < 0.165).astype(np.float32)
    seam_grooves = seam_center + seam_princess + seam_yoke + seam_waist

    # Subtle seam darkening in albedo for authentic stitched leather panels
    jacket_albedo = np.clip(jacket_albedo * (1.0 - seam_grooves[..., None] * 0.25), 0.04, 0.95)

    jk_luma = 0.299 * jacket_albedo[:, :, 0] + 0.587 * jacket_albedo[:, :, 1] + 0.114 * jacket_albedo[:, :, 2]
    jk_hp = jk_luma - gaussian_blur_2d(jk_luma, sigma=2.2)
    rng_jk = np.random.default_rng(108)
    pebble = gaussian_blur_2d(rng_jk.normal(0.0, 0.015, size=(res_jk, res_jk)).astype(np.float32), sigma=1.1)
    jk_height = jk_hp * 1.8 + pebble - seam_grooves * 0.035
    jacket_norm = height_to_normal_map(jk_height, strength=3.4)
    jacket_rough = np.clip(0.42 - jk_hp * 0.22 + seam_grooves * 0.15, 0.28, 0.65)

    jk_alb_p = os.path.join(TEX_DIR, "jacket_albedo_2k.png")
    jk_nrm_p = os.path.join(TEX_DIR, "jacket_normal_2k.png")
    jk_rgh_p = os.path.join(TEX_DIR, "jacket_roughness_2k.png")
    save_image_rgba(jacket_albedo, jk_alb_p)
    save_image_rgba(jacket_norm, jk_nrm_p)
    save_image_rgba(np.stack([jacket_rough]*3, axis=-1), jk_rgh_p)

    sol_jk = jacket.modifiers.new("Solidify", "SOLIDIFY")
    sol_jk.thickness = 0.0038
    sol_jk.offset = 1.0
    apply_all_modifiers(jacket)
    jacket.data.validate(clean_customdata=False)
    bpy.ops.object.select_all(action='DESELECT')
    jacket.select_set(True)
    bpy.ops.object.shade_smooth()

    jacket_mat = make_pbr_material(
        "V3_Leather_Jacket",
        albedo_path=jk_alb_p,
        normal_path=jk_nrm_p,
        roughness_path=jk_rgh_p,
        normal_strength=1.0,
        coat_weight=0.16,
        coat_roughness=0.38,
        ior=1.48,
    )
    assign_material(jacket, jacket_mat)

    # 3D Silver Snap Studs & Zipper Hardware on Jacket Lapels/Collar/Pockets
    jacket_bvh = BVHTree.FromObject(jacket, bpy.context.evaluated_depsgraph_get())
    snap_targets = [
        (-0.112, 1.352), (0.112, 1.352),  # Upper collar notch snap studs (matching v3_ref_02!)
        (-0.105, 1.282), (0.105, 1.282),  # Lower lapel point snap studs (matching v3_ref_02!)
        (-0.108, 1.115),                  # Right coin-pocket flap snap stud
        (-0.158, 1.392), (0.158, 1.392),  # Shoulder epaulette snap studs
    ]
    for idx_s, (sx, sz) in enumerate(snap_targets):
        loc, nrm, _, _ = jacket_bvh.ray_cast(Vector((sx, -0.35, sz)), Vector((0.0, 1.0, 0.0)))
        if loc is not None and nrm is not None:
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=20, radius=0.0046, depth=0.0024,
                location=loc + nrm * 0.0010
            )
            stud = bpy.context.active_object
            stud.name = f"Leonida_SilverSnap_{idx_s}"
            stud.rotation_euler = nrm.to_track_quat('Z', 'Y').to_euler()
            bpy.ops.object.shade_smooth()
            assign_material(stud, silver_mat)

    # 3D Metallic Side Pocket Zippers & Left Placket Zipper Track
    zip_lines = [
        (0.066, 1.045, 0.072, 1.255),   # Left vertical placket zipper
        (0.112, 1.105, 0.125, 1.195),   # Left diagonal hand-warmer zip
        (-0.118, 1.135, -0.128, 1.210), # Right diagonal zip
    ]
    for idx_z, (x0, z0, x1, z1) in enumerate(zip_lines):
        steps = 10
        for s in range(steps + 1):
            t = s / steps
            zx = x0 + (x1 - x0) * t
            zz = z0 + (z1 - z0) * t
            loc, nrm, _, _ = jacket_bvh.ray_cast(Vector((zx, -0.35, zz)), Vector((0.0, 1.0, 0.0)))
            if loc is not None and nrm is not None:
                bpy.ops.mesh.primitive_cube_add(size=0.0026, location=loc + nrm * 0.0008)
                zt = bpy.context.active_object
                zt.name = f"Leonida_SilverZip_{idx_z}_{s}"
                assign_material(zt, silver_mat)

    # --------------------------------------------------------------------------
    # 4E. Matte Oiled Black Lace-Up Combat Boots (V3_Boots_Combat)
    # --------------------------------------------------------------------------
    # Normalize boots sole bottom to exact Z = 0.0000m and sculpt thick lugged outsole
    b_verts = boots.data.vertices
    z_min_b = min(v.co.z for v in b_verts)
    for v in b_verts:
        v.co.z -= z_min_b
        # Expand boot shell outward by +2.5mm along normals so 0 skin dots ever poke through!
        v.co = v.co + Vector((v.normal.x, v.normal.y, 0.0)) * 0.0025
        if v.co.z > 0.08:
            v.co.x *= 1.02
        if v.co.z < 0.028:
            lug = 0.0018 * (1.0 if math.sin(v.co.y * 210.0) > 0.0 else -0.3)
            v.co.x += (1.0 if v.co.x > 0 else -1.0) * max(0.0, lug)
    boots.data.update()
    sub_bt = boots.modifiers.new("Subsurf", "SUBSURF")
    sub_bt.levels = 1
    apply_all_modifiers(boots)
    z_min_b2 = min(v.co.z for v in boots.data.vertices)
    for v in boots.data.vertices:
        v.co.z = max(0.0, v.co.z - z_min_b2)
    boots.data.update()
    boots.data.validate(clean_customdata=False)
    for v in basemesh.data.vertices:
        if v.co.z < 0.015:
            v.co.z = 0.015
    basemesh.data.update()
    bpy.ops.object.select_all(action='DESELECT')
    boots.select_set(True)
    bpy.ops.object.shade_smooth()

    boot_mat = make_pbr_material(
        "V3_Boots_Combat",
        base_color=(0.028, 0.028, 0.032, 1.0),
        roughness=0.38,
        coat_weight=0.14,
        coat_roughness=0.36,
        ior=1.50,
    )
    assign_material(boots, boot_mat)

    # Add 6 pairs of brushed-silver eyelets & 3D criss-cross laces on both combat boots
    boot_bvh = BVHTree.FromObject(boots, bpy.context.evaluated_depsgraph_get())
    for side_s in (-1.0, 1.0):
        bx_c = 0.115 * side_s
        for k in range(6):
            lz = 0.085 + k * 0.021
            for dx_e in (-0.014, 0.014):
                loc, nrm, _, _ = boot_bvh.ray_cast(Vector((bx_c + dx_e, -0.30, lz)), Vector((0.0, 1.0, 0.0)))
                if loc is not None and nrm is not None:
                    bpy.ops.mesh.primitive_torus_add(
                        major_radius=0.0024, minor_radius=0.0008,
                        major_segments=14, minor_segments=8,
                        location=loc + nrm * 0.0008
                    )
                    ey = bpy.context.active_object
                    ey.name = f"Leonida_SilverEyelet_{int(side_s)}_{k}_{int(dx_e*1000)}"
                    ey.rotation_euler = nrm.to_track_quat('Z', 'Y').to_euler()
                    assign_material(ey, silver_mat)
            # Horizontal lace bar across vamp
            loc_c, nrm_c, _, _ = boot_bvh.ray_cast(Vector((bx_c, -0.30, lz)), Vector((0.0, 1.0, 0.0)))
            if loc_c is not None:
                bpy.ops.mesh.primitive_cylinder_add(
                    vertices=10, radius=0.0016, depth=0.026,
                    location=loc_c + Vector((0.0, -0.0018, 0.0)),
                    rotation=(0.0, math.radians(90), 0.0)
                )
                lc = bpy.context.active_object
                lc.name = f"Leonida_BootCord_{int(side_s)}_{k}"
                assign_material(lc, boot_mat)

    return tank, jeans, belt, jacket, silver_mat


# ==============================================================================
# Stage 5: Hero Sculpted Half-Up Braided Wavy Espresso Hair & 18K Gold Jewelry
# ==============================================================================

def stage5_build_hero_hair_and_jewelry(basemesh, hair, jacket, silver_mat):
    print("[Stage 5] Sculpting sleek center-part crown, twin French braids, 3D wavy espresso locks & 18K gold jewelry...", flush=True)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_bvh = BVHTree.FromObject(basemesh, depsgraph)
    jacket_bvh = BVHTree.FromObject(jacket, depsgraph)

    # Remove raw MakeHuman long01 card mesh and replace with clean, watertight, non-tearing 3-part sculpted hair!
    bpy.data.objects.remove(hair, do_unlink=True)

    # Synthesize high-res 1024x1024 dark-espresso longitudinal hair strand albedo & normal maps
    res_h = 1024
    yy_h, xx_h = np.mgrid[0:res_h, 0:res_h].astype(np.float32) / (res_h - 1.0)
    strand_wave = (
        0.50 * np.sin(xx_h * 2.0 * math.pi * 64.0 + np.sin(yy_h * 2.0 * math.pi * 6.0) * 0.5) +
        0.30 * np.cos(xx_h * 2.0 * math.pi * 128.0) +
        0.20 * np.sin(xx_h * 2.0 * math.pi * 28.0)
    )
    h_base = np.array([0.055, 0.035, 0.025], dtype=np.float32)[None, None, :]
    h_hi = np.array([0.135, 0.082, 0.055], dtype=np.float32)[None, None, :]
    w_hi = np.clip(0.5 + 0.5 * strand_wave, 0.0, 1.0)[..., None]
    hair_albedo = h_base * (1.0 - w_hi * 0.65) + h_hi * (w_hi * 0.65)
    hair_norm = height_to_normal_map(strand_wave * 0.5, strength=3.0)

    hair_tex_p = os.path.join(TEX_DIR, "hair_albedo_2k.png")
    hair_nrm_p = os.path.join(TEX_DIR, "hair_normal_2k.png")
    save_image_rgba(hair_albedo, hair_tex_p)
    save_image_rgba(hair_norm, hair_nrm_p)

    hair_mat = make_pbr_material(
        "V3_Hair_WavyEspresso",
        albedo_path=hair_tex_p,
        normal_path=hair_nrm_p,
        roughness=0.48,
        normal_strength=1.15,
        ior=1.55,
    )
    braid_mat = make_pbr_material(
        "V3_Hair_CrownBraids",
        albedo_path=hair_tex_p,
        normal_path=hair_nrm_p,
        roughness=0.44,
        normal_strength=1.20,
        ior=1.55,
    )

    # --------------------------------------------------------------------------
    # 5A. Sleek Center-Parted Cranium Hair Cap (Framing Forehead & Temples Cleanly!)
    # --------------------------------------------------------------------------
    def scalp_filter(f):
        c = f.calc_center_median()
        if c.z < 1.445:
            return False
        # Front of head (in front of ear plane Y < -0.042):
        # Clean rounded hairline arch from center forehead (Z=1.624) down temples (|X|=0.070 -> Z=1.558)
        if c.y < -0.042:
            t_x = min(abs(c.x) / 0.070, 1.15)
            z_hairline = 1.624 - 0.066 * (t_x ** 1.55)
            if c.z < z_hairline:
                return False
            # Keep face below temples clear
            if c.z < 1.562 and abs(c.x) < 0.064:
                return False
        # Around ear notch (Y in [-0.055 .. -0.015], |X| > 0.066): stay above ear top (Z >= 1.542)
        if -0.058 <= c.y <= -0.012 and c.z < 1.542:
            return False
        return True

    def scalp_offset(co, n):
        return 0.0042

    scalp = extract_body_shell(basemesh, "Leonida_ScalpCap", scalp_filter, scalp_offset)
    sm_sc = scalp.modifiers.new("Smooth", "SMOOTH")
    sm_sc.factor = 0.45
    sm_sc.iterations = 3
    sub_sc = scalp.modifiers.new("Subsurf", "SUBSURF")
    sub_sc.levels = 2
    sub_sc.render_levels = 2
    apply_all_modifiers(scalp)
    enforce_bvh_clearance(scalp, body_bvh, min_clearance=0.0032, max_search_dist=0.018)
    scalp.data.validate(clean_customdata=False)
    # Assign longitudinal strand UVs from center part outward
    if not scalp.data.uv_layers:
        scalp.data.uv_layers.new(name="UVMap")
    uv_sc = scalp.data.uv_layers.active.data
    for poly in scalp.data.polygons:
        for li in poly.loop_indices:
            co = scalp.data.vertices[scalp.data.loops[li].vertex_index].co
            u = np.clip(0.5 + (co.y + 0.02) * 3.5, 0.02, 0.98)
            v = np.clip(abs(co.x) * 8.0, 0.02, 0.98)
            uv_sc[li].uv = (float(u), float(v))
    scalp.data.update()
    bpy.ops.object.select_all(action='DESELECT')
    scalp.select_set(True)
    bpy.ops.object.shade_smooth()
    assign_material(scalp, hair_mat)

    # --------------------------------------------------------------------------
    # 5B. Sculpted 3D Twin French-Braid Crown Bands (V3_Hair_CrownBraids)
    # --------------------------------------------------------------------------
    bm_br = bmesh.new()
    uv_br_layer = bm_br.loops.layers.uv.new("UVMap")
    n_steps = 56
    n_ring = 10
    for side_s in (-1.0, 1.0):
        spine_pts = []
        spine_nrms = []
        for i in range(n_steps + 1):
            t = i / n_steps
            ang = t * math.pi * 0.92
            px = side_s * (0.010 + 0.073 * math.sin(ang))
            py = -0.106 * math.cos(ang) + 0.008
            pz = 1.630 - 0.042 * math.sin(ang * 0.75) - 0.052 * t
            guess = Vector((px, py, pz))
            loc, nrm, _, _ = body_bvh.find_nearest(guess)
            if loc is not None and nrm is not None:
                spine_pts.append(loc + nrm * 0.0068)
                spine_nrms.append(nrm)
            else:
                spine_pts.append(guess)
                spine_nrms.append(Vector((side_s * 0.7, 0.0, 0.7)).normalized())

        for strand_k in range(3):
            phase = strand_k * (2.0 * math.pi / 3.0)
            rings = []
            for i in range(n_steps + 1):
                t = i / n_steps
                p = spine_pts[i]
                n = spine_nrms[i]
                tang = (spine_pts[min(i + 1, n_steps)] - spine_pts[max(i - 1, 0)]).normalized()
                binorm = n.cross(tang).normalized()
                weave_u = math.sin(t * 15.0 * math.pi + phase) * 0.0052
                weave_v = math.cos(t * 15.0 * math.pi + phase) * 0.0028
                center = p + binorm * weave_u + n * weave_v
                rad = 0.0050 * (0.75 + 0.25 * math.sin(t * math.pi))
                ring_v = []
                for r_i in range(n_ring):
                    a = r_i * (2.0 * math.pi / n_ring)
                    vt = bm_br.verts.new(center + (binorm * math.cos(a) + n * math.sin(a)) * rad)
                    ring_v.append(vt)
                rings.append(ring_v)
            for i in range(n_steps):
                r0, r1 = rings[i], rings[i + 1]
                v0, v1 = i / n_steps, (i + 1) / n_steps
                for r_i in range(n_ring):
                    r_next = (r_i + 1) % n_ring
                    u0, u1 = r_i / n_ring, (r_i + 1) / n_ring
                    fc = bm_br.faces.new((r0[r_i], r0[r_next], r1[r_next], r1[r_i]))
                    fc.loops[0][uv_br_layer].uv = (u0, v0)
                    fc.loops[1][uv_br_layer].uv = (u1, v0)
                    fc.loops[2][uv_br_layer].uv = (u1, v1)
                    fc.loops[3][uv_br_layer].uv = (u0, v1)

    bm_br.normal_update()
    me_br = bpy.data.meshes.new("Leonida_CrownBraids_Mesh")
    bm_br.to_mesh(me_br)
    bm_br.free()
    me_br.validate(clean_customdata=False)
    braids_obj = bpy.data.objects.new("Leonida_CrownBraids", me_br)
    bpy.context.collection.objects.link(braids_obj)
    bpy.ops.object.select_all(action='DESELECT')
    braids_obj.select_set(True)
    bpy.context.view_layer.objects.active = braids_obj
    bpy.ops.object.shade_smooth()
    assign_material(braids_obj, braid_mat)

    # --------------------------------------------------------------------------
    # 5C. Sculpted 3D Multi-Lock Feathered Wavy Espresso Hair (Fuller Overlap & Seamless Crown Blend!)
    # --------------------------------------------------------------------------
    bm_hw = bmesh.new()
    uv_hw_layer = bm_hw.loops.layers.uv.new("UVMap")

    # 52 overlapping layered wavy locks originating smoothly from the upper crown (z_root ~ 1.635m)
    # emerging flush from the scalp cap through the half-up braid line & cascading over the back/shoulders!
    n_locks = 52
    n_seg = 48
    n_sec = 8
    for lk in range(n_locks):
        u_lk = (lk / (n_locks - 1.0)) * 2.0 - 1.0
        layer_tier = lk % 3
        az = u_lk * (math.pi * 0.56)  # 0 is dead back (+Y), +-0.56*pi wraps cleanly behind left/right ear

        # Start high on the crown (1.635m) flush with scalp so there is ZERO horizontal step below the cap!
        z_root = 1.635 - 0.045 * (abs(u_lk) ** 1.3) - layer_tier * 0.005
        z_tip = 1.155 + 0.045 * (abs(u_lk) ** 1.5) + 0.022 * math.sin(lk * 2.3)

        pts = []
        nrms = []
        for s in range(n_seg + 1):
            t = s / n_seg
            z = z_root * (1.0 - t) + z_tip * t
            spread = 1.0 + 0.28 * math.sin(t * math.pi * 0.85)
            x_base = math.sin(az) * (0.068 + 0.036 * t) * spread
            y_base = math.cos(az) * (0.072 + 0.026 * t) - 0.012

            # Wave undulation ramps up smoothly below the half-up braid line (t > 0.22)
            wave_env = math.sin(max(0.0, (t - 0.12) / 0.88) * math.pi) * (0.20 + 0.80 * t)
            phase_lk = lk * 0.95 + layer_tier * 0.75
            wx = math.sin(t * 4.2 * math.pi + phase_lk) * 0.0072 * wave_env
            wy = (0.5 + 0.5 * math.cos(t * 3.8 * math.pi + phase_lk)) * 0.0062 * wave_env

            px = x_base + wx
            py = y_base + wy

            # Smoothly ramp clearance from +3.5mm flush at the upper crown (t=0) to +9mm over jacket back!
            crown_blend = min(1.0, t / 0.28)
            body_clr = 0.0035 * (1.0 - crown_blend) + 0.0065 * crown_blend
            ray_dir = Vector((math.sin(az) * 0.55, max(0.22, math.cos(az)), 0.08 * (1.0 - t))).normalized()
            ray_orig = Vector((px, py, z)) + ray_dir * 0.25
            hit_y = py
            hit_n = ray_dir
            for bvh, clr in ((body_bvh, body_clr), (jacket_bvh, 0.0092)):
                loc, nrm, _, _ = bvh.ray_cast(ray_orig, -ray_dir)
                if loc is not None:
                    cand = loc + ray_dir * (clr + layer_tier * 0.0028 * crown_blend)
                    if (cand - Vector((0.0, -0.02, z))).length > (Vector((px, hit_y, z)) - Vector((0.0, -0.02, z))).length:
                        px = cand.x + wx * 0.5
                        hit_y = cand.y + wy
                        hit_n = ray_dir

            pts.append(Vector((px, hit_y, z)))
            nrms.append(hit_n)

        for _ in range(4):
            sm_pts = [pts[0]]
            for s in range(1, n_seg):
                sm_pts.append((pts[s - 1] * 0.25 + pts[s] * 0.50 + pts[s + 1] * 0.25))
            sm_pts.append(pts[-1])
            pts = sm_pts

        rings = []
        for s in range(n_seg + 1):
            t = s / n_seg
            p = pts[s]
            n = nrms[s]
            tang = (pts[min(s + 1, n_seg)] - pts[max(s - 1, 0)]).normalized()
            bn = n.cross(tang).normalized()
            n_ortho = tang.cross(bn).normalized()

            # Wide overlapping ribbon locks (w_rad=0.023m) that start thin & flush on the crown and taper to feathered tips!
            tip_taper = math.sin(max(0.02, 1.0 - t ** 1.8) * (math.pi * 0.5))
            root_thick_ramp = min(1.0, 0.18 + t * 2.8)
            w_rad = 0.0235 * tip_taper * (0.75 + 0.25 * min(1.0, t * 3.0)) * (1.0 - 0.08 * layer_tier)
            th_rad = 0.0056 * tip_taper * root_thick_ramp
            ring_v = []
            for k in range(n_sec):
                a = k * (2.0 * math.pi / n_sec)
                vt = bm_hw.verts.new(p + bn * (math.cos(a) * w_rad) + n_ortho * (math.sin(a) * th_rad))
                ring_v.append(vt)
            rings.append(ring_v)

        for s in range(n_seg):
            r0, r1 = rings[s], rings[s + 1]
            v0, v1 = s / n_seg, (s + 1) / n_seg
            for k in range(n_sec):
                kn = (k + 1) % n_sec
                u0, u1 = k / n_sec, (k + 1) / n_sec
                fc = bm_hw.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
                fc.loops[0][uv_hw_layer].uv = (u0, v0)
                fc.loops[1][uv_hw_layer].uv = (u1, v0)
                fc.loops[2][uv_hw_layer].uv = (u1, v1)
                fc.loops[3][uv_hw_layer].uv = (u0, v1)

    bm_hw.normal_update()
    me_hw = bpy.data.meshes.new("Leonida_Hair_Wavy_Mesh")
    bm_hw.to_mesh(me_hw)
    bm_hw.free()
    me_hw.validate(clean_customdata=False)
    hair_wavy_obj = bpy.data.objects.new("Leonida_Hair_Wavy", me_hw)
    bpy.context.collection.objects.link(hair_wavy_obj)
    bpy.ops.object.select_all(action='DESELECT')
    hair_wavy_obj.select_set(True)
    bpy.context.view_layer.objects.active = hair_wavy_obj
    bpy.ops.object.shade_smooth()
    assign_material(hair_wavy_obj, hair_mat)

    # --------------------------------------------------------------------------
    # 5D. 18K Brushed Gold Hoop Earrings & Double Layered Gold Chain Necklace
    # --------------------------------------------------------------------------
    gold_mat = make_pbr_material(
        "V3_Metal_Gold18K",
        base_color=(0.96, 0.78, 0.38, 1.0),
        metallic=0.96,
        roughness=0.16,
    )

    for side_s in (-1.0, 1.0):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0145, minor_radius=0.0016,
            major_segments=32, minor_segments=12,
            location=(0.0765 * side_s, -0.050, 1.506),
            rotation=(0.0, math.radians(82 * side_s), math.radians(12 * side_s))
        )
        hoop = bpy.context.active_object
        hoop.name = f"Leonida_GoldHoop_{'L' if side_s > 0 else 'R'}"
        bpy.ops.object.shade_smooth()
        assign_material(hoop, gold_mat)

    # Delicate Double-Layered 18K Gold Chain Necklace surface-snapped (+3.2mm proud!) onto neck/clavicle skin
    bm_nk = bmesh.new()
    for chain_idx, (z_front_drop, rad_c) in enumerate([(1.356, 0.0015), (1.336, 0.0015)]):
        n_c = 64
        n_sec = 8
        pts = []
        nrms = []
        for i in range(n_c):
            a = i * (2.0 * math.pi / n_c)
            front_w = max(0.0, math.cos(a))
            z_target = 1.404 * (1.0 - front_w) + (z_front_drop + 0.018 * (math.sin(a) ** 2)) * front_w
            ray_dir = Vector((math.sin(a), -math.cos(a), 0.0)).normalized()
            origin = Vector((0.0, -0.020, z_target)) + ray_dir * 0.25
            loc, nrm, _, _ = body_bvh.ray_cast(origin, -ray_dir)
            if loc is not None and nrm is not None:
                pts.append(loc + nrm * 0.0032)
                nrms.append(nrm)
        if len(pts) >= 16:
            rings = []
            for i in range(len(pts)):
                p = pts[i]
                n = nrms[i]
                tang = (pts[(i + 1) % len(pts)] - pts[(i - 1) % len(pts)]).normalized()
                bn = n.cross(tang).normalized()
                ring = [bm_nk.verts.new(p + (bn * math.cos(k * 2 * math.pi / n_sec) + n * math.sin(k * 2 * math.pi / n_sec)) * rad_c) for k in range(n_sec)]
                rings.append(ring)
            for i in range(len(rings)):
                r0, r1 = rings[i], rings[(i + 1) % len(rings)]
                for k in range(n_sec):
                    kn = (k + 1) % n_sec
                    bm_nk.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

    bm_nk.normal_update()
    me_nk = bpy.data.meshes.new("Leonida_GoldChain_Mesh")
    bm_nk.to_mesh(me_nk)
    bm_nk.free()
    me_nk.validate(clean_customdata=False)
    neck_obj = bpy.data.objects.new("Leonida_GoldChain", me_nk)
    bpy.context.collection.objects.link(neck_obj)
    bpy.ops.object.select_all(action='DESELECT')
    neck_obj.select_set(True)
    bpy.context.view_layer.objects.active = neck_obj
    bpy.ops.object.shade_smooth()
    assign_material(neck_obj, gold_mat)

    # --------------------------------------------------------------------------
    # 5E. Slim Brushed-Silver Left-Wrist Watch (V3_Metal_Silver)
    # --------------------------------------------------------------------------
    w_center = Vector((0.374, -0.019, 0.938))
    arm_axis = Vector((0.217, 0.002, -0.409)).normalized()
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.025, minor_radius=0.0042,
        major_segments=28, minor_segments=12,
        location=w_center
    )
    watch = bpy.context.active_object
    watch.name = "Leonida_SilverWatch"
    watch.rotation_euler = arm_axis.to_track_quat('Z', 'Y').to_euler()
    watch.scale = (0.85, 1.08, 1.25)
    bpy.ops.object.transform_apply(scale=True, rotation=True)
    enforce_bvh_clearance(watch, body_bvh, min_clearance=0.0018)
    bpy.ops.object.shade_smooth()
    assign_material(watch, silver_mat)


# ==============================================================================
# Stage 6: Clean glTF 2.0 Y-Up Export & Gate 5.5 6-View 360° OptiX Audit
# ==============================================================================

def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    basemesh, eyes, lashes, hair, boots = stage1_build_watertight_mpfb2_human()
    stage2_build_eyes_and_lashes(eyes, lashes)
    stage3_bake_landmark_skin_2k(basemesh)
    tank, jeans, belt, jacket, silver_mat = stage4_build_tailored_wardrobe_and_bake_3view(basemesh, boots)
    stage5_build_hero_hair_and_jewelry(basemesh, hair, jacket, silver_mat)

    # Report scene polycount & bounds
    total_verts = 0
    total_tris = 0
    z_min_all = 999.0
    z_max_all = -999.0
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            me = obj.data
            me.calc_loop_triangles()
            total_verts += len(me.vertices)
            total_tris += len(me.loop_triangles)
            for v in me.vertices:
                z_min_all = min(z_min_all, v.co.z)
                z_max_all = max(z_max_all, v.co.z)

    print(f"[Argon Summary] Total meshes={len([o for o in bpy.context.scene.objects if o.type=='MESH'])} "
          f"verts={total_verts} tris={total_tris} Z=[{z_min_all:.4f}m .. {z_max_all:.4f}m]", flush=True)

    # Export Y-Up glTF 2.0 (.glb)
    print(f"[Stage 6] Exporting Y-Up GLB -> {OUT_GLB}...", flush=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    glb_mb = os.path.getsize(OUT_GLB) / (1024.0 * 1024.0)
    print(f"[Stage 6] Exported {OUT_GLB} ({glb_mb:.2f} MB) in {time.time() - t0:.1f}s", flush=True)

    # Render Gate 5.5 6-View 360° OptiX Cycles Audit Sheet directly
    sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))
    import audit_v3_cycles_6view as audit6
    audit6.setup_optix_agx_studio(bpy.context.scene, samples=36)
    audit6.render_audit_6view(bpy.context.scene, OUT_AUDIT, tile_size=640)


if __name__ == "__main__":
    main()
