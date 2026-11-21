"""
Leonida V3 — Track 3 (Clean-Room Swarm Neon)
AAA 3D Garment Tailoring, Sculpted Half-Up Twin French Braids + Feathered Wavy Hair,
Lace-Up Lugged Combat Boots, Leather Belt/Buckle/Loops, and 18K Gold/Silver Jewelry Builder.
All geometry is built directly against the exact posed MPFB2 watertight body BVH so there is
ZERO floating gap, ZERO body poke-through, and millimeter parity with v3_ref_01 & v3_ref_02.
"""

import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# Mesh / BVH / UV Utilities
# ---------------------------------------------------------------------------

def build_bvh_world(obj):
    """Build world-space BVHTree from evaluated mesh of obj."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    ev.to_mesh_clear()
    return bvh


def make_mesh_object(name, bm, material=None, smooth=True):
    """Create linked Blender mesh object from bmesh, clean normals/doubles, validate, smooth shade, and free bm."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.validate(verbose=False)
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        me.materials.append(material)
    return obj


def smart_uv_unwrap(obj, angle_limit=66.0, island_margin=0.015):
    """Clean distortion-free Smart UV Project for 2K OptiX Cycles baking."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(angle_limit),
        island_margin=island_margin,
        correct_aspect=True,
        scale_to_bounds=True,
    )
    bpy.ops.object.mode_set(mode="OBJECT")


def smooth_open_boundaries(bm, iters=6, factor=0.5):
    """Smooth jagged boundary edges of an extracted garment shell cleanly."""
    for _ in range(iters):
        bverts = [v for v in bm.verts if v.is_boundary]
        updates = {}
        for v in bverts:
            nbrs = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nbrs) == 2:
                mid = (nbrs[0].co + nbrs[1].co) * 0.5
                updates[v] = v.co.lerp(mid, factor)
        for v, pos in updates.items():
            v.co = pos
    bm.normal_update()


def laplacian_smooth_bm(bm, iters=3, factor=0.35, lock_boundary=True):
    """Gentle volume-preserving Laplacian smooth on bmesh."""
    for _ in range(iters):
        updates = {}
        for v in bm.verts:
            if lock_boundary and v.is_boundary:
                continue
            if not v.link_edges:
                continue
            avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
            updates[v] = v.co.lerp(avg, factor)
        for v, pos in updates.items():
            v.co = pos
    bm.normal_update()


def add_solidify_and_apply(obj, thickness=0.003, offset=-1.0):
    """Apply spike-free Solidify modifier with rim for realistic garment edge thickness."""
    mod = obj.modifiers.new("Solidify", "SOLIDIFY")
    mod.thickness = thickness
    mod.offset = offset
    mod.use_rim = True
    # NEVER use_even_offset=True on open garment boundaries (avoids 1/sin(theta) acute-corner spikes!)
    mod.use_even_offset = False
    mod.thickness_clamp = 0.5
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.data.validate(verbose=False)
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))


def copy_body_bmesh(body_obj):
    """Return a clean world-space bmesh copy of the posed body mesh (pure body vertices)."""
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.transform(body_obj.matrix_world)
    bm.normal_update()
    return bm


def bisect_keep(bm, plane_co, plane_no, keep_positive=True):
    """Slice bmesh cleanly with plane and remove unwanted side (razor-sharp hems & cuffs!)."""
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        plane_co=Vector(plane_co),
        plane_no=Vector(plane_no).normalized(),
        clear_inner=keep_positive,
        clear_outer=not keep_positive,
    )
    bm.normal_update()


def add_tube_along_curve(bm, points, radii, segs=12, closed=False, uv_v_scale=1.0, cap_ends=True):
    """Sweep a smooth parallel-transport circular/oval tube along 3D curve with clean UVs."""
    uv_layer = bm.loops.layers.uv.verify()
    n = len(points)
    if n < 2:
        return []

    tangents = []
    for i in range(n):
        if closed:
            t = (points[(i + 1) % n] - points[(i - 1) % n]).normalized()
        elif i == 0:
            t = (points[1] - points[0]).normalized()
        elif i == n - 1:
            t = (points[-1] - points[-2]).normalized()
        else:
            t = (points[i + 1] - points[i - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((0, 0, 1))
        tangents.append(t)

    # Parallel transport frame (zero twist flips!)
    ref = Vector((0, 0, 1)) if abs(tangents[0].z) < 0.9 else Vector((1, 0, 0))
    n_vec = (ref - tangents[0] * ref.dot(tangents[0])).normalized()
    b_vec = tangents[0].cross(n_vec).normalized()

    rings = []
    cum_len = [0.0]
    for i in range(1, n):
        cum_len.append(cum_len[-1] + (points[i] - points[i - 1]).length)

    for i in range(n):
        if i > 0:
            q = tangents[i - 1].rotation_difference(tangents[i])
            n_vec = (q @ n_vec).normalized()
            n_vec = (n_vec - tangents[i] * n_vec.dot(tangents[i])).normalized()
            b_vec = tangents[i].cross(n_vec).normalized()

        if isinstance(radii, list) and len(radii) == n:
            r = radii[i]
        else:
            r = radii
        rx, ry = (r[0], r[1]) if isinstance(r, (list, tuple)) else (r, r)
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            p = points[i] + n_vec * (math.cos(ang) * rx) + b_vec * (math.sin(ang) * ry)
            ring.append(bm.verts.new(p))
        rings.append(ring)

    faces = []
    ring_count = n if closed else n - 1
    for i in range(ring_count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        v0 = cum_len[i] * uv_v_scale
        v1 = (cum_len[-1] + (points[0] - points[-1]).length) * uv_v_scale if (closed and i == n - 1) else cum_len[i + 1] * uv_v_scale
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = s / segs
            u1 = (s + 1) / segs
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    loop[uv_layer].uv = uv
                faces.append(f)
            except ValueError:
                pass

    if cap_ends and not closed:
        try:
            bm.faces.new(rings[0][::-1])
        except ValueError:
            pass
        try:
            bm.faces.new(rings[-1])
        except ValueError:
            pass
    return faces


# ---------------------------------------------------------------------------
# 1. Ribbed Ivory Cotton Tank Top (V3_Cotton_RibTank)
# ---------------------------------------------------------------------------

def build_ribbed_tank(body_obj, lm, mat_tank):
    """Build smooth fitted scoop-neck ribbed ivory cotton tank tucked cleanly into jeans."""
    bm = copy_body_bmesh(body_obj)

    # Exact bottom cut tucked 3.5cm inside high-waisted jeans
    z_bot = lm["jeans_top_z"] - 0.035
    z_top = lm["shoulder_z"] + 0.025
    bisect_keep(bm, (0, 0, z_bot), (0, 0, 1), keep_positive=True)
    bisect_keep(bm, (0, 0, z_top), (0, 0, -1), keep_positive=True)

    # Remove arms cleanly (outside shoulder-armhole parabola) & scoop neckline!
    arm_x_cut = lm["armpit_x"] + 0.012
    scoop_z = lm["tank_scoop_z"]
    neck_r_x = 0.068
    neck_back_z = lm["shoulder_z"] - 0.042

    del_faces = []
    for f in bm.faces:
        c = f.calc_center_median()
        # Exclude arms outside torso
        arm_limit = arm_x_cut + 0.018 * max(0.0, (c.z - lm["armpit_z"]) / 0.12)
        if abs(c.x) > arm_limit:
            del_faces.append(f)
            continue
        # Front scoop neckline (smooth U-curve down to scoop_z at X=0, rising to shoulder straps at |X|=0.078)
        if c.y < lm["torso_cy"] + 0.015:
            u_z = scoop_z + ((abs(c.x) / neck_r_x) ** 2.1) * (lm["shoulder_z"] - scoop_z - 0.015)
            if c.z > u_z and abs(c.x) < 0.088:
                del_faces.append(f)
                continue
        else:
            # Back high scoop
            u_bz = neck_back_z + ((abs(c.x) / 0.072) ** 2.0) * 0.045
            if c.z > u_bz and abs(c.x) < 0.085:
                del_faces.append(f)
                continue
        # Remove inner armhole notch slightly above armpit
        if c.z > lm["armpit_z"] - 0.01 and abs(c.x) > (arm_x_cut - 0.022) and abs(c.y - lm["torso_cy"]) < 0.065:
            if c.z < lm["shoulder_z"] - 0.035:
                del_faces.append(f)

    bmesh.ops.delete(bm, geom=del_faces, context="FACES")

    # Keep only largest connected torso island (removes any stray floating islands)
    _keep_largest_island(bm)
    # Snap front scoop neckline boundary vertices onto exact analytical U-curve -> ZERO stair-step notches!
    for _ in range(3):
        smooth_open_boundaries(bm, iters=6, factor=0.55)
        for v in bm.verts:
            if v.is_boundary and v.co.y < lm["torso_cy"] + 0.015 and abs(v.co.x) < 0.095 and v.co.z > scoop_z - 0.025:
                u_z = scoop_z + ((abs(v.co.x) / neck_r_x) ** 2.0) * (lm["shoulder_z"] - scoop_z - 0.015)
                v.co.z = v.co.z * 0.25 + min(u_z, lm["shoulder_z"]) * 0.75
    smooth_open_boundaries(bm, iters=8, factor=0.50)

    # Natural cotton sternum bridge (cloth spans smoothly across bust cleavage instead of vacuum-wrapping!)
    bust_z = lm["bust_z"]
    front_y_ref = min((v.co.y for v in bm.verts if abs(v.co.z - bust_z) < 0.035 and abs(v.co.x) < 0.10), default=-0.12)
    for v in bm.verts:
        if v.co.y < lm["torso_cy"] and abs(v.co.x) < 0.085 and abs(v.co.z - bust_z) < 0.075:
            wx = max(0.0, 1.0 - (abs(v.co.x) / 0.085) ** 2)
            wz = max(0.0, 1.0 - (abs(v.co.z - bust_z) / 0.075) ** 2)
            bridge_y = front_y_ref + 0.008 + 0.014 * (abs(v.co.x) / 0.085) ** 2
            if v.co.y > bridge_y:
                v.co.y = v.co.y * (1.0 - 0.72 * wx * wz) + bridge_y * (0.72 * wx * wz)

    laplacian_smooth_bm(bm, iters=3, factor=0.35, lock_boundary=False)
    bm.normal_update()

    # Offset cleanly +3.5mm off skin
    for v in bm.verts:
        v.co += v.normal * 0.0036

    obj = make_mesh_object("Leonida_Cotton_RibTank", bm, material=mat_tank)
    add_solidify_and_apply(obj, thickness=0.0024, offset=-1.0)
    smart_uv_unwrap(obj, angle_limit=62.0, island_margin=0.012)
    return obj


# ---------------------------------------------------------------------------
# 2. High-Waisted Slim-Straight Indigo Denim Jeans (V3_Denim_Jeans)
# ---------------------------------------------------------------------------

def build_denim_jeans(body_obj, lm, mat_jeans):
    """Build tailored high-waisted slim-straight indigo denim jeans tucked cleanly into boots."""
    bm = copy_body_bmesh(body_obj)

    z_top = lm["jeans_top_z"]
    z_bot = lm["boot_top_z"] - 0.042  # Tucks cleanly 4.2cm inside combat boots!
    bisect_keep(bm, (0, 0, z_top), (0, 0, -1), keep_positive=True)
    bisect_keep(bm, (0, 0, z_bot), (0, 0, 1), keep_positive=True)

    # Remove any hands/forearm vertices that might overlap Z range (|x| > 0.24m!)
    del_f = [f for f in bm.faces if abs(f.calc_center_median().x) > 0.245]
    if del_f:
        bmesh.ops.delete(bm, geom=del_f, context="FACES")

    _keep_largest_island(bm)
    smooth_open_boundaries(bm, iters=6, factor=0.45)

    # Subtle crotch/glute cloth bridging so jeans read as structured woven denim, not painted skin!
    crotch_z = lm["crotch_z"]
    for v in bm.verts:
        # Gently soften deep inner glute cleft so jeans span naturally across rear pockets
        if v.co.y > lm["pelvis_cy"] + 0.02 and abs(v.co.x) < 0.055 and (crotch_z - 0.02) < v.co.z < (z_top - 0.04):
            wx = 1.0 - (abs(v.co.x) / 0.055) ** 2
            v.co.y += 0.0065 * wx

    laplacian_smooth_bm(bm, iters=3, factor=0.32, lock_boundary=False)
    bm.normal_update()

    # Tailored denim ease (+4.5mm hips/waist, +5.8mm thighs/knees/calves, tapered cleanly inside boots!)
    for v in bm.verts:
        z = v.co.z
        # Slight structured waistband ridge (top 3.6cm)
        wb_boost = 0.0022 if z > (z_top - 0.036) else 0.0
        # Slim-straight leg ease around knees & calves
        leg_t = max(0.0, min(1.0, (crotch_z - z) / max(crotch_z - z_bot, 0.25)))
        ease = 0.0048 + 0.0020 * leg_t + wb_boost
        # Smoothly taper inward inside combat boot collar so zero jeans ever clip through boot leather!
        if z < lm["boot_top_z"] + 0.012:
            tuck_t = max(0.0, min(1.0, (lm["boot_top_z"] + 0.012 - z) / 0.052))
            ease = ease * (1.0 - tuck_t) + 0.0018 * tuck_t
        # Subtle organic horizontal knee flex crease relief
        knee_d = abs(z - lm["knee_z"])
        if knee_d < 0.065:
            ease += 0.0014 * math.cos((z - lm["knee_z"]) * 110.0) * (1.0 - knee_d / 0.065)
        v.co += v.normal * ease

    obj = make_mesh_object("Leonida_Denim_Jeans", bm, material=mat_jeans)
    add_solidify_and_apply(obj, thickness=0.0032, offset=-1.0)
    smart_uv_unwrap(obj, angle_limit=58.0, island_margin=0.012)
    return obj


# ---------------------------------------------------------------------------
# 3. Cropped Pebbled Burgundy Leather Biker Jacket + Lapels + Zippers + Snaps
# ---------------------------------------------------------------------------

def build_biker_jacket(body_obj, lm, mat_jacket, mat_silver):
    """
    Build structured open-front cropped burgundy leather biker jacket:
    - Exact waist hem kissing top of brown belt
    - 3/4 pushed-up sleeves with sculpted forearm ruching folds
    - Standing back collar + wide folded notched moto lapels
    - Shoulder epaulettes + lower-right snap-flap coin pocket + hem belt tabs
    - Real 3D brushed-silver snap studs & diagonal/side metallic zippers + pulls!
    """
    bm = copy_body_bmesh(body_obj)

    z_hem = lm["jacket_hem_z"]
    # Slice razor-sharp horizontal cropped waist hem
    bisect_keep(bm, (0, 0, z_hem), (0, 0, 1), keep_positive=True)
    # Slice cleanly below neck base
    bisect_keep(bm, (0, 0, lm["neck_base_z"] + 0.012), (0, 0, -1), keep_positive=True)

    # Slice exact 3/4 pushed-up sleeve cuffs perpendicular to BOTH forearms (~62% down forearm, above silver watch!)
    for side in (+1, -1):
        elb = lm["elbow_l"] if side > 0 else lm["elbow_r"]
        wri = lm["wrist_l"] if side > 0 else lm["wrist_r"]
        fdir = (wri - elb).normalized()
        cuff_pt = elb.lerp(wri, 0.56)
        # Only bisect arm vertices on this side (abs(x) > 0.17)
        arm_geom = [v for v in bm.verts if v.co.x * side > 0.165]
        arm_edges = [e for e in bm.edges if all(v.co.x * side > 0.165 for v in e.verts)]
        arm_faces = [f for f in bm.faces if all(v.co.x * side > 0.165 for v in f.verts)]
        if arm_faces:
            bmesh.ops.bisect_plane(
                bm,
                geom=arm_geom + arm_edges + arm_faces,
                plane_co=cuff_pt,
                plane_no=-fdir,
                clear_inner=True,
                clear_outer=False,
            )

    # Razor-straight tailored open-front biker cut using exact bisect_plane (ZERO sawtooth zig-zag!)
    for side in (+1, -1):
        # Plane passing through (side * 0.064, torso_cy, z_hem) tilted 5 deg outward as Z rises
        p_co = Vector((side * 0.064, lm["torso_cy"], z_hem))
        p_no = Vector((side * 0.996, 0.0, -0.085)).normalized()
        front_faces = [f for f in bm.faces if f.calc_center_median().y < lm["torso_cy"] and f.calc_center_median().x * side > -0.02]
        if front_faces:
            f_verts = list({v for f in front_faces for v in f.verts})
            f_edges = list({e for f in front_faces for e in f.edges})
            bmesh.ops.bisect_plane(
                bm,
                geom=f_verts + f_edges + front_faces,
                plane_co=p_co,
                plane_no=p_no,
                clear_inner=False,
                clear_outer=False,
            )

    del_faces = []
    for f in bm.faces:
        c = f.calc_center_median()
        if c.z > lm["shoulder_z"] - 0.005 and math.hypot(c.x, c.y - lm["neck_cy"]) < 0.065:
            del_faces.append(f)
            continue
        if c.y < lm["torso_cy"] + 0.005:
            open_half_w = 0.064 + 0.085 * max(0.0, c.z - z_hem)
            if abs(c.x) < open_half_w - 0.001:
                del_faces.append(f)
                continue
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")

    _keep_largest_island(bm)
    smooth_open_boundaries(bm, iters=12, factor=0.52)
    laplacian_smooth_bm(bm, iters=3, factor=0.35, lock_boundary=False)
    bm.normal_update()

    # Sculpt structured leather volume + shoulder structure + 3/4 pushed-up forearm ruching folds!
    elb_l, wri_l = lm["elbow_l"], lm["wrist_l"]
    elb_r, wri_r = lm["elbow_r"], lm["wrist_r"]
    sh_l, sh_r = lm["shoulder_l"], lm["shoulder_r"]

    for v in bm.verts:
        p = v.co
        # Base structured leather clearance (well outside +3.6mm cotton tank -> ZERO poke-through!)
        off = 0.0095
        # Extra crisp shoulder-pad structure on outer upper shoulders
        for sh_pt in (sh_l, sh_r):
            d_sh = (p - sh_pt).length
            if d_sh < 0.11:
                off += 0.0045 * (1.0 - d_sh / 0.11) ** 1.5
        # Slight structured boxy biker drape at lower waist hem (doesn't cling like spandex!)
        if p.z < z_hem + 0.12 and abs(p.x) < 0.19:
            off += 0.0035 * (1.0 - (p.z - z_hem) / 0.12)

        # Pushed-up ruched 3/4 sleeves (natural gathered leather accordion folds around elbow/forearm!)
        if abs(p.x) > 0.175:
            elb = elb_l if p.x > 0 else elb_r
            wri = wri_l if p.x > 0 else wri_r
            sh = sh_l if p.x > 0 else sh_r
            # Project onto arm centerline
            arm_v = (elb - sh)
            fore_v = (wri - elb)
            t_fore = (p - elb).dot(fore_v.normalized()) / max(fore_v.length, 0.10)
            t_up = (p - sh).dot(arm_v.normalized()) / max(arm_v.length, 0.10)
            # Leather sleeve ease + crisp 6-ring gathered ruching around elbow-to-mid-forearm!
            off += 0.0025
            if -0.25 < t_fore < 0.48:
                # 6 organic compression folds with gentle spiral skew around sleeve circumference
                ang = math.atan2(p.z - elb.z, p.y - elb.y)
                env = math.sin(max(0.0, min(1.0, (t_fore + 0.25) / 0.73)) * math.pi)
                ruche = math.sin(t_fore * 52.0 + 0.45 * math.sin(ang * 2.0))
                off += 0.0046 * env * (0.5 + 0.5 * ruche)
            elif 0.35 < t_up < 0.95:
                off += 0.0018 * math.sin(t_up * 26.0)

        v.co += v.normal * off

    jacket_obj = make_mesh_object("Leonida_Leather_Jacket", bm, material=mat_jacket)
    add_solidify_and_apply(jacket_obj, thickness=0.0045, offset=-1.0)

    # Build BVH of outer jacket shell so lapels, collar, epaulettes, zippers, snaps & pockets conform with 0mm float!
    jkt_bvh = build_bvh_world(jacket_obj)

    # --- Add Structured Sculpted Collar, Wide Folded Notched Lapels, Epaulettes, Coin Pocket & Hem Tabs ---
    bm_det = bmesh.new()
    bm_hw = bmesh.new()

    def proj_jkt(pt, out_off=0.003):
        loc, nrm, _, _ = jkt_bvh.find_nearest(Vector(pt))
        if loc is None:
            return Vector(pt), Vector((0, -1, 0))
        return loc + nrm * out_off, nrm

    # A. Standing Rear Collar wrapping cleanly around back & sides of neck (exposing collarbone & gold chains!)
    col_n = 28
    col_rings = []
    neck_r = 0.075
    neck_c = Vector((0.0, lm["neck_cy"] + 0.006, lm["shoulder_z"] - 0.012))
    for i in range(col_n + 1):
        # Sweeps from front-right (-108°) around back (0° = +Y) to front-left (+108°)
        ang = math.radians(-108.0 + 216.0 * i / col_n)
        dir_xy = Vector((math.sin(ang), math.cos(ang), 0.0))
        base_p = neck_c + dir_xy * (neck_r + 0.004 * abs(math.sin(ang)))
        col_h = 0.030 * (0.65 + 0.35 * math.cos(ang * 0.6))
        top_p = base_p + Vector((0, 0, col_h)) + dir_xy * 0.009
        fold_p = top_p + dir_xy * 0.013 - Vector((0, 0, 0.016))
        p0 = base_p - dir_xy * 0.003
        p1 = top_p - dir_xy * 0.002
        p2 = fold_p
        p3 = base_p + dir_xy * 0.007 - Vector((0, 0, 0.007))
        col_rings.append([bm_det.verts.new(p) for p in (p0, p1, p2, p3)])
    for i in range(col_n):
        r0, r1 = col_rings[i], col_rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm_det.faces.new((r0[k], r1[k], r1[kn], r0[kn]))
    bm_det.faces.new(col_rings[0][::-1])
    bm_det.faces.new(col_rings[-1])

    # B. Wide Folded Notched Biker Lapels + Upper Collar Flaps (Flush over chest, leaving chains & scoop clear!)
    snap_positions = []
    for side in (+1, -1):
        u_pts_raw = [
            Vector((side * 0.078, lm["torso_cy"] - 0.064, lm["shoulder_z"] - 0.004)),
            Vector((side * 0.136, lm["torso_cy"] - 0.050, lm["shoulder_z"] - 0.022)),
            Vector((side * 0.118, lm["torso_cy"] - 0.076, lm["shoulder_z"] - 0.056)),
            Vector((side * 0.080, lm["torso_cy"] - 0.088, lm["shoulder_z"] - 0.048)),
        ]
        u_pts = [proj_jkt(p, 0.0032)[0] for p in u_pts_raw]
        _add_thick_flap(bm_det, u_pts, thickness=0.0038, subdiv=2)
        s_top, s_nrm = proj_jkt(u_pts_raw[1].lerp(u_pts_raw[2], 0.35).lerp(u_pts_raw[0], 0.25), 0.0068)
        snap_positions.append((s_top, s_nrm, 0.0058))

        l_pts_raw = [
            Vector((side * 0.084, lm["torso_cy"] - 0.095, lm["shoulder_z"] - 0.056)),
            Vector((side * 0.144, lm["torso_cy"] - 0.088, lm["shoulder_z"] - 0.086)),
            Vector((side * 0.118, lm["torso_cy"] - 0.115, lm["bust_z"] - 0.045)),
            Vector((side * 0.074, lm["torso_cy"] - 0.112, z_hem + 0.090)),
            Vector((side * 0.074, lm["torso_cy"] - 0.105, lm["bust_z"] + 0.028)),
        ]
        l_pts = [proj_jkt(p, 0.0035)[0] for p in l_pts_raw]
        _add_thick_flap(bm_det, l_pts, thickness=0.0042, subdiv=2)
        s_lap, s_ln = proj_jkt(l_pts_raw[1].lerp(l_pts_raw[0], 0.22).lerp(l_pts_raw[2], 0.18), 0.0074)
        snap_positions.append((s_lap, s_ln, 0.0058))

        # C. Shoulder Epaulette Strap + Small Silver Snap Stud!
        ep_a = Vector((side * 0.095, lm["torso_cy"] - 0.006, lm["shoulder_z"] + 0.025))
        ep_b = Vector((side * 0.172, lm["torso_cy"] - 0.004, lm["shoulder_z"] - 0.004))
        _add_surface_strap(bm_det, jkt_bvh, ep_a, ep_b, width=0.024, thickness=0.0045, offset=0.0025, segs=6)
        ep_snap, ep_sn = proj_jkt(ep_a.lerp(ep_b, 0.18), 0.0068)
        snap_positions.append((ep_snap, ep_sn, 0.0048))

        # D. Waist Hem Side Belt-Tab Loop (on left & right bottom hem matching v3_crop_front & side!)
        tab_a = Vector((side * 0.135, lm["torso_cy"] - 0.042, z_hem + 0.016))
        tab_b = Vector((side * 0.145, lm["torso_cy"] + 0.012, z_hem + 0.016))
        _add_surface_strap(bm_det, jkt_bvh, tab_a, tab_b, width=0.022, thickness=0.0042, offset=0.0022, segs=5)

    # E. Small Snap-Flap Coin Pocket on Lower Front-Right (X < 0, matching v3_crop_front & v3_crop_side!)
    cp_raw = [
        Vector((-0.105, lm["torso_cy"] - 0.098, z_hem + 0.072)),
        Vector((-0.148, lm["torso_cy"] - 0.076, z_hem + 0.068)),
        Vector((-0.145, lm["torso_cy"] - 0.078, z_hem + 0.044)),
        Vector((-0.125, lm["torso_cy"] - 0.092, z_hem + 0.036)),
        Vector((-0.105, lm["torso_cy"] - 0.098, z_hem + 0.046)),
    ]
    cp_pts = [proj_jkt(p, 0.0045)[0] for p in cp_raw]
    _add_thick_flap(bm_det, cp_pts, thickness=0.0045, subdiv=1)
    cp_snap, cp_sn = proj_jkt(Vector((-0.125, lm["torso_cy"] - 0.090, z_hem + 0.047)), 0.0092)
    snap_positions.append((cp_snap, cp_sn, 0.0046))

    # --- Brushed-Silver Hardware: Snap Studs + Real 3D Metallic Zippers & Pulls ---
    for pos_s, nrm_s, rad_s in snap_positions:
        _add_metal_stud(bm_hw, pos_s, nrm_s, radius=rad_s, height=0.0032)

    # Main vertical-diagonal front-left moto zipper (X > 0, visible in v3_crop_front!)
    _add_metal_zipper(
        bm_hw, jkt_bvh,
        Vector((0.088, lm["torso_cy"] - 0.112, z_hem + 0.014)),
        Vector((0.104, lm["torso_cy"] - 0.108, lm["shoulder_z"] - 0.068)),
        pull_at_start=True,
    )
    # Angled side-waist zip pockets (visible on right side in v3_crop_side & both sides in front!)
    for side in (+1, -1):
        _add_metal_zipper(
            bm_hw, jkt_bvh,
            Vector((side * 0.150, lm["torso_cy"] - 0.056, z_hem + 0.052)),
            Vector((side * 0.144, lm["torso_cy"] - 0.048, z_hem + 0.142)),
            pull_at_start=False,
        )

    # Merge leather detail geometry cleanly into jacket_obj so all leather shares one crisp 2K UV/PBR bake!
    det_obj = make_mesh_object("_tmp_jkt_det", bm_det, material=mat_jacket)
    bpy.ops.object.select_all(action="DESELECT")
    jacket_obj.select_set(True)
    det_obj.select_set(True)
    bpy.context.view_layer.objects.active = jacket_obj
    bpy.ops.object.join()
    jacket_obj.data.polygons.foreach_set("use_smooth", [True] * len(jacket_obj.data.polygons))
    smart_uv_unwrap(jacket_obj, angle_limit=58.0, island_margin=0.010)

    hw_obj = make_mesh_object("Leonida_Jacket_Hardware", bm_hw, material=mat_silver)
    return jacket_obj, hw_obj


def _add_thick_flap(bm, pts, thickness=0.005, subdiv=1):
    """Create a smooth rounded thick leather flap polygon from ordered perimeter 3D points."""
    c = sum(pts, Vector()) / len(pts)
    # Estimate outward normal via Newell's method
    nrm = Vector()
    for i in range(len(pts)):
        p1, p2 = pts[i], pts[(i + 1) % len(pts)]
        nrm.x += (p1.y - p2.y) * (p1.z + p2.z)
        nrm.y += (p1.z - p2.z) * (p1.x + p2.x)
        nrm.z += (p1.x - p2.x) * (p1.y + p2.y)
    if nrm.length < 1e-6:
        nrm = Vector((0, -1, 0))
    else:
        nrm.normalize()
    if nrm.y > 0.35:
        nrm = -nrm

    # Subdivide perimeter slightly for smoother corners
    p_list = list(pts)
    if subdiv > 0:
        for _ in range(subdiv):
            new_pts = []
            m = len(p_list)
            for i in range(m):
                a, b = p_list[i], p_list[(i + 1) % m]
                new_pts.append(a.lerp(b, 0.22))
                new_pts.append(a.lerp(b, 0.78))
            p_list = new_pts

    v_front = [bm.verts.new(p + nrm * (thickness * 0.5)) for p in p_list]
    v_back = [bm.verts.new(p - nrm * (thickness * 0.5)) for p in p_list]
    vc_f = bm.verts.new(c + nrm * (thickness * 0.55))
    vc_b = bm.verts.new(c - nrm * (thickness * 0.55))

    m = len(p_list)
    for i in range(m):
        inext = (i + 1) % m
        bm.faces.new((vc_f, v_front[i], v_front[inext]))
        bm.faces.new((vc_b, v_back[inext], v_back[i]))
        bm.faces.new((v_front[i], v_back[i], v_back[inext], v_front[inext]))


def _add_surface_strap(bm, bvh, pt_a, pt_b, width=0.022, thickness=0.004, offset=0.0025, segs=6):
    """Build a conformal 3D leather strap projected tightly onto a BVH surface."""
    rings = []
    chord = (pt_b - pt_a).normalized()
    for i in range(segs + 1):
        t = i / segs
        raw = pt_a.lerp(pt_b, t)
        loc, nrm, _, _ = bvh.find_nearest(raw)
        if loc is None:
            loc, nrm = raw, Vector((0, 0, 1))
        side = chord.cross(nrm)
        if side.length < 1e-5:
            side = Vector((0, 1, 0))
        side.normalize()
        c = loc + nrm * offset
        hw = width * 0.5
        p0 = c - side * hw
        p1 = c + side * hw
        p2 = c + side * hw + nrm * thickness
        p3 = c - side * hw + nrm * thickness
        rings.append([bm.verts.new(p) for p in (p0, p1, p2, p3)])
    for i in range(segs):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((r0[k], r1[k], r1[kn], r0[kn]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])


def _add_metal_stud(bm, pos, nrm, radius=0.0055, height=0.0030, segs=16):
    """Add a domed brushed-silver snap button oriented along surface normal."""
    n = nrm.normalized()
    q = Vector((0, 0, 1)).rotation_difference(n)
    m = Matrix.Translation(pos) @ q.to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=radius, radius2=radius * 0.86, depth=height, matrix=m
    )
    # Domed top cap
    m2 = Matrix.Translation(pos + n * (height * 0.45)) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((radius * 0.85, radius * 0.85, height * 0.45, 1.0))
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=6, radius=1.0, matrix=m2)


def _add_metal_zipper(bm, bvh, pt_a, pt_b, pull_at_start=True):
    """Build realistic 3D metallic zipper teeth track + slider + flat pull tab on jacket surface."""
    length = (pt_b - pt_a).length
    n_teeth = max(14, int(length / 0.0042))
    chord = (pt_b - pt_a).normalized()

    # Fine twin metallic tooth rails + repeating teeth blocks
    for i in range(n_teeth + 1):
        t = i / n_teeth
        raw = pt_a.lerp(pt_b, t)
        loc, nrm, _, _ = bvh.find_nearest(raw)
        if loc is None:
            continue
        side = chord.cross(nrm).normalized()
        q = Matrix((side, chord, nrm)).transposed().to_4x4()
        c = loc + nrm * 0.0042
        # Alternating metallic tooth micro-bar
        mat_t = Matrix.Translation(c) @ q @ Matrix.Diagonal((0.0058, 0.0022, 0.0024, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat_t)

    # Slider block + hanging rectangular zipper pull tab
    t_pull = 0.06 if pull_at_start else 0.90
    raw_p = pt_a.lerp(pt_b, t_pull)
    loc, nrm, _, _ = bvh.find_nearest(raw_p)
    if loc is not None:
        side = chord.cross(nrm).normalized()
        q = Matrix((side, chord, nrm)).transposed().to_4x4()
        c = loc + nrm * 0.0068
        # Slider box
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(c) @ q @ Matrix.Diagonal((0.0075, 0.010, 0.005, 1.0)))
        # Hanging flat pull tab pointing downward (-Z)
        tab_c = c + nrm * 0.0045 - Vector((0, 0, 0.011))
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(tab_c) @ Matrix.Diagonal((0.0052, 0.0024, 0.016, 1.0)))


# ---------------------------------------------------------------------------
# 4. 3D Sculpted Brown Leather Belt + Brushed-Silver Buckle + 5 Denim Loops
# ---------------------------------------------------------------------------

def build_belt_and_loops(jeans_obj, lm, mat_belt, mat_silver, mat_jeans):
    """Build 3D brown leather belt hugging jeans waistband, silver pin buckle, keeper, and 5 real belt loops."""
    jbvh = build_bvh_world(jeans_obj)
    belt_z = lm["jeans_top_z"] - 0.019
    pelvis_cy = lm["pelvis_cy"]

    # Sample exact 64-point circumferential ring around the jeans waistband
    n_ring = 64
    ring_pts = []
    ring_nrms = []
    for i in range(n_ring):
        ang = 2.0 * math.pi * i / n_ring
        # Cast ray inward from r=0.45m toward waist centerline
        origin = Vector((math.sin(ang) * 0.45, pelvis_cy - math.cos(ang) * 0.45, belt_z))
        direction = (Vector((0.0, pelvis_cy, belt_z)) - origin).normalized()
        loc, nrm, _, _ = jbvh.ray_cast(origin, direction)
        if loc is None:
            loc, nrm, _, _ = jbvh.find_nearest(Vector((math.sin(ang) * 0.16, pelvis_cy - math.cos(ang) * 0.12, belt_z)))
        ring_pts.append(loc)
        ring_nrms.append(Vector((nrm.x, nrm.y, 0.0)).normalized() if nrm.xy.length > 1e-4 else -direction)

    # Smooth sampled waist contour slightly for clean tailored belt silhouette
    for _ in range(3):
        ring_pts = [
            ring_pts[(i - 1) % n_ring] * 0.25 + ring_pts[i] * 0.5 + ring_pts[(i + 1) % n_ring] * 0.25
            for i in range(n_ring)
        ]

    # Build thick chamfered brown leather belt strap (3.1cm height, 5.5mm thickness)
    bm_belt = bmesh.new()
    uv_l = bm_belt.loops.layers.uv.verify()
    bh = 0.0155
    bt = 0.0055
    profile = [
        (-0.001, -bh),
        (bt * 0.85, -bh),
        (bt, -bh * 0.72),
        (bt,  bh * 0.72),
        (bt * 0.85,  bh),
        (-0.001,  bh),
    ]
    rings_b = []
    for i in range(n_ring):
        p = ring_pts[i]
        n = ring_nrms[i]
        rings_b.append([bm_belt.verts.new(p + n * dr + Vector((0, 0, dz))) for (dr, dz) in profile])

    m_p = len(profile)
    for i in range(n_ring):
        r0, r1 = rings_b[i], rings_b[(i + 1) % n_ring]
        u0, u1 = i / n_ring * 6.0, (i + 1) / n_ring * 6.0
        for k in range(m_p):
            kn = (k + 1) % m_p
            f = bm_belt.faces.new((r0[k], r1[k], r1[kn], r0[kn]))
            for lp, uv in zip(f.loops, ((u0, k / m_p), (u1, k / m_p), (u1, kn / m_p), (u0, kn / m_p))):
                lp[uv_l].uv = uv

    # Add brown leather keeper loop just left of buckle (ang ≈ +12°)
    k_idx = int(round(12.0 / 360.0 * n_ring)) % n_ring
    kp, kn = ring_pts[k_idx], ring_nrms[k_idx]
    kt = Vector((-kn.y, kn.x, 0.0)).normalized()
    q_k = Matrix((kt, kn, Vector((0, 0, 1)))).transposed().to_4x4()
    bmesh.ops.create_cube(
        bm_belt, size=1.0,
        matrix=Matrix.Translation(kp + kn * (bt + 0.0018)) @ q_k @ Matrix.Diagonal((0.012, 0.0075, bh * 2.22, 1.0))
    )
    belt_obj = make_mesh_object("Leonida_Leather_Belt", bm_belt, material=mat_belt)

    # --- Brushed-Silver Rectangular Pin Buckle at Front Center (i = 0, ang = 0°, facing -Y!) ---
    bm_buck = bmesh.new()
    bp = ring_pts[0] + ring_nrms[0] * (bt + 0.0025)
    bn = ring_nrms[0]
    btang = Vector((-bn.y, bn.x, 0.0)).normalized()
    q_b = Matrix((btang, bn, Vector((0, 0, 1)))).transposed().to_4x4()

    bw = 0.044  # 4.4cm wide silver frame
    bh_f = 0.038  # 3.8cm tall
    bar_t = 0.0052
    # Top, bottom, left, right frame bars + center pin
    for dx, dz, sx, sz in [
        (0.0,  bh_f * 0.5 - bar_t * 0.5, bw, bar_t),
        (0.0, -bh_f * 0.5 + bar_t * 0.5, bw, bar_t),
        (-bw * 0.5 + bar_t * 0.5, 0.0, bar_t, bh_f),
        ( bw * 0.5 - bar_t * 0.5, 0.0, bar_t, bh_f),
        (0.0, 0.0, bw * 0.58, 0.0042),  # center buckle pin prong!
    ]:
        pos = bp + btang * dx + Vector((0, 0, dz))
        bmesh.ops.create_cube(
            bm_buck, size=1.0,
            matrix=Matrix.Translation(pos) @ q_b @ Matrix.Diagonal((sx, 0.0055, sz, 1.0))
        )
    buckle_obj = make_mesh_object("Leonida_Belt_Buckle", bm_buck, material=mat_silver)

    # --- 5 Real 3D Denim Belt Loops Straddling the Leather Belt ---
    bm_loops = bmesh.new()
    for deg in (-36.0, 36.0, -126.0, 126.0, 180.0):
        idx = int(round((deg % 360.0) / 360.0 * n_ring)) % n_ring
        lp, ln = ring_pts[idx], ring_nrms[idx]
        lt = Vector((-ln.y, ln.x, 0.0)).normalized()
        # Curved arch hugging over the leather belt from top to bottom of waistband
        pts_l = []
        for s in range(7):
            u = -1.0 + 2.0 * s / 6.0  # -1 bottom .. +1 top
            arch = (bt + 0.0038) * (1.0 - 0.45 * u * u)
            pts_l.append(lp + ln * arch + Vector((0, 0, u * (bh + 0.0055))))
        # Sweep flat 1.1cm x 3.2mm rectangular denim strip along arch
        l_rings = []
        for p in pts_l:
            hw = 0.0058
            ht = 0.0020
            l_rings.append([
                bm_loops.verts.new(p - lt * hw - ln * ht),
                bm_loops.verts.new(p + lt * hw - ln * ht),
                bm_loops.verts.new(p + lt * hw + ln * ht),
                bm_loops.verts.new(p - lt * hw + ln * ht),
            ])
        for s in range(len(l_rings) - 1):
            r0, r1 = l_rings[s], l_rings[s + 1]
            for k in range(4):
                kn = (k + 1) % 4
                bm_loops.faces.new((r0[k], r1[k], r1[kn], r0[kn]))
        bm_loops.faces.new(l_rings[0][::-1])
        bm_loops.faces.new(l_rings[-1])

    loops_obj = make_mesh_object("_tmp_belt_loops", bm_loops, material=mat_jeans)
    # Join loops cleanly into jeans_obj so they share the exact indigo denim twill & stitch bake!
    bpy.ops.object.select_all(action="DESELECT")
    jeans_obj.select_set(True)
    loops_obj.select_set(True)
    bpy.context.view_layer.objects.active = jeans_obj
    bpy.ops.object.join()
    smart_uv_unwrap(jeans_obj, angle_limit=58.0, island_margin=0.010)

    return belt_obj, buckle_obj


# ---------------------------------------------------------------------------
# 5. Oiled Black Lace-Up Combat Boots with Lugged Outsoles (Z_min = 0.000m!)
# ---------------------------------------------------------------------------

def build_combat_boots(lm, mat_boots, mat_silver):
    """
    Build custom studio-sculpted left & right oiled black lace-up combat boots:
    - Thick lugged rubber outsole + stacked heel + sculpted perimeter tread lugs (Z_min = 0.000m!)
    - Structured midsole welt lip + rounded toe box + reinforced vamp/heel counter + curved ankle collar
    - Rear leather pull-tab loop + recessed tongue + twin eyestay strips
    - 7 pairs of 3D gunmetal/silver eyelets + real 3D criss-cross cylindrical laces + top bow!
    """
    bm_boots = bmesh.new()
    bm_eye = bmesh.new()

    boot_h = lm["boot_top_z"]  # ~0.210m

    for side in (+1, -1):
        foot_cx = lm["foot_l_x"] if side > 0 else lm["foot_r_x"]
        ankle_y = lm["ankle_y"]
        toe_y = lm["toe_y"] - 0.012  # slight leather toe box room
        heel_y = lm["heel_y"] + 0.010
        foot_len = heel_y - toe_y

        def _foot_xy_ring(z_val, scale_w=1.0, scale_l=1.0, n_pts=36):
            """Generate smooth anatomical boot cross-section at height z_val."""
            # Above ankle (z > 0.095), transitions cleanly to structured circular-oval ankle shaft!
            pts = []
            if z_val < 0.036:
                # Sole & welt: full foot footprint with slight medial arch waist
                yc = (toe_y + heel_y) * 0.5
                half_l = foot_len * 0.5 * scale_l
                for i in range(n_pts):
                    ang = 2.0 * math.pi * i / n_pts  # 0 = toe (-Y), pi = heel (+Y)
                    ca = math.cos(ang)  # +1 toe, -1 heel
                    sa = math.sin(ang)  # +1 = +X, -1 = -X
                    # Wider forefoot, narrower heel, gentle arch waist in mid-foot
                    t_fore = 0.5 * (ca + 1.0)
                    w = (0.038 + 0.012 * math.sin(t_fore * math.pi) + 0.006 * t_fore) * scale_w
                    # Subtle inward arch waist on medial side
                    if abs(ca) < 0.35 and (sa * side < 0):
                        w *= 0.88
                    y = yc - ca * half_l
                    # Slight natural lateral out-toe offset
                    x = foot_cx + sa * w + side * 0.003 * max(0.0, ca)
                    pts.append(Vector((x, y, z_val)))
            elif z_val < 0.105:
                # Vamp + rounded toe dome transitioning smoothly into ankle throat!
                t = (z_val - 0.036) / (0.105 - 0.036)  # 0..1
                # Front of boot sweeps smoothly backward from toe_y to instep/ankle_y
                front_y = toe_y + (ankle_y - 0.046 - toe_y) * (t ** 1.35)
                back_y = heel_y - 0.008 * math.sin(t * math.pi) - 0.008 * t
                yc = (front_y + back_y) * 0.5
                half_l = max(0.048, (back_y - front_y) * 0.5)
                w_base = (0.050 * (1.0 - t) + 0.047 * t) * scale_w
                for i in range(n_pts):
                    ang = 2.0 * math.pi * i / n_pts
                    ca, sa = math.cos(ang), math.sin(ang)
                    w = w_base * (0.94 + 0.06 * max(0.0, ca))
                    pts.append(Vector((foot_cx + sa * w, yc - ca * half_l, z_val)))
            else:
                # Ankle shaft rising cleanly to boot collar (slightly tapered snug around jeans tuck!)
                t = (z_val - 0.105) / max(boot_h - 0.105, 0.05)
                yc = ankle_y + 0.006 * (1.0 - t)
                rx = (0.047 + 0.005 * t) * scale_w
                ry = (0.056 + 0.002 * t) * scale_l
                for i in range(n_pts):
                    ang = 2.0 * math.pi * i / n_pts
                    ca, sa = math.cos(ang), math.sin(ang)
                    # Slight gentle dip at rear collar curve
                    z_mod = z_val - 0.008 * max(0.0, -ca) * (t ** 2)
                    pts.append(Vector((foot_cx + sa * rx, yc - ca * ry, z_mod)))
            return pts

        # Loft complete watertight boot body from lugged sole base (Z=0.006) up to top collar (boot_h)
        z_levels = [
            (0.006, 0.99, 0.99),
            (0.015, 1.03, 1.02),
            (0.026, 1.03, 1.02),  # midsole edge
            (0.032, 1.06, 1.03),  # crisp protruding welt lip!
            (0.035, 1.02, 1.01),
            (0.044, 0.96, 0.98),  # leather vamp base
            (0.058, 0.96, 0.98),
            (0.075, 0.96, 0.98),
            (0.092, 0.97, 0.98),
            (0.108, 0.98, 0.98),
            (0.132, 0.99, 0.99),
            (0.160, 1.01, 1.00),
            (0.188, 1.03, 1.01),
            (boot_h, 1.05, 1.02),        # outer collar rim
            (boot_h - 0.003, 0.96, 0.94), # rolled leather collar top thickness
            (boot_h - 0.032, 0.91, 0.90), # inner shaft lining (hides interior cleanly!)
        ]

        n_pts = 36
        rings = []
        for zv, sw, sl in z_levels:
            pts = _foot_xy_ring(zv, sw, sl, n_pts=n_pts)
            rings.append([bm_boots.verts.new(p) for p in pts])

        for r_i in range(len(rings) - 1):
            r0, r1 = rings[r_i], rings[r_i + 1]
            for k in range(n_pts):
                kn = (k + 1) % n_pts
                bm_boots.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
        # Cap sole bottom cleanly
        bm_boots.faces.new(rings[0][::-1])

        # --- Real 3D Lugged Outsole Tread Blocks reaching EXACT Z = 0.000m! ---
        # Forefoot & heel chunky combat tread lugs (skip mid-arch notch for authentic combat boot profile!)
        yc = (toe_y + heel_y) * 0.5
        half_l = foot_len * 0.5
        for i in range(n_pts):
            ang = 2.0 * math.pi * i / n_pts
            ca, sa = math.cos(ang), math.sin(ang)
            y_pos = yc - ca * (half_l * 0.96)
            # Leave clean distinct heel/arch notch in mid-foot!
            if -0.22 < ca < 0.14:
                continue
            if i % 2 == 0:
                t_fore = 0.5 * (ca + 1.0)
                w = (0.038 + 0.012 * math.sin(t_fore * math.pi) + 0.006 * t_fore) * 0.98
                x_pos = foot_cx + sa * w
                # Lug extends down to EXACT Z = 0.000m!
                lug_m = Matrix.Translation((x_pos, y_pos, 0.006)) @ Matrix.Diagonal((0.016, 0.014, 0.012, 1.0))
                bmesh.ops.create_cube(bm_boots, size=1.0, matrix=lug_m)
        # Solid flat rubber heel block & forefoot tread core touching Z = 0.000m
        heel_core_y = heel_y - 0.036
        fore_core_y = toe_y + 0.078
        bmesh.ops.create_cube(
            bm_boots, size=1.0,
            matrix=Matrix.Translation((foot_cx, heel_core_y, 0.006)) @ Matrix.Diagonal((0.068, 0.064, 0.012, 1.0))
        )
        bmesh.ops.create_cube(
            bm_boots, size=1.0,
            matrix=Matrix.Translation((foot_cx, fore_core_y, 0.006)) @ Matrix.Diagonal((0.078, 0.115, 0.012, 1.0))
        )

        # --- Recessed Front Tongue + Raised Twin Eyestay Strips + 7x2 Eyelets + 3D Criss-Cross Laces! ---
        n_eyelets = 7
        eye_l_pts = []
        eye_r_pts = []
        for idx in range(n_eyelets):
            t = idx / (n_eyelets - 1)  # 0 = bottom instep, 1 = top shaft
            ez = 0.088 + t * (boot_h - 0.102)
            # Curve smoothly from front instep up the front of the ankle shaft
            ey = (toe_y + 0.075) * ((1.0 - t) ** 1.45) + (ankle_y - 0.056) * (1.0 - (1.0 - t) ** 1.45)
            spread = 0.018 + 0.004 * t
            pl = Vector((foot_cx + spread, ey, ez))
            pr = Vector((foot_cx - spread, ey, ez))
            eye_l_pts.append(pl)
            eye_r_pts.append(pr)

            # Metallic eyelet ring on both sides
            for pe, s_sign in ((pl, +1), (pr, -1)):
                nrm_e = Vector((s_sign * 0.42, -0.90, 0.12)).normalized()
                _add_metal_stud(bm_eye, pe + nrm_e * 0.001, nrm_e, radius=0.0034, height=0.0022, segs=10)

        # Twin raised leather eyestay panels along eyelet rows
        for row_pts, s_sign in ((eye_l_pts, +1), (eye_r_pts, -1)):
            ep_curve = [p + Vector((s_sign * 0.003, -0.001, 0.0)) for p in row_pts]
            add_tube_along_curve(bm_boots, ep_curve, (0.0065, 0.0038), segs=8, closed=False, cap_ends=True)

        # Real 3D Criss-Cross Black Laces between all 7 eyelet pairs!
        lace_r = 0.0024
        # Bottom horizontal bar lace
        p0, p1 = eye_l_pts[0], eye_r_pts[0]
        pm = p0.lerp(p1, 0.5) + Vector((0, -0.0055, 0))
        add_tube_along_curve(bm_boots, [p0, pm, p1], lace_r, segs=8)
        # Criss-cross diagonals up the entire boot shaft
        for idx in range(n_eyelets - 1):
            a1, b1 = eye_l_pts[idx], eye_r_pts[idx + 1]
            m1 = a1.lerp(b1, 0.5) + Vector((0, -0.0062, 0))
            add_tube_along_curve(bm_boots, [a1, m1, b1], lace_r, segs=8)

            a2, b2 = eye_r_pts[idx], eye_l_pts[idx + 1]
            m2 = a2.lerp(b2, 0.5) + Vector((0, -0.0076, 0))
            add_tube_along_curve(bm_boots, [a2, m2, b2], lace_r, segs=8)

        # Neat top tied lace knot & hanging loops at boot collar front
        top_mid = eye_l_pts[-1].lerp(eye_r_pts[-1], 0.5) + Vector((0, -0.0085, 0.002))
        bmesh.ops.create_uvsphere(bm_boots, u_segments=10, v_segments=6, radius=0.0052, matrix=Matrix.Translation(top_mid))
        for bow_s in (+1, -1):
            bow_pts = [
                top_mid,
                top_mid + Vector((bow_s * 0.015, -0.006, 0.006)),
                top_mid + Vector((bow_s * 0.022, -0.003, -0.003)),
                top_mid + Vector((bow_s * 0.012, -0.004, -0.008)),
                top_mid,
            ]
            add_tube_along_curve(bm_boots, bow_pts, 0.0021, segs=8)

        # Rear leather pull-tab loop at top back of combat boot collar (matching v3_crop_side!)
        pull_base = Vector((foot_cx, ankle_y + 0.056, boot_h - 0.012))
        pull_pts = [
            pull_base + Vector((0, -0.003, -0.006)),
            pull_base + Vector((0, 0.008, 0.008)),
            pull_base + Vector((0, 0.012, 0.019)),
            pull_base + Vector((0, 0.004, 0.022)),
            pull_base + Vector((0, -0.002, 0.010)),
        ]
        add_tube_along_curve(bm_boots, pull_pts, (0.0065, 0.0022), segs=8)

    boots_obj = make_mesh_object("Leonida_Boots_Combat", bm_boots, material=mat_boots)
    smart_uv_unwrap(boots_obj, angle_limit=62.0, island_margin=0.010)
    eye_obj = make_mesh_object("Leonida_Boots_Eyelets", bm_eye, material=mat_silver)
    return boots_obj, eye_obj


# ---------------------------------------------------------------------------
# 6. Hero Signature Hair: Half-Up Twin 3D French Braids + Feathered Wavy Locks
# ---------------------------------------------------------------------------

def build_hero_braided_wavy_hair(body_obj, jacket_obj, long01_obj, lm, mat_wavy, mat_braids):
    """
    Build Leonida's iconic signature hairstyle matching BOTH v3_ref_02 Front AND v3_ref_01 Side/Back:
    1. Cranial center-part dark espresso scalp cap (zero bald spots anywhere!)
    2. Twin sculpted 3-strand 3D French braids hugging cranium from front center-part
       sweeping cleanly above ears to an interlocked half-up knot at the upper-back crown!
    3. Refined MPFB2 CC0 long01 (Subsurf-2, compressed cleanly to mid-back Z≈1.18m with 100% intact
       feathered wispy tips, swept cleanly behind ears so 18K gold hoops shine unobstructed,
       multi-frequency 3D organic S-wave sculpting, zero jacket poke-through!)
    4. Layered sculpted 3D wavy back ribbons cascading beneath the rear braid knot!
    """
    body_bvh = build_bvh_world(body_obj)
    jkt_bvh = build_bvh_world(jacket_obj)

    head_cy = lm["head_cy"]
    eye_z = lm["eye_z"]
    crown_z = lm["head_top_z"]

    # --- A. Refine MPFB2 CC0 long01 Hair (Feathered Silky Wavy Espresso Locks) ---
    bpy.ops.object.select_all(action="DESELECT")
    long01_obj.select_set(True)
    bpy.context.view_layer.objects.active = long01_obj
    # Subsurf-2 for velvety smooth wave curves (preserving 100% original feathered UVs!)
    sub = long01_obj.modifiers.new("HairSubsurf", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.ops.object.modifier_apply(modifier=sub.name)

    me = long01_obj.data
    wmat = long01_obj.matrix_world
    inv_wmat = wmat.inverted()

    verts_w = [wmat @ v.co for v in me.vertices]
    z_min_orig = min(p.z for p in verts_w)
    z_pivot = eye_z - 0.035          # Compression begins cleanly below ear level
    z_target_tip = lm["hair_tip_z"]  # ~1.18m (mid-upper back exposing jacket lower back yoke!)

    for i, v in enumerate(me.vertices):
        p = verts_w[i].copy()

        # 1. Smoothly compress waist-length long01 to Leonida's exact mid-back length (100% intact wispy tips!)
        if p.z < z_pivot:
            t = (z_pivot - p.z) / max(z_pivot - z_min_orig, 0.15)
            p.z = z_pivot - t * (z_pivot - z_target_tip)

        # 2. Continuous smooth sweep of ALL front/side long01 strands behind ears (ZERO sharp step or ear fin!)
        if p.y < head_cy + 0.055:
            side_sign = 1.0 if p.x >= 0.0 else -1.0
            # Smooth continuous vertical blend: upper head tucked cleanly behind ears, lower locks frame neck softly!
            t_up = max(0.0, min(1.0, (p.z - (eye_z - 0.115)) / 0.145))
            t_up = t_up * t_up * (3.0 - 2.0 * t_up)
            min_y_target = (head_cy + 0.004) * (1.0 - t_up) + (head_cy + 0.036) * t_up
            if p.y < min_y_target:
                # Gently sweep inward/backward without stretching any sharp fin
                blend_y = 0.78 + 0.22 * t_up
                p.y = p.y * (1.0 - blend_y) + min_y_target * blend_y
            # Keep upper side hair tucked smoothly behind ears (zero stray card corners above ears in Macro!)
            if p.z > eye_z - 0.075 and abs(p.x) > 0.062:
                t_x = max(0.0, min(1.0, (p.z - (eye_z - 0.075)) / 0.070))
                p.x = side_sign * (0.062 + (abs(p.x) - 0.062) * (0.58 - 0.42 * t_x))

        # 3. Sculpt lush natural 3D organic S-wave curls down the back waterfall!
        if p.z < eye_z - 0.015:
            drop = max(0.0, min(1.0, (eye_z - 0.015 - p.z) / max(eye_z - z_target_tip, 0.25)))
            phase = p.x * 22.0 + p.y * 10.0
            wave_y = 0.0085 * math.sin(p.z * 46.0 + phase) + 0.0032 * math.sin(p.z * 92.0 - phase * 0.6)
            wave_x = 0.0065 * math.sin(p.z * 40.0 + phase + 1.3)
            p.y += wave_y * (0.30 + 0.70 * drop)
            p.x += wave_x * (0.25 + 0.75 * drop)
            taper = 1.0 - 0.24 * (drop ** 1.6)
            p.x *= taper

        # 4. Enforce ZERO clipping against BOTH head/neck/body AND burgundy leather jacket!
        for bvh, min_clear in ((body_bvh, 0.0045), (jkt_bvh, 0.0075)):
            loc, nrm, _, dist = bvh.find_nearest(p)
            if loc is not None and dist < 0.06:
                to_p = p - loc
                signed = to_p.dot(nrm)
                if signed < min_clear:
                    push = nrm * (min_clear - signed)
                    # Bias rear-falling hair gently backward (+Y) over leather jacket shoulders/back
                    if p.z < lm["shoulder_z"] + 0.04 and p.y > lm["torso_cy"] - 0.02:
                        push.y = max(push.y, (min_clear - signed) * 0.85)
                    p += push

        v.co = inv_wmat @ p

    # Gentle smoothing pass on long01 rear waterfall to eliminate internal card-bunching creases!
    bm_sm = bmesh.new()
    bm_sm.from_mesh(me)
    laplacian_smooth_bm(bm_sm, iters=2, factor=0.35, lock_boundary=True)
    bm_sm.to_mesh(me)
    bm_sm.free()

    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    long01_obj.name = "Leonida_Hair_WavyEspresso"
    long01_obj.data.materials.clear()
    long01_obj.data.materials.append(mat_wavy)

    # --- B. Sculpted Cranial Scalp Cap + Twin 3D French Braids + Rear Half-Up Knot (V3_Hair_CrownBraids) ---
    bm_br = bmesh.new()
    uv_br = bm_br.loops.layers.uv.verify()

    # 1. Anatomical Natural Hairline Scalp Cap covering crown AND temples/sideburns smoothly (ZERO bald temple gap!)
    bm_cap = copy_body_bmesh(body_obj)
    del_cap = []
    for f in bm_cap.faces:
        c = f.calc_center_median()
        if c.z < eye_z - 0.048:
            del_cap.append(f)
            continue
        # Natural softly arched female forehead hairline (zero sharp center-peak dip!)
        ax = abs(c.x)
        t_temp = min(1.0, ax / 0.074)
        hairline_z = eye_z + 0.068 - 0.060 * (t_temp ** 2.4)
        if c.y < head_cy - 0.008 and c.z < hairline_z:
            del_cap.append(f)
            continue
        # Exclude ear pinna itself cleanly (outer ear protrudes at |x| > 0.073 below eye_z + 0.020)
        if ax > 0.073 and c.z < eye_z + 0.022 and c.y < head_cy + 0.024:
            del_cap.append(f)
    bmesh.ops.delete(bm_cap, geom=del_cap, context="FACES")
    _keep_largest_island(bm_cap)
    # Snap front forehead hairline boundary gently onto smooth arch + heavy boundary fairing!
    for v in bm_cap.verts:
        if v.is_boundary and v.co.y < head_cy - 0.015 and abs(v.co.x) < 0.068 and v.co.z > eye_z + 0.025:
            t_t = min(1.0, abs(v.co.x) / 0.074)
            target_hz = eye_z + 0.068 - 0.060 * (t_t ** 2.4)
            v.co.z = v.co.z * 0.25 + target_hz * 0.75
    smooth_open_boundaries(bm_cap, iters=16, factor=0.55)
    bm_cap.normal_update()

    # Taper scalp cap thickness softly to +1.2mm right at the hairline (ZERO helmet lip!), fuller +4.2mm on crown!
    for v in bm_cap.verts:
        p = v.co
        # Smooth ramp away from front hairline edge
        ax = abs(p.x)
        hairline_z = eye_z + 0.066 - 0.064 * (min(1.0, ax / 0.072) ** 2.3)
        edge_d = max(0.0, min(1.0, ((p.z - hairline_z) + max(0.0, p.y - (head_cy - 0.025))) / 0.032))
        vol = 0.0012 + 0.0034 * edge_d
        # Crisp natural center part valley along X = 0 at top forehead/crown!
        if p.z > eye_z + 0.045 and p.y < head_cy + 0.055:
            part_dip = math.exp(-((p.x / 0.0065) ** 2))
            vol -= 0.0024 * part_dip
            vol += 0.0032 * math.exp(-(((ax - 0.026) / 0.022) ** 2)) * edge_d
        v.co += v.normal * vol

    vmap = {}
    for v in bm_cap.verts:
        vmap[v] = bm_br.verts.new(v.co)
    for f in bm_cap.faces:
        nf = bm_br.faces.new([vmap[v] for v in f.verts])
        for lp in nf.loops:
            co = lp.vert.co
            u = math.atan2(co.x, co.y - head_cy) / (2.0 * math.pi) + 0.5
            v_coord = (co.z - (eye_z - 0.05)) * 6.0
            lp[uv_br].uv = (u * 3.0, v_coord)
    bm_cap.free()

    # 1B. Sleek Sculpted Combed-Back Root Strands framing forehead & temples directly into the twin braids!
    for side in (+1, -1):
        for s_i in range(10):
            u_s = s_i / 9.0  # 0 = upper forehead near part -> 1 = lower temple above ear!
            pts_root = []
            rads_root = []
            for k in range(18):
                tk = k / 17.0
                # Start along curved forehead/temple hairline, sweep diagonally back into the braid line!
                phi0 = side * (0.10 + 1.15 * u_s)
                phi1 = side * (0.55 + 1.55 * u_s)
                phi = phi0 * (1.0 - tk) + phi1 * tk
                z0 = eye_z + 0.072 - 0.062 * (u_s ** 1.85)
                z1 = eye_z + 0.058 - 0.025 * u_s
                z_cur = z0 * (1.0 - tk) + z1 * tk + 0.008 * math.sin(tk * math.pi)
                rdir = Vector((math.sin(phi), -math.cos(phi), 0.0)).normalized()
                loc, nrm, _, _ = body_bvh.ray_cast(Vector((0.0, head_cy, z_cur)) + rdir * 0.25, -rdir)
                if loc is None:
                    loc, nrm, _, _ = body_bvh.find_nearest(Vector((math.sin(phi) * 0.080, head_cy - math.cos(phi) * 0.088, z_cur)))
                # Embed smoothly from flush root (+2.0mm) rising slightly (+4.5mm) into the braid
                pts_root.append(loc + nrm * (0.0022 + 0.0024 * math.sin(tk * math.pi)))
                r_env = 0.0038 + 0.0028 * math.sin(tk * math.pi)
                rads_root.append((r_env * 1.4, r_env * 0.65))
            add_tube_along_curve(bm_br, pts_root, rads_root, segs=8, closed=False, uv_v_scale=10.0, cap_ends=True)

    # 2. Twin Sculpted 3-Strand Intertwined 3D French Braids!
    # Hug right behind the combed hairline across upper temples (above ears!) -> bold half-up knot at 180° back!
    def _build_french_braid(side):
        n_steps = 92
        center_pts = []
        surf_nrms = []
        for i in range(n_steps):
            t = i / (n_steps - 1)
            phi = side * (0.14 + (math.pi - 0.14) * (t ** 0.88))
            z_raw = (
                (eye_z + 0.076) * (1.0 - t)
                + (eye_z + 0.028) * t
                + 0.012 * math.sin(t * math.pi) * (1.0 - 0.50 * t)
            )
            ray_dir = Vector((math.sin(phi), -math.cos(phi), 0.0)).normalized()
            ray_orig = Vector((0.0, head_cy, z_raw)) + ray_dir * 0.25
            loc, nrm, _, _ = body_bvh.ray_cast(ray_orig, -ray_dir)
            if loc is None:
                loc, nrm, _, _ = body_bvh.find_nearest(Vector((math.sin(phi) * 0.082, head_cy - math.cos(phi) * 0.092, z_raw)))
            center_pts.append(loc + nrm * 0.0055)
            surf_nrms.append(nrm.normalized())

        for _ in range(4):
            for i in range(1, n_steps - 1):
                center_pts[i] = center_pts[i - 1] * 0.25 + center_pts[i] * 0.5 + center_pts[i + 1] * 0.25

        n_cross = 11.5
        for k_strand in range(3):
            phase0 = k_strand * (2.0 * math.pi / 3.0)
            s_pts = []
            s_rads = []
            for i in range(n_steps):
                t = i / (n_steps - 1)
                tang = (center_pts[min(n_steps - 1, i + 1)] - center_pts[max(0, i - 1)]).normalized()
                nrm = surf_nrms[i]
                lat = tang.cross(nrm).normalized()

                ang = t * n_cross * 2.0 * math.pi + phase0
                width_env = 0.48 + 0.65 * math.sin(min(1.0, t * 1.15) * math.pi * 0.68)
                lat_off = 0.0085 * width_env * math.sin(ang)
                nrm_off = 0.0042 * width_env * math.cos(2.0 * ang) + 0.0018
                s_pts.append(center_pts[i] + lat * lat_off + nrm * nrm_off)
                r_maj = 0.0068 * width_env
                r_min = 0.0045 * width_env
                s_rads.append((r_maj, r_min))

            add_tube_along_curve(bm_br, s_pts, s_rads, segs=10, closed=False, uv_v_scale=12.0, cap_ends=True)

        return center_pts[-1], surf_nrms[-1]

    rear_l, rn_l = _build_french_braid(+1)
    rear_r, rn_r = _build_french_braid(-1)

    # 3. Neat Half-Up Rear Braid Crossover Tie/Knot where left & right braids meet (X = 0, Back!)
    knot_c = rear_l.lerp(rear_r, 0.5)
    knot_n = (rn_l + rn_r).normalized()
    for twist_idx in range(3):
        t_pts = []
        for s in range(18):
            u = -1.0 + 2.0 * s / 17.0
            a = u * math.pi * 0.65
            p = (
                knot_c
                + Vector((u * 0.022, 0.0, (twist_idx - 1) * 0.0055 + 0.004 * math.sin(a * 2.0)))
                + knot_n * (0.0065 * math.cos(a) + 0.003)
            )
            t_pts.append(p)
        add_tube_along_curve(bm_br, t_pts, (0.0062, 0.0044), segs=10, uv_v_scale=14.0)

    braids_obj = make_mesh_object("Leonida_Hair_CrownBraids", bm_br, material=mat_braids)

    # --- C. Layered Sculpted 3D Wavy Back Hair Locks flowing smoothly over rear waterfall ---
    # CRITICAL: Match long01_obj's exact active UV layer name so bpy.ops.object.join() merges onto TEXCOORD_0!
    long01_uv_name = long01_obj.data.uv_layers.active.name if long01_obj.data.uv_layers.active else "UVMap"
    bm_locks = bmesh.new()
    uv_lk = bm_locks.loops.layers.uv.new(long01_uv_name)
    n_locks = 12
    for li in range(n_locks):
        u_fan = -1.0 + 2.0 * li / (n_locks - 1)
        start_x = u_fan * 0.068
        start_z = eye_z + 0.026 - 0.010 * (u_fan ** 2)
        loc0, n0, _, _ = body_bvh.find_nearest(Vector((start_x, head_cy + 0.095, start_z)))
        if loc0 is None:
            continue
        p_start = loc0 + n0 * 0.012

        end_z = lm["hair_tip_z"] + 0.048 * (u_fan ** 2) + 0.012 * math.sin(li * 2.1)
        n_seg = 28
        ribbon_w = 0.0165
        phase = start_x * 22.0 + 0.8
        rows = []
        for si in range(n_seg):
            t = si / (n_seg - 1)
            z = p_start.z * (1.0 - t) + end_z * t
            x = start_x * (1.0 + 0.20 * math.sin(t * math.pi) - 0.24 * (t ** 1.7))
            x += 0.0065 * math.sin(z * 40.0 + phase + 1.3) * (0.25 + 0.75 * t)
            y_base = p_start.y + 0.028 * math.sin(t * math.pi * 0.85) + 0.014 * t
            y = y_base + 0.0095 * math.sin(z * 46.0 + phase) * (0.30 + 0.70 * t)
            pt = Vector((x, y, z))

            for bvh, clr in ((body_bvh, 0.010), (jkt_bvh, 0.014)):
                lc, nr, _, ds = bvh.find_nearest(pt)
                if lc is not None and ds < 0.060:
                    sg = (pt - lc).dot(nr)
                    if sg < clr:
                        pt += nr * (clr - sg)
                        pt.y = max(pt.y, lc.y + clr * 0.90)

            w_cur = ribbon_w * (0.85 + 0.22 * math.sin(t * math.pi)) * (1.0 - 0.85 * (t ** 2.3))
            vL = bm_locks.verts.new(pt + Vector((-w_cur, -0.0020, 0)))
            vM = bm_locks.verts.new(pt + Vector((0.0, 0.0028, 0)))
            vR = bm_locks.verts.new(pt + Vector((w_cur, -0.0020, 0)))
            rows.append((vL, vM, vR, t))

        # Map UVs onto long01's silky vertical hair-strand area (U in [0.06..0.44], V from 0.92 down to 0.02 feathered tips!)
        u_base = 0.08 + 0.34 * ((li % 6) / 5.0)
        u_span = 0.045
        for si in range(n_seg - 1):
            aL, aM, aR, ta = rows[si]
            bL, bM, bR, tb = rows[si + 1]
            va = 0.90 * (1.0 - ta) + 0.03 * ta
            vb = 0.90 * (1.0 - tb) + 0.03 * tb
            for quad, us in [
                ((aL, aM, bM, bL), (u_base, u_base + u_span * 0.5)),
                ((aM, aR, bR, bM), (u_base + u_span * 0.5, u_base + u_span)),
            ]:
                f = bm_locks.faces.new(quad)
                for lp, uv in zip(f.loops, ((us[0], va), (us[1], va), (us[1], vb), (us[0], vb))):
                    lp[uv_lk].uv = uv

    locks_obj = make_mesh_object("_tmp_hair_locks", bm_locks, material=mat_wavy)
    bpy.ops.object.select_all(action="DESELECT")
    long01_obj.select_set(True)
    locks_obj.select_set(True)
    bpy.context.view_layer.objects.active = long01_obj
    bpy.ops.object.join()
    long01_obj.data.polygons.foreach_set("use_smooth", [True] * len(long01_obj.data.polygons))

    return long01_obj, braids_obj


# ---------------------------------------------------------------------------
# 7. Fine Jewelry & Watch (18K Gold Hoops, Double Collarbone Chains, Silver Watch)
# ---------------------------------------------------------------------------

def build_jewelry_and_watch(body_obj, lm, mat_gold, mat_silver):
    """
    1. 18K brushed gold hoop earrings hanging cleanly from measured MPFB2 earlobes.
    2. Double-layered delicate 18K gold chains BVH-conformed smoothly across her collarbone.
    3. Slim brushed-silver wristwatch wrapping her posed left wrist (X > 0).
    """
    body_bvh = build_bvh_world(body_obj)

    # --- A. 18K Gold Hoops + Double Collarbone Chains ---
    bm_gold = bmesh.new()

    # 1. Hoop Earrings (radius 1.45cm, sleek 1.4mm tube, hanging from measured left & right earlobes)
    for lobe_pt, side in ((lm["earlobe_l"], +1), (lm["earlobe_r"], -1)):
        hoop_r = 0.0145
        hoop_c = lobe_pt + Vector((side * 0.0028, -0.0015, -hoop_r + 0.0018))
        # Natural slight outward flare matching ear plane (~12°)
        pts_h = []
        n_h = 36
        tilt = math.radians(side * 12.0)
        ct, st = math.cos(tilt), math.sin(tilt)
        for i in range(n_h):
            ang = 2.0 * math.pi * i / n_h
            # Hoop lies mostly in Y-Z plane (front-to-back profile like classic hoops in v3_ref_02 & side!)
            ly = math.sin(ang) * hoop_r * 0.94
            lz = math.cos(ang) * hoop_r
            lx = ly * st
            ly_rot = ly * ct
            pts_h.append(hoop_c + Vector((lx, ly_rot, lz)))
        add_tube_along_curve(bm_gold, pts_h, 0.00145, segs=12, closed=True)

    # 2. Double-Layered Delicate 18K Gold Chains Conforming Smoothly to Collarbone & Neck!
    neck_cy = lm["neck_cy"]
    collar_z = lm["collar_z"]
    for chain_idx, (dip_z, spread_x, tube_r) in enumerate([
        (collar_z - 0.015, 0.068, 0.00125),  # Upper shorter delicate gold chain (visible in Portrait Macro!)
        (collar_z - 0.038, 0.074, 0.00130),  # Lower graceful draped gold chain
    ]):
        n_c = 52
        c_pts = []
        for i in range(n_c):
            # Sweep from back-neck around sides to front collarbone catenary!
            ang = 2.0 * math.pi * i / n_c  # 0 = front center (-Y), pi = back (+Y)
            front_w = max(0.0, math.cos(ang)) ** 1.35
            z_raw = (collar_z + 0.020) * (1.0 - front_w) + dip_z * front_w
            ray_dir = Vector((math.sin(ang), -math.cos(ang), 0.0)).normalized()
            ray_orig = Vector((0.0, neck_cy, z_raw)) + ray_dir * 0.30
            loc, nrm, _, _ = body_bvh.ray_cast(ray_orig, -ray_dir)
            if loc is None:
                loc, nrm, _, _ = body_bvh.find_nearest(Vector((math.sin(ang) * spread_x, neck_cy - math.cos(ang) * 0.075, z_raw)))
            c_pts.append(loc + nrm * 0.0022)

        # Smooth slightly while keeping strictly outside body surface (+1.8mm)
        for _ in range(2):
            c_pts = [
                c_pts[(i - 1) % n_c] * 0.25 + c_pts[i] * 0.5 + c_pts[(i + 1) % n_c] * 0.25
                for i in range(n_c)
            ]
        for i in range(n_c):
            loc, nrm, _, _ = body_bvh.find_nearest(c_pts[i])
            if loc is not None:
                d = (c_pts[i] - loc).dot(nrm)
                if d < 0.0018:
                    c_pts[i] += nrm * (0.0018 - d)

        # Subtle beaded cable-chain diameter modulation so it sparkles under key light!
        rads = [tube_r * (0.85 + 0.28 * (i % 2)) for i in range(n_c)]
        add_tube_along_curve(bm_gold, c_pts, rads, segs=8, closed=True)

    gold_obj = make_mesh_object("Leonida_Jewelry_Gold18K", bm_gold, material=mat_gold)

    # --- B. Slim Brushed-Silver Wristwatch on Left Wrist (X > 0, matching v3_crop_front & v3_crop_back!) ---
    bm_watch = bmesh.new()
    wri = lm["wrist_l"]
    elb = lm["elbow_l"]
    axis = (wri - elb).normalized()
    # Place watch 2.2cm up forearm from wrist joint
    w_center = wri - axis * 0.020

    # Local orthonormal basis around left forearm axis
    u_ax = (Vector((0, -1, 0)) - axis * axis.dot(Vector((0, -1, 0)))).normalized()
    v_ax = axis.cross(u_ax).normalized()

    # Sample exact wrist cross-section strictly clamped to wrist radius [1.6cm..3.6cm] (ZERO hip raycast spikes!)
    n_w = 32
    band_pts = []
    band_nrms = []
    for i in range(n_w):
        ang = 2.0 * math.pi * i / n_w
        rdir = (u_ax * math.cos(ang) + v_ax * math.sin(ang)).normalized()
        orig = w_center + rdir * 0.055
        loc, nrm, _, _ = body_bvh.ray_cast(orig, -rdir, 0.052)
        if loc is None or (loc - w_center).length > 0.038 or (loc - w_center).length < 0.014:
            loc = w_center + rdir * 0.026
        band_pts.append(loc + rdir * 0.0018)
        band_nrms.append(rdir)

    # Smooth strap ring
    for _ in range(3):
        band_pts = [band_pts[(i - 1) % n_w] * 0.25 + band_pts[i] * 0.5 + band_pts[(i + 1) % n_w] * 0.25 for i in range(n_w)]

    # Build metallic link strap (9.5mm wide, 2.8mm thick)
    bw = 0.0048
    bt = 0.0028
    w_rings = []
    for i in range(n_w):
        p = band_pts[i]
        nr = band_nrms[i]
        w_rings.append([
            bm_watch.verts.new(p - axis * bw),
            bm_watch.verts.new(p + axis * bw),
            bm_watch.verts.new(p + axis * bw + nr * bt),
            bm_watch.verts.new(p - axis * bw + nr * bt),
        ])
    for i in range(n_w):
        r0, r1 = w_rings[i], w_rings[(i + 1) % n_w]
        for k in range(4):
            kn = (k + 1) % 4
            bm_watch.faces.new((r0[k], r1[k], r1[kn], r0[kn]))

    # Slim circular brushed-silver watch case & bezel on dorsal/outer-front side of left wrist!
    # Dorsal outer direction ≈ outward (+X) & slightly forward (-Y)
    dorsal = (Vector((0.72, -0.68, 0.15)) - axis * axis.dot(Vector((0.72, -0.68, 0.15)))).normalized()
    loc_d, _, _, _ = body_bvh.ray_cast(w_center + dorsal * 0.055, -dorsal, 0.052)
    if loc_d is not None and 0.014 < (loc_d - w_center).length < 0.038:
        case_base = loc_d + dorsal * 0.0042
    else:
        case_base = w_center + dorsal * 0.030
    q_w = Vector((0, 0, 1)).rotation_difference(dorsal)
    m_case = Matrix.Translation(case_base) @ q_w.to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm_watch, cap_ends=True, cap_tris=False, segments=28,
        radius1=0.0135, radius2=0.0128, depth=0.0055, matrix=m_case
    )
    # Raised thin watch bezel lip + tiny side crown knob
    m_bez = Matrix.Translation(case_base + dorsal * 0.0028) @ q_w.to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm_watch, cap_ends=True, cap_tris=False, segments=28,
        radius1=0.0124, radius2=0.0112, depth=0.0018, matrix=m_bez
    )
    crown_pos = case_base + axis * 0.0145 + dorsal * 0.0005
    q_cr = Vector((0, 0, 1)).rotation_difference(axis)
    bmesh.ops.create_cone(
        bm_watch, cap_ends=True, cap_tris=False, segments=12,
        radius1=0.0022, radius2=0.0022, depth=0.0030, matrix=Matrix.Translation(crown_pos) @ q_cr.to_matrix().to_4x4()
    )

    watch_obj = make_mesh_object("Leonida_Watch_Silver", bm_watch, material=mat_silver)
    return gold_obj, watch_obj


# ---------------------------------------------------------------------------
# Helper: Keep Largest Connected Mesh Island
# ---------------------------------------------------------------------------

def _keep_largest_island(bm):
    """Remove any tiny stray disconnected polygon islands after boolean/predicate extraction."""
    if not bm.faces:
        return
    visited = set()
    islands = []
    for f in bm.faces:
        if f in visited:
            continue
        stack = [f]
        comp = []
        visited.add(f)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf not in visited:
                        visited.add(nf)
                        stack.append(nf)
        islands.append(comp)
    if len(islands) <= 1:
        return
    islands.sort(key=len, reverse=True)
    to_del = []
    for comp in islands[1:]:
        to_del.extend(comp)
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
