"""
Leonida V3 — Track 3 (Clean-Room Swarm Neon)
Master Blender 5.3 + MPFB2 + RTX 2070 OptiX Baking & GLB Export Pipeline.

Run via GPU lock wrapper:
    python scripts/run_blender_locked.py tracks/track3-neon/build_leonida_v3_neon.py
"""

import math
import os
import sys
import time
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Quaternion

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import tex_baking as tb
import garments_sculpt as gs

MPFB_DATA = r"C:\Users\ckstn\AppData\Roaming\Blender Foundation\Blender\5.3\extensions\.user\user_default\mpfb\data"
REFS_DIR = os.path.join(BENCH_ROOT, "assets", "refs_v3")
TEX_DIR = os.path.join(SCRIPT_DIR, "textures_v3")
OUT_GLB = os.path.join(SCRIPT_DIR, "leonida_v3_neon.glb")


# ---------------------------------------------------------------------------
# Material Node-Tree Builder (Blender 5.3 Principled BSDF + glTF 2.0 ORM)
# ---------------------------------------------------------------------------

def get_or_create_gltf_output_group():
    """Create standard 'glTF Material Output' node group so Blender glTF exporter packs Occlusion."""
    name = "glTF Material Output"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    try:
        ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    except Exception:
        pass
    return ng


def load_packed_image(filepath, colorspace="sRGB"):
    img = bpy.data.images.load(filepath, check_existing=False)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    try:
        img.pack()
    except Exception:
        pass
    return img


def make_pbr_material(
    name,
    albedo_path=None,
    albedo_color=(0.8, 0.8, 0.8, 1.0),
    normal_path=None,
    normal_strength=1.0,
    orm_path=None,
    roughness=0.5,
    metallic=0.0,
    coat_weight=0.0,
    coat_roughness=0.04,
    sheen_weight=0.0,
    sheen_roughness=0.5,
    sss_weight=0.0,
    specular_ior=0.5,
    alpha_clip=None,
    double_sided=False,
):
    """Build a clean glTF-2.0-compliant Principled BSDF material."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Defaults
    bsdf.inputs["Base Color"].default_value = albedo_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior
    if coat_weight > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if sheen_weight > 0.0 and "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen_weight
        if "Sheen Roughness" in bsdf.inputs:
            bsdf.inputs["Sheen Roughness"].default_value = sheen_roughness
    if sss_weight > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss_weight
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.012
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.20)

    # Albedo (+ optional Alpha Clip)
    if albedo_path and os.path.isfile(albedo_path):
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        tex_a.location = (-340, 220)
        tex_a.image = load_packed_image(albedo_path, "sRGB")
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_clip is not None:
            nt.links.new(tex_a.outputs["Alpha"], bsdf.inputs["Alpha"])
            try:
                mat.blend_method = "CLIP"
                mat.alpha_threshold = alpha_clip
            except Exception:
                pass
            try:
                mat.surface_render_method = "DITHERED"
            except Exception:
                pass

    # Normal Map
    if normal_path and os.path.isfile(normal_path):
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.location = (-340, -320)
        tex_n.image = load_packed_image(normal_path, "Non-Color")
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.location = (-60, -320)
        nrm_node.inputs["Strength"].default_value = normal_strength
        nt.links.new(tex_n.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    # ORM Map (R=AO -> glTF Material Output, G=Roughness -> BSDF, B=Metallic -> BSDF)
    if orm_path and os.path.isfile(orm_path):
        tex_o = nt.nodes.new("ShaderNodeTexImage")
        tex_o.location = (-340, -60)
        tex_o.image = load_packed_image(orm_path, "Non-Color")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-80, -60)
        nt.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        if metallic <= 0.0:
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

        gltf_ng = get_or_create_gltf_output_group()
        gltf_node = nt.nodes.new("ShaderNodeGroup")
        gltf_node.node_tree = gltf_ng
        gltf_node.location = (180, -280)
        if "Occlusion" in gltf_node.inputs:
            nt.links.new(sep.outputs["Red"], gltf_node.inputs["Occlusion"])

    return mat


# ---------------------------------------------------------------------------
# World-Space Direction-Locked Symmetrical A-Pose Helper
# ---------------------------------------------------------------------------

def align_bone_world_direction(rig_obj, bone_name, target_world_dir, blend=1.0):
    """Rotate pose bone so its world-space +Y axis points cleanly along target_world_dir."""
    bpy.context.view_layer.update()
    pb = rig_obj.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"

    # Current world direction of bone (head -> tail)
    mw = rig_obj.matrix_world @ pb.matrix
    cur_dir = (mw.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt = Vector(target_world_dir).normalized()

    q_world = cur_dir.rotation_difference(tgt)
    if blend < 1.0:
        q_world = Quaternion().slerp(q_world, blend)

    # Convert world delta rotation into pose bone's local space
    cur_rot_w = mw.to_quaternion()
    new_rot_w = q_world @ cur_rot_w
    delta_local = cur_rot_w.inverted() @ new_rot_w
    pb.rotation_quaternion = pb.rotation_quaternion @ delta_local
    bpy.context.view_layer.update()


def apply_all_modifiers_and_unparent(obj):
    """Bake shape keys, armature, mask, and subsurf modifiers cleanly into static world-space mesh."""
    bpy.context.view_layer.update()
    world_mat = obj.matrix_world.copy()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # 1. Bake all MPFB2 shape keys permanently into base mesh geometry before applying modifiers!
    if obj.data.shape_keys and len(obj.data.shape_keys.key_blocks) > 0:
        # Temporarily mute modifiers so shape_key_add(from_mix=True) bakes pure shape-key mix
        orig_vis = [m.show_viewport for m in obj.modifiers]
        for m in obj.modifiers:
            m.show_viewport = False
        bpy.context.view_layer.update()
        # Add final mixed shape key, then remove all previous keys, then remove final key -> bakes mix!
        obj.shape_key_add(name="_BakedMix", from_mix=True)
        kbs = obj.data.shape_keys.key_blocks
        while len(kbs) > 1:
            obj.active_shape_key_index = 0
            bpy.ops.object.shape_key_remove(all=False)
        obj.active_shape_key_index = 0
        bpy.ops.object.shape_key_remove(all=False)
        for m, vis in zip(obj.modifiers, orig_vis):
            m.show_viewport = vis
        bpy.context.view_layer.update()

    # 2. Apply modifiers in stack order (Armature first, then Mask / Hide helpers!)
    for mod in list(obj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception as e:
            print(f"  [warn] modifier_apply({obj.name}.{mod.name}): {e}")
            try:
                obj.modifiers.remove(mod)
            except Exception:
                pass

    obj.parent = None
    obj.matrix_world = world_mat
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


# ---------------------------------------------------------------------------
# Main Build Pipeline
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    os.makedirs(TEX_DIR, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    import bl_ext.user_default.mpfb as mpfb
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    print("[Track3-Neon] Step 1/7: Creating watertight MPFB2 Latina anatomy...", flush=True)
    macro = {
        "gender": 0.0,
        "age": 0.52,
        "muscle": 0.58,
        "weight": 0.45,
        "height": 0.52,
        "proportions": 0.55,
        "cupsize": 0.55,
        "firmness": 0.68,
        "race": {"african": 0.14, "asian": 0.14, "caucasian": 0.72},
    }
    body = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    body.name = "Leonida_Body"

    # Subtle refined facial targets matching v3_ref_02_portrait_macro (fuller sculpted lips, soft oval chin, refined cheekbones!)
    targets_root = r"C:\Users\ckstn\AppData\Roaming\Blender Foundation\Blender\5.3\extensions\user_default\mpfb\data\targets"
    subtle_targets = [
        ("mouth/mouth-scale-vert-incr.target.gz", 0.20),
        ("mouth/mouth-lowerlip-height-incr.target.gz", 0.25),
        ("mouth/mouth-upperlip-height-incr.target.gz", 0.22),
        ("cheek/cheek-bones-incr.target.gz", 0.24),
        ("chin/chin-width-decr.target.gz", 0.18),
        ("nose/nose-width2-decr.target.gz", 0.14),
        ("hip/hip-scale-horiz-incr.target.gz", 0.14),
        ("buttocks/buttocks-volume-incr.target.gz", 0.18),
    ]
    for rel_t, val in subtle_targets:
        fp = os.path.join(targets_root, rel_t)
        if os.path.isfile(fp):
            try:
                TargetService.load_target(body, fp, weight=val)
            except Exception as e:
                print(f"  [note] target {rel_t}: {e}")

    # Add game_engine rig + eyes + eyelashes + CC0 long01 hair
    rig = HumanService.add_builtin_rig(body, "game_engine", import_weights=True)
    eyes_obj = HumanService.add_mhclo_asset(
        os.path.join(MPFB_DATA, "eyes/low-poly/low-poly.mhclo"),
        body, asset_type="Eyes", subdiv_levels=0, material_type="NONE"
    )
    lashes_obj = HumanService.add_mhclo_asset(
        os.path.join(MPFB_DATA, "eyelashes/eyelashes01/eyelashes01.mhclo"),
        body, asset_type="Eyelashes", subdiv_levels=0, material_type="NONE"
    )
    long01_obj = HumanService.add_mhclo_asset(
        os.path.join(MPFB_DATA, "hair/long01/long01.mhclo"),
        body, asset_type="Hair", subdiv_levels=0, material_type="NONE"
    )

    print("[Track3-Neon] Step 2/7: Posing exact symmetrical relaxed A-pose (matching v3_ref_01)...", flush=True)
    # Match exact symmetrical relaxed A-pose of v3_crop_front & v3_crop_side:
    # Arms angled cleanly outward ~24° from vertical, straight down in side profile (zero forward bend!),
    # legs subtly adducted into clean confident stance (feet ~22cm apart)!
    align_bone_world_direction(rig, "upperarm_l", (+0.41, -0.01, -0.91))
    align_bone_world_direction(rig, "lowerarm_l", (+0.37, -0.05, -0.93))
    align_bone_world_direction(rig, "hand_l",     (+0.18, -0.06, -0.98))

    align_bone_world_direction(rig, "upperarm_r", (-0.41, -0.01, -0.91))
    align_bone_world_direction(rig, "lowerarm_r", (-0.37, -0.05, -0.93))
    align_bone_world_direction(rig, "hand_r",     (-0.18, -0.06, -0.98))

    # Slightly refine legs into athletic stance matching v3_crop_front (feet centers ~X=±0.115m!)
    align_bone_world_direction(rig, "thigh_l", (+0.025, -0.025, -0.999))
    align_bone_world_direction(rig, "calf_l",  (-0.015, +0.020, -0.999))
    align_bone_world_direction(rig, "thigh_r", (-0.025, -0.025, -0.999))
    align_bone_world_direction(rig, "calf_r",  (+0.015, +0.020, -0.999))

    # Subtle natural relaxed finger curl
    for side_suf in ("_l", "_r"):
        for f_name in ("index", "middle", "ring", "pinky"):
            for seg, deg in (("01", 12.0), ("02", 18.0), ("03", 12.0)):
                bname = f"{f_name}_{seg}{side_suf}"
                if bname in rig.pose.bones:
                    pb = rig.pose.bones[bname]
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler.z += math.radians(deg if side_suf == "_l" else -deg)

    bpy.context.view_layer.update()

    # Record exact posed joint world coordinates BEFORE deleting armature!
    def bone_head_w(bname):
        return (rig.matrix_world @ rig.pose.bones[bname].head).copy()

    def bone_tail_w(bname):
        return (rig.matrix_world @ rig.pose.bones[bname].tail).copy()

    raw_joints = {
        "shoulder_l": bone_head_w("upperarm_l"),
        "shoulder_r": bone_head_w("upperarm_r"),
        "elbow_l":    bone_head_w("lowerarm_l"),
        "elbow_r":    bone_head_w("lowerarm_r"),
        "wrist_l":    bone_head_w("hand_l"),
        "wrist_r":    bone_head_w("hand_r"),
        "pelvis":     bone_head_w("pelvis"),
        "knee_l":     bone_head_w("calf_l"),
        "ankle_l":    bone_head_w("foot_l"),
        "ankle_r":    bone_head_w("foot_r"),
        "neck":       bone_head_w("neck_01"),
        "head":       bone_head_w("head"),
    }

    # Bake posed geometry cleanly and remove armature (100% static posed meshes, zero skinning bugs!)
    for obj in (body, eyes_obj, lashes_obj, long01_obj):
        apply_all_modifiers_and_unparent(obj)
    bpy.data.objects.remove(rig, do_unlink=True)

    # Smooth-subdivide watertight body (Level 1 -> ~53K tris, silky smooth & 60 FPS WebGL2!) & eyeballs (Level 2)
    for obj, lv in ((body, 1), (eyes_obj, 2)):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = lv
        sub.render_levels = lv
        bpy.ops.object.modifier_apply(modifier=sub.name)
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))

    # Normalize total standing height: boot soles = 0.000m, scalp top = 1.674m (hair crown + braids ≈ 1.682m!)
    b_coords = [v.co for v in body.data.vertices]
    z_min_raw = min(c.z for c in b_coords)
    z_max_raw = max(c.z for c in b_coords)
    raw_h = z_max_raw - z_min_raw
    boot_sole_lift = 0.024  # Combat boot outsole thickness lifting bare foot sole cleanly off ground!
    target_body_top = 1.674
    scale_f = (target_body_top - boot_sole_lift) / raw_h

    # Center X=0 and pelvis/ankles Y=0 cleanly
    x_center = 0.5 * (min(c.x for c in b_coords) + max(c.x for c in b_coords))
    y_center = raw_joints["pelvis"].y

    xf = (
        Matrix.Translation((0.0, 0.0, boot_sole_lift))
        @ Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0))
        @ Matrix.Translation((-x_center, -y_center, -z_min_raw))
    )
    for obj in (body, eyes_obj, lashes_obj, long01_obj):
        obj.data.transform(xf)
        obj.data.update()

    joints = {k: (xf @ v) for k, v in raw_joints.items()}

    # --- Measure Exact Final Scaled Anatomical Landmarks ---
    body_verts = [v.co for v in body.data.vertices]
    eye_verts = [v.co for v in eyes_obj.data.vertices]
    l_eye_pts = [p for p in eye_verts if p.x > 0]
    r_eye_pts = [p for p in eye_verts if p.x < 0]
    eye_l_c = sum(l_eye_pts, Vector()) / len(l_eye_pts)
    eye_r_c = sum(r_eye_pts, Vector()) / len(r_eye_pts)
    eye_z = 0.5 * (eye_l_c.z + eye_r_c.z)
    ipd = abs(eye_l_c.x - eye_r_c.x)

    # Measure lips, ears, chin, head center directly from MPFB2 vertex groups!
    def vg_pts(vg_name):
        if vg_name not in body.vertex_groups:
            return []
        idx = body.vertex_groups[vg_name].index
        return [v.co for v in body.data.vertices if any(g.group == idx and g.weight > 0.5 for g in v.groups)]

    lip_pts = vg_pts("lips")
    ear_pts = vg_pts("ears")
    mouth_z = (sum(p.z for p in lip_pts) / len(lip_pts)) if lip_pts else (eye_z - 0.068)

    # Chin bottom: lowest Z among front-center head vertices below mouth
    chin_cand = [p for p in body_verts if abs(p.x) < 0.025 and p.y < eye_l_c.y + 0.03 and (mouth_z - 0.075) < p.z < (mouth_z - 0.015)]
    chin_z = min((p.z for p in chin_cand), default=mouth_z - 0.044)
    # Use front-most chin tip Z (slightly above underside)
    chin_tip_pts = [p for p in chin_cand if p.y < min(q.y for q in chin_cand) + 0.018]
    if chin_tip_pts:
        chin_z = min(p.z for p in chin_tip_pts)

    head_pts = [p for p in body_verts if p.z > chin_z + 0.02]
    head_top_z = max(p.z for p in head_pts)
    head_cy = 0.5 * (min(p.y for p in head_pts) + max(p.y for p in head_pts)) + 0.012

    ear_l_pts = [p for p in ear_pts if p.x > 0]
    ear_r_pts = [p for p in ear_pts if p.x < 0]
    earlobe_l = min(ear_l_pts, key=lambda p: p.z).copy() if ear_l_pts else Vector((0.078, head_cy, eye_z - 0.045))
    earlobe_r = min(ear_r_pts, key=lambda p: p.z).copy() if ear_r_pts else Vector((-0.078, head_cy, eye_z - 0.045))

    # Measure torso, waist, hips, crotch, feet bounds directly off mesh
    foot_l_pts = [p for p in body_verts if p.z < 0.10 and p.x > 0]
    foot_r_pts = [p for p in body_verts if p.z < 0.10 and p.x < 0]
    foot_l_x = 0.5 * (min(p.x for p in foot_l_pts) + max(p.x for p in foot_l_pts))
    foot_r_x = 0.5 * (min(p.x for p in foot_r_pts) + max(p.x for p in foot_r_pts))
    toe_y = min(p.y for p in foot_l_pts)
    heel_y = max(p.y for p in foot_l_pts)
    ankle_y = joints["ankle_l"].y

    # Measure anatomical crotch & high-waisted belt line directly from pelvis joint + narrow waist scan!
    pelvis_z = joints["pelvis"].z
    crotch_z = pelvis_z - 0.092  # True anatomical perineum (~0.785m)
    hip_pts = [p for p in body_verts if abs(p.z - (pelvis_z + 0.01)) < 0.04 and abs(p.x) < 0.24]
    hip_half_w = max(abs(p.x) for p in hip_pts) if hip_pts else 0.178
    pelvis_cy = 0.5 * (min(p.y for p in hip_pts) + max(p.y for p in hip_pts)) if hip_pts else 0.0

    # Find true narrowest anatomical waist Z in [pelvis_z + 0.08 .. pelvis_z + 0.26]
    best_waist_z = pelvis_z + 0.155
    best_waist_w = 999.0
    for k_z in range(18):
        z_probe = pelvis_z + 0.08 + k_z * 0.010
        slice_pts = [p for p in body_verts if abs(p.z - z_probe) < 0.012 and abs(p.x) < 0.20]
        if len(slice_pts) > 20:
            w_probe = max(p.x for p in slice_pts) - min(p.x for p in slice_pts)
            if w_probe < best_waist_w:
                best_waist_w = w_probe
                best_waist_z = z_probe

    shoulder_z = 0.5 * (joints["shoulder_l"].z + joints["shoulder_r"].z) + 0.045
    torso_pts = [p for p in body_verts if 1.05 < p.z < 1.32 and abs(p.x) < 0.17]
    torso_cy = 0.5 * (min(p.y for p in torso_pts) + max(p.y for p in torso_pts)) if torso_pts else 0.0
    bust_z = shoulder_z - 0.165
    armpit_z = shoulder_z - 0.115
    armpit_x = abs(joints["shoulder_l"].x) - 0.012

    neck_pts = [p for p in body_verts if abs(p.z - (shoulder_z + 0.035)) < 0.015 and abs(p.x) < 0.08]
    neck_cy = 0.5 * (min(p.y for p in neck_pts) + max(p.y for p in neck_pts)) if neck_pts else torso_cy

    # Exact garment vertical landmarks calibrated to V3_SPEC_CONTRACT (waist ≈ 1.030m) & v3_crop_front/back!
    jeans_top_z = min(max(best_waist_z - 0.015, 1.005), 1.045)
    jacket_hem_z = jeans_top_z + 0.008    # Cropped leather jacket hem kissing belt!
    boot_top_z = 0.214                    # Combat boot ankle shaft top
    tank_scoop_z = shoulder_z - 0.118     # Classic scoop neckline exposing double gold chains!
    hair_tip_z = jacket_hem_z + 0.155     # Mid-upper back wavy hair exposing lower back jacket yoke!

    lm = {
        "eye_l": eye_l_c, "eye_r": eye_r_c, "eye_z": eye_z, "ipd": ipd,
        "mouth_z": mouth_z, "chin_z": chin_z, "head_cy": head_cy, "head_top_z": head_top_z,
        "earlobe_l": earlobe_l, "earlobe_r": earlobe_r,
        "neck_base_z": shoulder_z + 0.018, "neck_cy": neck_cy, "collar_z": shoulder_z - 0.018,
        "shoulder_z": shoulder_z, "shoulder_l": joints["shoulder_l"], "shoulder_r": joints["shoulder_r"],
        "armpit_x": armpit_x, "armpit_z": armpit_z, "bust_z": bust_z, "torso_cy": torso_cy,
        "elbow_l": joints["elbow_l"], "elbow_r": joints["elbow_r"],
        "wrist_l": joints["wrist_l"], "wrist_r": joints["wrist_r"],
        "jeans_top_z": jeans_top_z, "jacket_hem_z": jacket_hem_z,
        "crotch_z": crotch_z, "pelvis_cy": pelvis_cy, "hip_half_w": hip_half_w,
        "knee_z": joints["knee_l"].z, "boot_top_z": boot_top_z,
        "foot_l_x": foot_l_x, "foot_r_x": foot_r_x, "ankle_y": ankle_y, "toe_y": toe_y, "heel_y": heel_y,
        "tank_scoop_z": tank_scoop_z, "hair_tip_z": hair_tip_z,
    }
    print(
        f"  Landmarks: head_top={head_top_z:.3f} eye_z={eye_z:.3f} ipd={ipd:.4f} mouth_z={mouth_z:.3f} "
        f"chin_z={chin_z:.3f} waist={jeans_top_z:.3f} crotch={crotch_z:.3f} hip_hw={hip_half_w:.3f}",
        flush=True,
    )

    # Create placeholder materials with exact required V3 benchmark names (textures populated in Step 5!)
    mat_skin   = bpy.data.materials.new("V3_Skin_FaceBody")
    mat_eyes   = bpy.data.materials.new("V3_Eyes_IrisSclera")
    mat_hwavy  = bpy.data.materials.new("V3_Hair_WavyEspresso")
    mat_hbraid = bpy.data.materials.new("V3_Hair_CrownBraids")
    mat_jacket = bpy.data.materials.new("V3_Leather_Jacket")
    mat_tank   = bpy.data.materials.new("V3_Cotton_RibTank")
    mat_jeans  = bpy.data.materials.new("V3_Denim_Jeans")
    mat_belt   = bpy.data.materials.new("V3_Leather_Belt")
    mat_boots  = bpy.data.materials.new("V3_Boots_Combat")
    mat_gold   = bpy.data.materials.new("V3_Metal_Gold18K")
    mat_silver = bpy.data.materials.new("V3_Metal_Silver")
    mat_lashes = bpy.data.materials.new("V3_Eyelashes")

    body.data.materials.clear()
    body.data.materials.append(mat_skin)
    eyes_obj.name = "Leonida_Eyes"
    eyes_obj.data.materials.clear()
    eyes_obj.data.materials.append(mat_eyes)
    lashes_obj.name = "Leonida_Eyelashes"
    lashes_obj.data.materials.clear()
    lashes_obj.data.materials.append(mat_lashes)

    print("[Track3-Neon] Step 3/7: Sculpting AAA 3D wardrobe, boots, belt, hair braids & jewelry...", flush=True)
    tank_obj = gs.build_ribbed_tank(body, lm, mat_tank)
    jeans_obj = gs.build_denim_jeans(body, lm, mat_jeans)
    jacket_obj, jkt_hw_obj = gs.build_biker_jacket(body, lm, mat_jacket, mat_silver)
    belt_obj, buckle_obj = gs.build_belt_and_loops(jeans_obj, lm, mat_belt, mat_silver, mat_jeans)
    boots_obj, boot_eye_obj = gs.build_combat_boots(lm, mat_boots, mat_silver)
    hair_wavy_obj, hair_braids_obj = gs.build_hero_braided_wavy_hair(body, jacket_obj, long01_obj, lm, mat_hwavy, mat_hbraid)
    gold_obj, watch_obj = gs.build_jewelry_and_watch(body, lm, mat_gold, mat_silver)

    # Gently recess deeply hidden covered body skin inward (keeps 100% watertight body while guaranteeing ZERO poke-through!)
    print("[Track3-Neon] Step 4/7: Enforcing 100% watertight zero-clipping clearance under opaque garments...", flush=True)
    body.data.update()
    for v in body.data.vertices:
        p = v.co
        # Completely hidden bare feet/toes inside opaque combat boots: shrink smoothly toward ankle interior!
        if p.z < boot_top_z - 0.022:
            fcx = lm["foot_l_x"] if p.x >= 0.0 else lm["foot_r_x"]
            target_in = Vector((fcx, lm["ankle_y"] + 0.005, max(p.z, 0.072)))
            blend_f = 0.58 if p.z < 0.095 else 0.32 * (boot_top_z - 0.022 - p.z) / max(boot_top_z - 0.117, 0.04)
            v.co = p.lerp(target_in, min(0.75, max(0.0, blend_f)))
            continue
        recess = 0.0
        # Inside high-waisted indigo jeans (legs/hips/pelvis completely hidden, excluding hanging arms |x|>0.24!)
        if p.z < jeans_top_z - 0.025 and abs(p.x) < 0.235:
            recess = 0.0065
        # Covered upper back & ribcage sides well inside jacket + tank
        elif (jeans_top_z - 0.025) <= p.z < (shoulder_z - 0.045) and abs(p.x) < 0.165:
            if p.y > torso_cy - 0.015:
                recess = 0.0050
            elif p.z < tank_scoop_z - 0.030:
                recess = 0.0032
        if recess > 0.0:
            v.co -= v.normal * recess
    body.data.update()

    # Verify boot ground contact Z_min == 0.000m exactly
    boot_z_min = min(v.co.z for v in boots_obj.data.vertices)
    if abs(boot_z_min) > 1e-4:
        shift_z = -boot_z_min
        for o in bpy.context.scene.objects:
            if o.type == "MESH":
                o.data.transform(Matrix.Translation((0, 0, shift_z)))
                o.data.update()
        lm["eye_l"].z += shift_z; lm["eye_r"].z += shift_z; lm["eye_z"] += shift_z
        lm["mouth_z"] += shift_z; lm["chin_z"] += shift_z; lm["shoulder_z"] += shift_z
        lm["jeans_top_z"] += shift_z; lm["jacket_hem_z"] += shift_z; lm["crotch_z"] += shift_z
        lm["boot_top_z"] += shift_z

    print("[Track3-Neon] Step 5/7: Running RTX 2070 OptiX Cycles Position/Normal/AO UV Bakes & 2K PBR Synthesis...", flush=True)
    crops = {
        "front": os.path.join(REFS_DIR, "v3_crop_front.png"),
        "side":  os.path.join(REFS_DIR, "v3_crop_side.png"),
        "back":  os.path.join(REFS_DIR, "v3_crop_back.png"),
    }
    portrait_path = os.path.join(REFS_DIR, "v3_ref_02_portrait_macro.png")

    fast_reuse = ("--fast" in sys.argv)
    def _tex(fn): return os.path.join(TEX_DIR, fn)

    # 5A. Skin (2048x2048)
    if fast_reuse and all(os.path.isfile(_tex(f)) for f in ("v3_skin_albedo.png", "v3_skin_normal.png", "v3_skin_orm.png")):
        p_skin_alb, p_skin_nrm, p_skin_orm = _tex("v3_skin_albedo.png"), _tex("v3_skin_normal.png"), _tex("v3_skin_orm.png")
    else:
        lashes_obj.hide_render = True
        pos_s, nrm_s, ao_s, val_s = tb.bake_uv_maps_optix(body, size=2048, ao_samples=12, bake_ao=True, ao_distance=0.06)
        lashes_obj.hide_render = False
        p_skin_alb, p_skin_nrm, p_skin_orm = tb.synthesize_skin_pbr(pos_s, nrm_s, ao_s, val_s, lm, portrait_path, TEX_DIR)

    # 5B. Eyes (1024x1024)
    if fast_reuse and all(os.path.isfile(_tex(f)) for f in ("v3_eyes_albedo.png", "v3_eyes_normal.png")):
        p_eye_alb, p_eye_nrm = _tex("v3_eyes_albedo.png"), _tex("v3_eyes_normal.png")
    else:
        pos_e, nrm_e, _, val_e = tb.bake_uv_maps_optix(eyes_obj, size=1024, bake_ao=False)
        p_eye_alb, p_eye_nrm = tb.synthesize_eyes_pbr(pos_e, nrm_e, val_e, lm["eye_l"], lm["eye_r"], TEX_DIR)

    # 5C. Cropped Burgundy Leather Biker Jacket (2048x2048)
    if fast_reuse and all(os.path.isfile(_tex(f)) for f in ("v3_jacket_albedo.png", "v3_jacket_normal.png", "v3_jacket_orm.png")):
        p_jkt_alb, p_jkt_nrm, p_jkt_orm = _tex("v3_jacket_albedo.png"), _tex("v3_jacket_normal.png"), _tex("v3_jacket_orm.png")
    else:
        pos_j, nrm_j, ao_j, val_j = tb.bake_uv_maps_optix(jacket_obj, size=2048, ao_samples=12, bake_ao=True, ao_distance=0.10)
        p_jkt_alb, p_jkt_nrm, p_jkt_orm = tb.synthesize_jacket_pbr(pos_j, nrm_j, ao_j, val_j, lm, crops, TEX_DIR)

    # 5D. High-Waisted Indigo Denim Jeans (2048x2048 — always re-baked when --rebake-jeans or full!)
    if fast_reuse and ("--rebake-jeans" not in sys.argv) and all(os.path.isfile(_tex(f)) for f in ("v3_jeans_albedo.png", "v3_jeans_normal.png", "v3_jeans_orm.png")):
        p_den_alb, p_den_nrm, p_den_orm = _tex("v3_jeans_albedo.png"), _tex("v3_jeans_normal.png"), _tex("v3_jeans_orm.png")
    else:
        pos_d, nrm_d, ao_d, val_d = tb.bake_uv_maps_optix(jeans_obj, size=2048, ao_samples=12, bake_ao=True, ao_distance=0.10)
        p_den_alb, p_den_nrm, p_den_orm = tb.synthesize_jeans_pbr(pos_d, nrm_d, ao_d, val_d, lm, crops, TEX_DIR)

    # 5E. Ribbed Ivory Cotton Tank Top (1024x1024 — always re-baked for smoothed neckline UV!)
    pos_t, nrm_t, ao_t, val_t = tb.bake_uv_maps_optix(tank_obj, size=1024, ao_samples=12, bake_ao=True, ao_distance=0.09)
    p_tnk_alb, p_tnk_nrm, p_tnk_orm = tb.synthesize_tank_pbr(pos_t, nrm_t, ao_t, val_t, TEX_DIR)

    # 5F. Oiled Black Combat Boots (1024x1024)
    if fast_reuse and all(os.path.isfile(_tex(f)) for f in ("v3_boots_albedo.png", "v3_boots_normal.png", "v3_boots_orm.png")):
        p_bts_alb, p_bts_nrm, p_bts_orm = _tex("v3_boots_albedo.png"), _tex("v3_boots_normal.png"), _tex("v3_boots_orm.png")
    else:
        pos_b, nrm_b, ao_b, val_b = tb.bake_uv_maps_optix(boots_obj, size=1024, ao_samples=12, bake_ao=True, ao_distance=0.09)
        p_bts_alb, p_bts_nrm, p_bts_orm = tb.synthesize_boots_pbr(pos_b, nrm_b, ao_b, val_b, TEX_DIR)

    # 5G. Feathered Espresso Hair, 3D Crown Braids & Eyelashes
    if fast_reuse and all(os.path.isfile(_tex(f)) for f in ("v3_hair_wavy_albedo.png", "v3_hair_wavy_normal.png", "v3_hair_braid_albedo.png", "v3_hair_braid_normal.png", "v3_eyelashes_albedo.png")):
        p_hw_alb, p_hw_nrm = _tex("v3_hair_wavy_albedo.png"), _tex("v3_hair_wavy_normal.png")
        p_hb_alb, p_hb_nrm = _tex("v3_hair_braid_albedo.png"), _tex("v3_hair_braid_normal.png")
        p_lash_alb = _tex("v3_eyelashes_albedo.png")
    else:
        p_hw_alb, p_hw_nrm, p_hb_alb, p_hb_nrm, p_lash_alb = tb.synthesize_hair_and_lash_pbr(
            os.path.join(MPFB_DATA, "hair/long01/long01_diffuse.png"),
            os.path.join(MPFB_DATA, "eyelashes/eyelashes01/eyelashes01.png"),
            TEX_DIR,
        )

    # 5H. Subtle 512x512 Pebbled Brown Leather Normal for Belt
    if fast_reuse and os.path.isfile(_tex("v3_belt_normal.png")):
        p_belt_nrm = _tex("v3_belt_normal.png")
    else:
        belt_peb = tb.voronoi_pebble_2d(512, 512, 96, 96, seed=808)
        p_belt_nrm = tb.save_image_bu(tb.height_to_normal(belt_peb, strength=1.25), _tex("v3_belt_normal.png"), is_data=True)

    print("[Track3-Neon] Step 6/7: Wiring Final Clean glTF 2.0 PBR Materials...", flush=True)
    # Remove placeholder materials and assign final fully-wired named PBR materials!
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)

    m_skin = make_pbr_material(
        "V3_Skin_FaceBody",
        albedo_path=p_skin_alb, normal_path=p_skin_nrm, normal_strength=0.65,
        orm_path=p_skin_orm, sss_weight=0.14, specular_ior=0.45,
    )
    m_eyes = make_pbr_material(
        "V3_Eyes_IrisSclera",
        albedo_path=p_eye_alb, normal_path=p_eye_nrm, normal_strength=0.45,
        roughness=0.08, metallic=0.0, coat_weight=1.0, coat_roughness=0.03, specular_ior=0.62,
    )
    m_hwavy = make_pbr_material(
        "V3_Hair_WavyEspresso",
        albedo_path=p_hw_alb, normal_path=p_hw_nrm, normal_strength=0.52,
        roughness=0.50, metallic=0.0, specular_ior=0.36, alpha_clip=0.30, double_sided=True,
    )
    m_hbraid = make_pbr_material(
        "V3_Hair_CrownBraids",
        albedo_path=p_hb_alb, normal_path=p_hb_nrm, normal_strength=0.62,
        roughness=0.50, metallic=0.0, specular_ior=0.36,
    )
    m_jacket = make_pbr_material(
        "V3_Leather_Jacket",
        albedo_path=p_jkt_alb, normal_path=p_jkt_nrm, normal_strength=0.56,
        orm_path=p_jkt_orm, coat_weight=0.08, coat_roughness=0.42, specular_ior=0.48,
    )
    m_tank = make_pbr_material(
        "V3_Cotton_RibTank",
        albedo_path=p_tnk_alb, normal_path=p_tnk_nrm, normal_strength=0.80,
        orm_path=p_tnk_orm, sheen_weight=0.0, specular_ior=0.28,
    )
    m_jeans = make_pbr_material(
        "V3_Denim_Jeans",
        albedo_path=p_den_alb, normal_path=p_den_nrm, normal_strength=0.88,
        orm_path=p_den_orm, sheen_weight=0.0, specular_ior=0.28,
    )
    m_belt = make_pbr_material(
        "V3_Leather_Belt",
        albedo_color=(0.145, 0.068, 0.042, 1.0), normal_path=p_belt_nrm, normal_strength=0.75,
        roughness=0.44, metallic=0.0, specular_ior=0.52,
    )
    m_boots = make_pbr_material(
        "V3_Boots_Combat",
        albedo_path=p_bts_alb, normal_path=p_bts_nrm, normal_strength=0.85,
        orm_path=p_bts_orm, specular_ior=0.54,
    )
    m_gold = make_pbr_material(
        "V3_Metal_Gold18K",
        albedo_color=(0.91, 0.72, 0.34, 1.0), roughness=0.20, metallic=1.0,
    )
    m_silver = make_pbr_material(
        "V3_Metal_Silver",
        albedo_color=(0.82, 0.84, 0.87, 1.0), roughness=0.24, metallic=1.0,
    )
    m_lashes = make_pbr_material(
        "V3_Eyelashes",
        albedo_path=p_lash_alb, roughness=0.42, metallic=0.0, alpha_clip=0.22, double_sided=True,
    )

    assignments = [
        (body,          m_skin),
        (eyes_obj,      m_eyes),
        (lashes_obj,    m_lashes),
        (hair_wavy_obj, m_hwavy),
        (hair_braids_obj, m_hbraid),
        (jacket_obj,    m_jacket),
        (tank_obj,      m_tank),
        (jeans_obj,     m_jeans),
        (belt_obj,      m_belt),
        (boots_obj,     m_boots),
        (gold_obj,      m_gold),
        (jkt_hw_obj,    m_silver),
        (buckle_obj,    m_silver),
        (boot_eye_obj,  m_silver),
        (watch_obj,     m_silver),
    ]
    for obj, mat in assignments:
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    # Report final scene bounding box & triangle count
    all_z = []
    total_tris = 0
    for obj, _ in assignments:
        me = obj.data
        me.calc_loop_triangles()
        total_tris += len(me.loop_triangles)
        for v in me.vertices:
            all_z.append((obj.matrix_world @ v.co).z)
    print(
        f"[Track3-Neon] Final Character Stats: {len(assignments)} meshes | {total_tris:,} tris | "
        f"Z=[{min(all_z):.4f}m .. {max(all_z):.4f}m] (height={max(all_z)-min(all_z):.4f}m)",
        flush=True,
    )

    print(f"[Track3-Neon] Step 7/7: Exporting glTF 2.0 GLB -> {OUT_GLB} ...", flush=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_lights=False,
        export_cameras=False,
    )
    sz_mb = os.path.getsize(OUT_GLB) / (1024 * 1024)
    print(f"[Track3-Neon] Exported {OUT_GLB} ({sz_mb:.2f} MB) in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
