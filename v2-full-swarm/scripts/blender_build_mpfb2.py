"""
Leonida v2 — Official Blender 5.3 + MPFB2 (MakeHuman CC0) Artist-Topology Character (Option 2)
Uses official MakeHuman CC0 System Assets (`young_caucasian_female2` warm-tinted Latina skin,
`high-poly` dark brown eyes, `eyebrow002`, `eyelashes02`, `long01` dark espresso hair,
`female_casualsuit01` with normal/AO maps, `shoes03`, and 53-bone `game_engine` contrapposto rig).
Exports Three.js-ready `assets/models/leonida_mpfb2_blender.glb` AND renders a 2x2 RTX 2070 OptiX
Cycles AgX contact sheet (`assets/debug/mpfb2_blender_cycles.png`).
"""

import math
import os
import sys
import numpy as np
import bpy
from mathutils import Vector, Euler

ROOT = r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v2-full-swarm"
OUTPUT_GLB = os.path.join(ROOT, "assets", "models", "leonida_mpfb2_blender.glb")
OUT_RENDER = os.path.join(ROOT, "assets", "debug", "mpfb2_blender_cycles.png")
TEX_DIR = os.path.join(ROOT, "assets", "textures")
os.makedirs(TEX_DIR, exist_ok=True)
MPFB_DATA = r"C:\Users\ckstn\AppData\Roaming\Blender Foundation\Blender\5.3\extensions\.user\user_default\mpfb\data"

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import blender_hybrid_process as bhp


def make_tinted_png(src_path, out_path, mult_rgb=(1.0, 1.0, 1.0), gamma=1.0):
    img = bpy.data.images.load(src_path, check_existing=False)
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape((h, w, 4))
    rgb = np.clip(arr[:, :, :3], 0.0, 1.0) ** gamma
    rgb[:, :, 0] *= mult_rgb[0]
    rgb[:, :, 1] *= mult_rgb[1]
    rgb[:, :, 2] *= mult_rgb[2]
    arr[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    out_img = bpy.data.images.new(os.path.basename(out_path), width=w, height=h, alpha=True)
    out_img.colorspace_settings.name = "sRGB"
    out_img.pixels.foreach_set(arr.ravel())
    out_img.filepath_raw = out_path
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(img)
    return out_img


def make_gltf_pbr_mat(name, diffuse_img, normal_path=None, ao_path=None, roughness=0.5, metallic=0.0, alpha_mode="OPAQUE", sss=0.0, double_sided=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if sss > 0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.006
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36

    tex_d = nt.nodes.new("ShaderNodeTexImage")
    tex_d.image = diffuse_img

    if ao_path and os.path.isfile(ao_path):
        ao_img = bpy.data.images.load(ao_path, check_existing=True)
        ao_img.colorspace_settings.name = "Non-Color"
        tex_ao = nt.nodes.new("ShaderNodeTexImage")
        tex_ao.image = ao_img
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.45
        nt.links.new(tex_d.outputs["Color"], mix.inputs["A"])
        nt.links.new(tex_ao.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(tex_d.outputs["Color"], bsdf.inputs["Base Color"])

    if alpha_mode in ("BLEND", "CLIP"):
        nt.links.new(tex_d.outputs["Alpha"], bsdf.inputs["Alpha"])
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP" if alpha_mode == "CLIP" else "BLEND"
        if alpha_mode == "CLIP" and hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = 0.5
    if double_sided:
        mat.use_backface_culling = False

    if normal_path and os.path.isfile(normal_path):
        n_img = bpy.data.images.load(normal_path, check_existing=True)
        n_img.colorspace_settings.name = "Non-Color"
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = n_img
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.85
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    return mat


def build_mpfb2_latina(with_clothes=True, with_pose=True):
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService
    from bl_ext.user_default.mpfb.services.assetservice import AssetService
    from bl_ext.user_default.mpfb.services.objectservice import ObjectService

    AssetService.update_all_asset_lists()

    macro = TargetService.get_default_macro_info_dict()
    macro["gender"] = 0.0
    macro["age"] = 0.48
    macro["muscle"] = 0.56
    macro["weight"] = 0.44
    macro["proportions"] = 0.62
    macro["height"] = 0.50
    macro["cupsize"] = 0.56
    macro["firmness"] = 0.65
    macro["race"] = {"caucasian": 0.62, "african": 0.20, "asian": 0.18}

    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    human.name = "LeonidaMPFB2Body"

    # Normalize exact height to 1.68m
    bpy.context.view_layer.update()
    s = 1.68 / max(human.dimensions.z, 0.5)
    human.scale = (s, s, s)
    bpy.context.view_layer.objects.active = human
    human.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    lowest = ObjectService.get_lowest_point(human)
    human.location = (0.0, 0.0, -lowest)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    # Smooth + Subsurf on body
    human.data.polygons.foreach_set("use_smooth", [True] * len(human.data.polygons))
    sub = human.modifiers.new("BodySubsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    # Warm olive-tan Latina skin from CC0 young_caucasian_female2 (matched cleanly to ref_01/ref_02!)
    skin_src = os.path.join(MPFB_DATA, "skins", "young_caucasian_female2", "young_lightskinned_female_diffuse2.png")
    skin_img = make_tinted_png(skin_src, os.path.join(TEX_DIR, "mpfb2_latina_skin.png"), mult_rgb=(0.86, 0.72, 0.59), gamma=1.08)
    skin_mat = make_gltf_pbr_mat("MPFB2LatinaSkin", skin_img, roughness=0.45, metallic=0.0, sss=0.22)
    human.data.materials.clear()
    human.data.materials.append(skin_mat)

    attached = {}

    # Attach CC0 Eyes (high-poly + alpha_mode=CLIP discards alpha=0 cornea cleanly -> crisp white sclera & rich brown iris!)
    eyes_obj = HumanService.add_mhclo_asset(
        os.path.join(MPFB_DATA, "eyes", "high-poly", "high-poly.mhclo"),
        human, asset_type="Eyes", subdiv_levels=1
    )
    if eyes_obj:
        # Preserve bright neutral white sclera while deepening iris to rich dark-espresso brown matching `ref_02`!
        raw_eye = bpy.data.images.load(os.path.join(MPFB_DATA, "eyes", "materials", "brown_eye.png"), check_existing=False)
        ew, eh = raw_eye.size[0], raw_eye.size[1]
        earr = np.empty(ew * eh * 4, dtype=np.float32)
        raw_eye.pixels.foreach_get(earr)
        earr = earr.reshape((eh, ew, 4))
        rgb_e = earr[:, :, :3]
        sat_e = rgb_e.max(axis=2) - rgb_e.min(axis=2)
        lum_e = 0.299 * rgb_e[:, :, 0] + 0.587 * rgb_e[:, :, 1] + 0.114 * rgb_e[:, :, 2]
        # Iris = saturated warm pixels (sat > 0.12 or dark); Sclera = bright low-sat pixels
        is_iris = (sat_e > 0.10) | (lum_e < 0.38)
        # Bright crisp natural sclera
        sclera_rgb = np.clip(rgb_e * np.array([1.14, 1.13, 1.12], dtype=np.float32), 0.0, 0.96)
        # Deep rich dark espresso-chestnut iris (kills reddish-orange tint completely!)
        iris_rgb = np.clip((rgb_e ** 1.35) * np.array([0.48, 0.42, 0.38], dtype=np.float32), 0.0, 1.0)
        earr[:, :, :3] = np.where(is_iris[:, :, None], iris_rgb, sclera_rgb)
        eye_p = os.path.join(TEX_DIR, "mpfb2_brown_eye.png")
        eye_img = bpy.data.images.new("mpfb2_brown_eye.png", width=ew, height=eh, alpha=True)
        eye_img.colorspace_settings.name = "sRGB"
        eye_img.pixels.foreach_set(earr.ravel())
        eye_img.filepath_raw = eye_p
        eye_img.file_format = "PNG"
        eye_img.save()
        bpy.data.images.remove(raw_eye)
        eyes_obj.data.materials.clear()
        eyes_obj.data.materials.append(make_gltf_pbr_mat("MPFB2BrownEyes", eye_img, roughness=0.04, metallic=0.0, alpha_mode="CLIP"))
        eyes_obj.data.polygons.foreach_set("use_smooth", [True] * len(eyes_obj.data.polygons))
        attached["eyes"] = eyes_obj

    # Attach CC0 Eyebrows & Eyelashes (dark espresso alpha-cards)
    for key, subp, fname, img_name, mult in [
        ("eyebrows", "eyebrows\\eyebrow002", "eyebrow002.mhclo", "eyebrow002.png", (0.28, 0.20, 0.16)),
        ("eyelashes", "eyelashes\\eyelashes02", "eyelashes02.mhclo", "eyelashes02.png", (0.14, 0.10, 0.08)),
    ]:
        obj_a = HumanService.add_mhclo_asset(os.path.join(MPFB_DATA, subp, fname), human, asset_type=key.capitalize(), subdiv_levels=0)
        if obj_a:
            a_img = make_tinted_png(os.path.join(MPFB_DATA, subp, img_name), os.path.join(TEX_DIR, f"mpfb2_{key}.png"), mult_rgb=mult)
            obj_a.data.materials.clear()
            obj_a.data.materials.append(make_gltf_pbr_mat(f"MPFB2_{key}", a_img, roughness=0.72, alpha_mode="BLEND", double_sided=True))
            obj_a.data.polygons.foreach_set("use_smooth", [True] * len(obj_a.data.polygons))
            attached[key] = obj_a

    # Attach CC0 Swept-Back Ponytail Hair (`ponytail01` with Subsurf=1 + tiny 2mm Displace -> silky, zero scalp poke-through!)
    hair_obj = HumanService.add_mhclo_asset(
        os.path.join(MPFB_DATA, "hair", "ponytail01", "ponytail01.mhclo"),
        human, asset_type="Hair", subdiv_levels=1
    )
    if hair_obj:
        h_img = make_tinted_png(
            os.path.join(MPFB_DATA, "hair", "ponytail01", "ponytail01_diffuse.png"),
            os.path.join(TEX_DIR, "mpfb2_espresso_ponytail.png"),
            mult_rgb=(0.18, 0.11, 0.08), gamma=1.22
        )
        hair_obj.data.materials.clear()
        hair_mat = make_gltf_pbr_mat("MPFB2EspressoHair", h_img, roughness=0.68, alpha_mode="BLEND", double_sided=True)
        h_bsdf = hair_mat.node_tree.nodes.get("Principled BSDF")
        if h_bsdf and "Specular IOR Level" in h_bsdf.inputs:
            h_bsdf.inputs["Specular IOR Level"].default_value = 0.16
        hair_obj.data.materials.append(hair_mat)
        hair_obj.data.polygons.foreach_set("use_smooth", [True] * len(hair_obj.data.polygons))
        disp_h = hair_obj.modifiers.new("HairLift", "DISPLACE")
        disp_h.strength = 0.0022
        disp_h.mid_level = 0.0
        attached["hair"] = hair_obj

    # Attach CC0 Official Clothes & Boots (recolor blue MakeHuman logo shirt -> clean deep burgundy streetwear tee + indigo jeans!)
    if with_clothes:
        suit_dir = os.path.join(MPFB_DATA, "clothes", "female_casualsuit01")
        suit_obj = HumanService.add_mhclo_asset(os.path.join(suit_dir, "female_casualsuit01.mhclo"), human, asset_type="Clothes", subdiv_levels=1)
        if suit_obj:
            src_img = bpy.data.images.load(os.path.join(suit_dir, "female_casualsuit01_diffuse.png"), check_existing=False)
            sw, sh = src_img.size[0], src_img.size[1]
            sarr = np.empty(sw * sh * 4, dtype=np.float32)
            src_img.pixels.foreach_get(sarr)
            sarr = sarr.reshape((sh, sw, 4))  # bottom-up: top half (y >= 0.53) + bottom-right sleeves (y < 0.48, x > 0.71) = shirt!
            yy, xx = np.mgrid[0:sh, 0:sw]
            is_shirt = (yy >= int(sh * 0.53)) | ((yy < int(sh * 0.48)) & (xx > int(sw * 0.71)))
            # Keep subtle fabric micro-variation from blue-channel luminance, wipe MakeHuman orange logo & stripes cleanly!
            lum_t = 0.299 * sarr[:, :, 0] + 0.587 * sarr[:, :, 1] + 0.114 * sarr[:, :, 2]
            grain = np.clip((lum_t - np.median(lum_t[is_shirt])) * 0.18 + 1.0, 0.90, 1.10)
            sarr[is_shirt, 0] = np.clip(0.245 * grain[is_shirt], 0.0, 1.0)
            sarr[is_shirt, 1] = np.clip(0.112 * grain[is_shirt], 0.0, 1.0)
            sarr[is_shirt, 2] = np.clip(0.138 * grain[is_shirt], 0.0, 1.0)
            # Slightly deepen indigo denim jeans on lower-left half
            sarr[~is_shirt, 0] = np.clip(sarr[~is_shirt, 0] * 0.74, 0.0, 1.0)
            sarr[~is_shirt, 1] = np.clip(sarr[~is_shirt, 1] * 0.76, 0.0, 1.0)
            sarr[~is_shirt, 2] = np.clip(sarr[~is_shirt, 2] * 0.84, 0.0, 1.0)

            s_out = os.path.join(TEX_DIR, "mpfb2_casualsuit_diffuse.png")
            s_img = bpy.data.images.new("mpfb2_casualsuit_diffuse.png", width=sw, height=sh, alpha=True)
            s_img.colorspace_settings.name = "sRGB"
            s_img.pixels.foreach_set(sarr.ravel())
            s_img.filepath_raw = s_out
            s_img.file_format = "PNG"
            s_img.save()
            bpy.data.images.remove(src_img)

            suit_obj.data.materials.clear()
            suit_obj.data.materials.append(make_gltf_pbr_mat(
                "MPFB2CasualSuit", s_img,
                normal_path=os.path.join(suit_dir, "female_casualsuit01_normal.png"),
                ao_path=os.path.join(suit_dir, "female_casualsuit01_ao.png"),
                roughness=0.72, metallic=0.02
            ))
            suit_obj.data.polygons.foreach_set("use_smooth", [True] * len(suit_obj.data.polygons))
            # Push cloth 4mm outward cleanly so ZERO collar/ankle skin pokes through!
            disp_c = suit_obj.modifiers.new("ClothOffset", "DISPLACE")
            disp_c.strength = 0.0042
            disp_c.mid_level = 0.0
            attached["clothes"] = suit_obj

        shoes_dir = os.path.join(MPFB_DATA, "clothes", "shoes03")
        shoes_obj = HumanService.add_mhclo_asset(os.path.join(shoes_dir, "shoes03.mhclo"), human, asset_type="Clothes", subdiv_levels=1)
        if shoes_obj:
            sh_img = make_tinted_png(
                os.path.join(shoes_dir, "shoes03_diffuse.png"),
                os.path.join(TEX_DIR, "mpfb2_boots_diffuse.png"),
                mult_rgb=(0.24, 0.24, 0.26), gamma=1.15
            )
            shoes_obj.data.materials.clear()
            shoes_obj.data.materials.append(make_gltf_pbr_mat("MPFB2Boots", sh_img, roughness=0.44, metallic=0.04))
            shoes_obj.data.polygons.foreach_set("use_smooth", [True] * len(shoes_obj.data.polygons))
            attached["shoes"] = shoes_obj

    # Attach 53-bone Game Engine Rig & Clean Natural Stance (keep head=0 so eyes/brows/hair stay 100% locked!)
    rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)
    if rig and with_pose:
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="POSE")
        pb = rig.pose.bones

        def rot_bone(name, rx=0, ry=0, rz=0):
            b = pb.get(name)
            if not b:
                return
            b.rotation_mode = "XYZ"
            b.rotation_euler = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ")

        # Natural relaxed arms & subtle weight shift (ZERO head bone twist -> zero brow/hair clipping!)
        rot_bone("pelvis", 0, 0, 1.8)
        rot_bone("spine_01", 0, 0, -1.8)
        rot_bone("upperarm_l", 4.0, 0.0, -34.0)
        rot_bone("lowerarm_l", -10.0, 8.0, -10.0)
        rot_bone("upperarm_r", 4.0, 0.0, 34.0)
        rot_bone("lowerarm_r", -10.0, -8.0, 10.0)
        rot_bone("thigh_l", 1.2, 0, -2.0)
        rot_bone("thigh_r", -2.2, -2.0, 4.0)
        rot_bone("calf_r", 2.5, 0, 0)
        bpy.ops.object.mode_set(mode="OBJECT")

    return human, rig, attached


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bhp.setup_cycles_optix(scene, samples=48)

    human, rig, attached = build_mpfb2_latina(with_clothes=True, with_pose=True)

    # Ground cleanly at Z = 0.0000
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    z_min = 1e9
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        em = o.evaluated_get(deps).to_mesh()
        for v in em.vertices:
            wz = (o.matrix_world @ v.co).z
            if wz < z_min:
                z_min = wz
        o.evaluated_get(deps).to_mesh_clear()
    if rig and abs(z_min) > 1e-4:
        rig.location.z -= z_min
    bpy.context.view_layer.update()

    # Export clean Three.js-ready GLB!
    bpy.ops.object.select_all(action="SELECT")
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
    print(f"[Export] Saved MPFB2 CC0 GLB -> {OUTPUT_GLB} ({os.path.getsize(OUTPUT_GLB)/(1024*1024):.2f} MB)", flush=True)

    bhp.setup_studio_lighting(scene, target_height=1.68)
    bhp.render_contact_sheet(scene, OUT_RENDER, target_height=1.68)


if __name__ == "__main__":
    main()
