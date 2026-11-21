"""
Render our Leonida v2 Procedural Full-Swarm character (leonida_body.glb + leonida_head_hair.glb)
in Blender 5.3 RTX 2070 OptiX Cycles with the EXACT same studio lighting & camera angles as
our Hunyuan3D+Blender Hybrid and MPFB2 renders for 1:1 apples-to-apples comparison!
"""

import os
import sys
import bpy
from mathutils import Vector

ROOT = r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v2-full-swarm"
BODY_GLB = os.path.join(ROOT, "assets", "models", "leonida_body.glb")
HEAD_GLB = os.path.join(ROOT, "assets", "models", "leonida_head_hair.glb")
OUT_PNG = os.path.join(ROOT, "assets", "debug", "v2_procedural_cycles.png")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import blender_hybrid_process as bhp


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bhp.setup_cycles_optix(scene, samples=48)

    # Import body at (0,0,0)
    bpy.ops.import_scene.gltf(filepath=BODY_GLB)
    body_objs = set(bpy.context.scene.objects)

    # Import head+hair and mount at locked headPivot (Three.js: x=0, y=1.485, z=-0.006 -> Blender Z-up: x=0, y=+0.006, z=1.485)
    bpy.ops.import_scene.gltf(filepath=HEAD_GLB)
    head_objs = [o for o in bpy.context.scene.objects if o not in body_objs]
    head_root = bpy.data.objects.new("HeadPivot", None)
    bpy.context.collection.objects.link(head_root)
    head_root.location = Vector((0.0, 0.006, 1.485))
    for o in head_objs:
        if o.parent is None:
            o.parent = head_root

    # Ensure front faces -Y in Blender Z-Up (Three.js +Z maps to Blender -Y natively on glTF import!)
    bhp.setup_studio_lighting(scene, target_height=1.68)
    bhp.render_contact_sheet(scene, OUT_PNG, target_height=1.68)
    print("Saved v2 procedural Cycles render ->", OUT_PNG, flush=True)


if __name__ == "__main__":
    main()
