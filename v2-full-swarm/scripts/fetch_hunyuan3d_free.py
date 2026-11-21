"""
Leonida v2 — Free Open-Weights Hunyuan3D-2.1 Image-to-3D Pipeline (Zero Paid APIs)
Calls Tencent's public free Hugging Face Space (`tencent/Hunyuan3D-2.1`, fallback `tencent/Hunyuan3D-2`)
to reconstruct full PBR-textured .glb meshes directly from our lookdev reference sheets:
  1. Full-body Leonida (`crop_fullbody_front.png` -> `assets/models/leonida_hunyuan3d_raw.glb`)
  2. Close-up portrait bust (`crop_portrait_front.png` -> `assets/models/leonida_hunyuan3d_bust_raw.glb`)
"""

import os
import shutil
import sys
import time
from pathlib import Path
from PIL import Image
from gradio_client import Client, handle_file

ROOT = Path(r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v2-full-swarm")
REFS = ROOT / "assets" / "refs"
MODELS = ROOT / "assets" / "models"
MODELS.mkdir(parents=True, exist_ok=True)


def make_clean_input(src_path: Path, out_path: Path, crop_box=None):
    im = Image.open(src_path).convert("RGB")
    if crop_box is not None:
        im = im.crop(crop_box)
    # Keep tight clean portrait/figure with uniform edge-sampled border so rembg leaves zero frame seams
    w, h = im.size
    edge_col = im.getpixel((4, 4))
    side = int(max(w, h) * 1.06)
    canvas = Image.new("RGB", (side, side), edge_col)
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    canvas.save(out_path, "PNG")
    return out_path


def run_hunyuan(space_id: str, img_path: Path, out_glb: Path, octree_res: int = 384, steps: int = 30):
    print(f"\n[{space_id}] Generating PBR 3D GLB from {img_path.name} (octree={octree_res}, steps={steps})...", flush=True)
    t0 = time.time()
    client = Client(space_id, verbose=False)
    res = client.predict(
        image=handle_file(str(img_path)),
        mv_image_front=None,
        mv_image_back=None,
        mv_image_left=None,
        mv_image_right=None,
        steps=steps,
        guidance_scale=5.0,
        seed=42,
        octree_resolution=octree_res,
        check_box_rembg=True,
        num_chunks=8000,
        randomize_seed=False,
        api_name="/generation_all",
    )
    elapsed = time.time() - t0
    print(f"[{space_id}] Completed in {elapsed:.1f}s! Raw return tuple len={len(res)}", flush=True)
    # res = (white_glb, textured_glb, html_out, mesh_stats, seed)
    white_file = res[0]
    textured_file = res[1]
    stats = res[3] if len(res) > 3 else {}
    print(f"  white_file={white_file}", flush=True)
    print(f"  textured_file={textured_file}", flush=True)
    print(f"  mesh_stats={stats}", flush=True)

    chosen = textured_file or white_file
    if isinstance(chosen, dict):
        chosen = chosen.get("value") or chosen.get("path")
    if not chosen or not os.path.exists(chosen):
        raise RuntimeError(f"Output GLB missing: {chosen}")
    shutil.copy2(chosen, out_glb)
    size_mb = out_glb.stat().st_size / (1024 * 1024)
    print(f"  Saved -> {out_glb} ({size_mb:.2f} MB)", flush=True)
    return out_glb


def main():
    # Prepare seamless uniform-bg full-body front input directly from ref_01
    fb_clean = REFS / "input_hunyuan_fullbody.png"
    make_clean_input(REFS / "ref_01_studio_turnaround.png", fb_clean, crop_box=(148, 12, 502, 756))

    bust_clean = REFS / "input_hunyuan_bust.png"
    make_clean_input(REFS / "crop_portrait_front.png", bust_clean, crop_box=None)

    jobs = [
        ("fullbody", fb_clean, MODELS / "leonida_hunyuan3d_raw.glb"),
        ("bust", bust_clean, MODELS / "leonida_hunyuan3d_bust_raw.glb"),
    ]
    for label, img_p, out_p in jobs:
        ok = False
        for space_id in ["tencent/Hunyuan3D-2.1", "tencent/Hunyuan3D-2"]:
            try:
                run_hunyuan(space_id, img_p, out_p, octree_res=384, steps=30)
                ok = True
                break
            except Exception as e:
                print(f"  [{label}] {space_id} failed: {type(e).__name__}: {e}", flush=True)
        if not ok:
            print(f"  [{label}] ALL SPACES FAILED!", flush=True)
            sys.exit(1)

    print("\nALL HUNYUAN3D FREE RECONSTRUCTIONS SUCCEEDED!", flush=True)


if __name__ == "__main__":
    main()
