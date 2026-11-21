"""
Leonida v2 — Free Open-Weights Microsoft TRELLIS.2 (4B Native PBR 3D) Pipeline
Reconstructs full 2048x2048 PBR-textured .glb meshes directly from our lookdev reference sheets
using Microsoft's official free Hugging Face Space (`microsoft/TRELLIS.2`), with automatic
fallback to `trellis-community/TRELLIS` (multi-view) if ZeroGPU throttles.
"""

import os
import shutil
import sys
import time
from pathlib import Path
from gradio_client import Client, handle_file

ROOT = Path(r"C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v2-full-swarm")
REFS = ROOT / "assets" / "refs"
MODELS = ROOT / "assets" / "models"
MODELS.mkdir(parents=True, exist_ok=True)


def extract_filepath(obj):
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return obj.get("path") or obj.get("value") or obj.get("url")
    return None


def run_trellis2(img_path: Path, out_glb: Path, resolution: str = "1024", decimation: int = 120000, tex_size: int = 2048):
    print(f"\n[microsoft/TRELLIS.2] Reconstructing {img_path.name} (res={resolution}, tris={decimation}, tex={tex_size})...", flush=True)
    t0 = time.time()
    client = Client("microsoft/TRELLIS.2", verbose=False)
    client.predict(api_name="/start_session")
    pre = client.predict(input=handle_file(str(img_path)), api_name="/preprocess_image")
    pre_path = extract_filepath(pre)
    print(f"  Preprocessed image in {time.time()-t0:.1f}s -> {pre_path}", flush=True)

    t1 = time.time()
    client.predict(
        image=handle_file(pre_path) if pre_path and os.path.exists(pre_path) else pre,
        seed=42,
        resolution=resolution,
        ss_guidance_strength=7.5,
        ss_guidance_rescale=0.7,
        ss_sampling_steps=12,
        ss_rescale_t=5.0,
        shape_slat_guidance_strength=7.5,
        shape_slat_guidance_rescale=0.5,
        shape_slat_sampling_steps=12,
        shape_slat_rescale_t=3.0,
        tex_slat_guidance_strength=1.0,
        tex_slat_guidance_rescale=0.0,
        tex_slat_sampling_steps=12,
        tex_slat_rescale_t=3.0,
        api_name="/image_to_3d",
    )
    print(f"  3D PBR latent generated in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    ext = client.predict(
        decimation_target=decimation,
        texture_size=tex_size,
        api_name="/extract_glb",
    )
    glb_src = extract_filepath(ext[1]) or extract_filepath(ext[0])
    if not glb_src or not os.path.exists(glb_src):
        raise RuntimeError(f"TRELLIS.2 GLB missing: {ext}")
    shutil.copy2(glb_src, out_glb)
    mb = out_glb.stat().st_size / (1024 * 1024)
    print(f"  Extracted GLB in {time.time()-t2:.1f}s -> {out_glb} ({mb:.2f} MB) | Total {time.time()-t0:.1f}s", flush=True)
    return out_glb


def run_trellis1_mv(img_paths: list[Path], out_glb: Path, tex_size: int = 2048):
    print(f"\n[trellis-community/TRELLIS] Multi-View reconstructing {[p.name for p in img_paths]}...", flush=True)
    t0 = time.time()
    client = Client("trellis-community/TRELLIS", verbose=False)
    client.predict(api_name="/start_session")
    gallery_in = [{"image": handle_file(str(p)), "caption": None} for p in img_paths]
    pre_gallery = client.predict(images=gallery_in, api_name="/preprocess_images")
    res = client.predict(
        image=None,
        multiimages=pre_gallery,
        seed=42,
        ss_guidance_strength=7.5,
        ss_sampling_steps=12,
        slat_guidance_strength=3.0,
        slat_sampling_steps=12,
        multiimage_algo="stochastic",
        mesh_simplify=0.92,
        texture_size=tex_size,
        api_name="/generate_and_extract_glb",
    )
    glb_src = extract_filepath(res[2]) or extract_filepath(res[1])
    if not glb_src or not os.path.exists(glb_src):
        raise RuntimeError(f"TRELLIS MV GLB missing: {res}")
    shutil.copy2(glb_src, out_glb)
    mb = out_glb.stat().st_size / (1024 * 1024)
    print(f"  Saved MV GLB in {time.time()-t0:.1f}s -> {out_glb} ({mb:.2f} MB)", flush=True)
    return out_glb


def main():
    fb_img = REFS / "input_hunyuan_fullbody.png"
    bust_img = REFS / "input_hunyuan_bust.png"

    results = {}

    # 1. Full-Body via microsoft/TRELLIS.2 (4B Native PBR!)
    fb_out = MODELS / "leonida_trellis2_raw.glb"
    try:
        run_trellis2(fb_img, fb_out, resolution="1024", decimation=120000, tex_size=2048)
        results["trellis2_fullbody"] = str(fb_out)
    except Exception as e:
        print(f"  TRELLIS.2 fullbody failed ({type(e).__name__}: {e}), trying 512 res...", flush=True)
        try:
            run_trellis2(fb_img, fb_out, resolution="512", decimation=100000, tex_size=2048)
            results["trellis2_fullbody"] = str(fb_out)
        except Exception as e2:
            print(f"  TRELLIS.2 512 fallback failed ({type(e2).__name__}: {e2}), trying trellis-community MV...", flush=True)
            mv_out = MODELS / "leonida_trellis_mv_raw.glb"
            run_trellis1_mv(
                [REFS / "crop_fullbody_front.png", REFS / "crop_fullbody_34.png", REFS / "crop_fullbody_side.png"],
                mv_out,
                tex_size=2048,
            )
            shutil.copy2(mv_out, fb_out)
            results["trellis_mv_fullbody"] = str(fb_out)

    # 2. Close-Up Portrait Bust via microsoft/TRELLIS.2
    bust_out = MODELS / "leonida_trellis2_bust_raw.glb"
    try:
        run_trellis2(bust_img, bust_out, resolution="1024", decimation=100000, tex_size=2048)
        results["trellis2_bust"] = str(bust_out)
    except Exception as e:
        print(f"  TRELLIS.2 bust failed ({type(e).__name__}: {e}) — continuing with fullbody!", flush=True)

    print("\nSUMMARY:", results, flush=True)


if __name__ == "__main__":
    main()
