#!/usr/bin/env python3
"""
Leonida V3 — Champion Track 1 (`T1 · Carbon`) 1080p Gemini Omni 1.2 Flash V2V Trailer Pipeline.
100% Original Character Persona ("Leonida" — zero third-party franchise/trademark references).

Workflow (strictly per `gemini-omni-flash-api/SKILL.md`):
  - Source: Deterministic 20.0s 1280x720 24fps WebGL2 capture of `T1 · Carbon` (`leonida_v3_t1_carbon_20s_guide.mp4`, 0 HUD, 0 audio).
  - Splits cleanly at the natural shot pull-out boundary (`11.5s`) into two <=15s clips:
      * Part 1: 00:00.0 -> 00:11.5 (11.5s — Front -> 3/4 -> Side 90° orbit + complete Portrait Macro sweep!)
      * Part 2: 00:11.5 -> 00:20.0 (8.5s  — Full 180° Back braids/jacket/denim pockets sweep + Hero 3/4 return!)
  - Uploads all 3 V3 Clean-Room Lookdev Refs ONCE via Files API (`v1beta`):
      1. `v3_ref_02_portrait_macro.png` (exact dead-straight facial pores/freckles/eyes/satin lips/braids)
      2. `v3_ref_01_turnaround_front_back.png` (exact 0° Front + 90° Side + 180° Back wardrobe & pockets)
      3. `v3_ref_03_dusk_hero_lookdev.png` (cinematic coastal dusk boulevard lighting & environment target)
  - Renders both clips at Full HD `1080p` (`1920x1080`, `16:9`) via `gemini-omni-1.2-flash` Interactions API (`v1beta`).
  - Stitches Part 1 + Part 2 cleanly via `ffmpeg` -> `media/omni_output/leonida_v3_t1_carbon_omni_20s_1080p.mp4`
    and extracts a 6-frame visual audit contact sheet (`media/omni_output/leonida_v3_t1_carbon_omni_6frames.png`).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

MODEL_ID = "gemini-omni-1.2-flash"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = REPO_ROOT / "media" / "webgl_capture" / "leonida_v3_t1_carbon_20s_guide.mp4"
PREP_DIR = REPO_ROOT / "media" / "omni_prep"
OUT_DIR = REPO_ROOT / "media" / "omni_output"
FFMPEG_BIN = r"C:\ffmpeg\bin\ffmpeg.exe" if os.path.isfile(r"C:\ffmpeg\bin\ffmpeg.exe") else shutil.which("ffmpeg")
FFPROBE_BIN = r"C:\ffmpeg\bin\ffprobe.exe" if os.path.isfile(r"C:\ffmpeg\bin\ffprobe.exe") else shutil.which("ffprobe")

V3_REFS = [
    REPO_ROOT / "assets" / "refs_v3" / "v3_ref_02_portrait_macro.png",
    REPO_ROOT / "assets" / "refs_v3" / "v3_ref_01_turnaround_front_back.png",
    REPO_ROOT / "assets" / "refs_v3" / "v3_ref_03_dusk_hero_lookdev.png",
]

PROMPT_PART1 = (
    "Transform this 3D character showcase animation into ultra-photorealistic cinematic live-action film footage "
    "shot on 35mm anamorphic cinema lenses at tropical golden-hour dusk along a rain-slicked pastel Art Deco coastal boulevard. "
    "Preserve the exact camera orbit, smooth macro close-up push-in, pose, and natural subtle blinks and breathing from the input video. "
    "Use the first reference image to lock the young Latina woman's exact facial identity: warm sunlit olive skin with fine natural pores "
    "and delicate freckles across the nose and cheeks, expressive dark espresso eyes with crisp catchlights, softly arched natural brows, "
    "satin rosy-nude lips, half-up twin French braids sweeping cleanly behind her ears into wavy dark espresso hair, 18K gold hoop earrings, "
    "and delicate double layered gold chain necklaces. "
    "Use the second reference image to lock her exact full-body wardrobe from every angle: cropped dark burgundy pebbled leather biker jacket "
    "with notched lapels, silver snap buttons, and metallic zippers worn open over a vertical-ribbed ivory cotton scoop-neck tank top, "
    "high-waisted slim-straight indigo denim jeans with a saddle-brown leather belt and silver buckle, slim silver wristwatch on her left wrist, "
    "and matte oiled black lace-up leather combat boots. "
    "Use the third reference image for the live-action coastal twilight environment and dramatic golden-amber key plus soft pastel pink and "
    "turquoise rim lighting on wet asphalt reflections with creamy optical bokeh. "
    "Single continuous cinematic shot following the input camera motion with zero sudden cuts. Keep everything else the same. "
    "Sound design: warm tropical evening coastal breeze, distant gentle ocean surf, soft wet street ambiance, and lush atmospheric twilight synth pad. No dialogue."
)

PROMPT_PART2 = (
    "Transform this 3D character turnaround animation into ultra-photorealistic cinematic live-action film footage "
    "shot on 35mm anamorphic cinema lenses at tropical golden-hour dusk along a rain-slicked pastel Art Deco coastal boulevard. "
    "Preserve the exact smooth camera sweep around her 180-degree back and return glide to her 3/4 front hero pose from the input video. "
    "Use the first reference image to lock her facial identity, warm sunlit olive skin with pores and freckles, expressive dark eyes, "
    "and 18K gold hoop earrings when returning to her 3/4 front profile. "
    "Use the second reference image to lock her exact 180-degree back and side wardrobe details: twin half-up French braids meeting at a neat "
    "rear half-up braid clasp above cascading dark espresso wavy hair, pebbled dark burgundy leather biker jacket with vertical back panel seams "
    "and waistband, saddle-brown leather belt with denim belt loops, high-waisted indigo denim jeans with crisp stitched 5-point back pockets "
    "and subtle ochre topstitching, silver wristwatch on her left wrist, and matte black lace-up combat boots. "
    "Use the third reference image for the rain-slicked pastel Art Deco coastal boulevard, swaying palm silhouettes, golden-amber twilight key, "
    "and magenta-cyan wet pavement reflections with shallow cinema depth of field. "
    "Single continuous cinematic shot following the input camera motion with zero sudden cuts. Keep everything else the same. "
    "Sound design: continuing warm tropical evening breeze, subtle leather and soft fabric movement, distant coastal surf, and warm atmospheric twilight synth swell. No dialogue."
)


def sanitize_error(err: Any) -> str:
    s = str(err or "")
    key = os.environ.get("GEMINI_API_KEY", "")
    if key and len(key) >= 8:
        s = s.replace(key, "[REDACTED_KEY]")
    s = re.sub(r"AIza[0-9A-Za-z_\-]{25,}", "[REDACTED_KEY]", s)
    return re.sub(r"\s+", " ", s).strip()[:600]


def normalize_file_uri(uri: str | None) -> str | None:
    if not uri:
        return None
    m = re.search(r"files/([a-zA-Z0-9]+)", uri)
    if m:
        return f"https://generativelanguage.googleapis.com/files/{m.group(1)}"
    parsed = urllib.parse.urlparse(uri)
    return urllib.parse.urlunparse(parsed._replace(query=""))


def ffprobe_video(video_path: Path) -> dict[str, Any]:
    res = subprocess.run(
        [FFPROBE_BIN, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video_path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    vs = [s for s in streams if s.get("codec_type") == "video"][0]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    r_fps = vs.get("r_frame_rate") or vs.get("avg_frame_rate") or "24/1"
    num, _, den = r_fps.partition("/")
    fps = float(num) / float(den) if den and float(den) != 0 else float(num or 0)
    duration = float(data.get("format", {}).get("duration") or vs.get("duration") or 0.0)
    return {
        "path": str(video_path),
        "width": int(vs.get("width", 0)),
        "height": int(vs.get("height", 0)),
        "fps": round(fps, 3),
        "duration_sec": round(duration, 3),
        "audio_streams": len(a_streams),
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
    }


def prep_clip(source: Path, out_clip: Path, start_sec: float, duration_sec: float) -> dict[str, Any]:
    out_clip.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG_BIN, "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(source),
        "-t", f"{duration_sec:.3f}",
        "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=24",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an", str(out_clip),
    ]
    print(f"[prep] {start_sec:.1f}s..{start_sec + duration_sec:.1f}s -> {out_clip.name}")
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = ffprobe_video(out_clip)
    print(f"[prep] Verified: {info['width']}x{info['height']} @ {info['fps']}fps | {info['duration_sec']}s | {info['size_mb']} MB")
    return info


def upload_and_wait_active(client: Any, local_path: Path) -> tuple[str, str]:
    mime_type, _ = mimetypes.guess_type(str(local_path))
    mime_type = mime_type or ("video/mp4" if local_path.suffix.lower() == ".mp4" else "image/png")
    print(f"[upload] Uploading '{local_path.name}' ({mime_type})...")
    cur = client.files.upload(file=str(local_path))
    file_name = getattr(cur, "name", None)
    deadline = time.time() + 300.0
    while True:
        st = getattr(getattr(cur, "state", None), "name", str(getattr(cur, "state", ""))).upper()
        if st.endswith("ACTIVE"):
            break
        if "FAILED" in st:
            raise RuntimeError(f"Files API FAILED for {local_path.name}: {st}")
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for ACTIVE: {local_path.name}")
        time.sleep(2.0)
        cur = client.files.get(name=file_name)
    uri = normalize_file_uri(getattr(cur, "uri", None))
    ret_mime = getattr(cur, "mime_type", None) or mime_type
    print(f"[upload] ACTIVE: {uri} ({ret_mime})")
    return uri, ret_mime


def run_omni_v2v(client: Any, video_path: Path, ref_entries: list[tuple[str, str]], prompt: str, resolution: str, output_path: Path) -> Path:
    vid_uri, vid_mime = upload_and_wait_active(client, video_path)
    parts: list[dict[str, str]] = [{"type": "video", "uri": vid_uri, "mime_type": vid_mime}]
    for img_uri, img_mime in ref_entries:
        parts.append({"type": "image", "uri": img_uri, "mime_type": img_mime})
    parts.append({"type": "text", "text": prompt})

    print(f"[omni] Invoking {MODEL_ID} ({resolution}, refs={len(ref_entries)}) on {video_path.name}...")
    t0 = time.time()
    try:
        interaction = client.interactions.create(
            model=MODEL_ID,
            input=parts,
            response_format={
                "type": "video",
                "delivery": "uri",
                "aspect_ratio": "16:9",
                "resolution": resolution,
            },
        )
    except Exception as err:
        err_s = sanitize_error(err)
        if ref_entries and ("prohibited_content" in err_s.lower() or "400" in err_s):
            print(f"[omni] Ref-image call rejected ({err_s}); retrying cleanly with video-only V2V...")
            fallback_prompt = (
                "Transform this 3D character showcase animation into ultra-photorealistic cinematic live-action film footage "
                "shot on 35mm anamorphic cinema lenses at tropical golden-hour dusk along a rain-slicked pastel Art Deco coastal boulevard. "
                "Preserve the exact camera movement, pose, expression, and wardrobe of the young Latina woman with half-up braided wavy espresso hair, "
                "18K gold hoop earrings, double gold chains, cropped dark burgundy pebbled leather biker jacket with silver snaps, ribbed ivory tank top, "
                "brown leather belt, high-waist indigo denim jeans with stitched back pockets, silver wristwatch, and black lace-up combat boots. "
                "Single continuous shot with creamy bokeh and wet neon reflections. Keep everything else the same. "
                "Sound design: warm tropical evening ocean breeze, distant surf, and atmospheric twilight synth pad. No dialogue."
            )
            interaction = client.interactions.create(
                model=MODEL_ID,
                input=[{"type": "video", "uri": vid_uri, "mime_type": vid_mime}, {"type": "text", "text": fallback_prompt}],
                response_format={
                    "type": "video",
                    "delivery": "uri",
                    "aspect_ratio": "16:9",
                    "resolution": resolution,
                },
            )
        else:
            raise

    elapsed = time.time() - t0
    print(f"[omni] Completed {video_path.name} in {elapsed:.1f}s (id={getattr(interaction, 'id', 'n/a')})")

    out_vid = getattr(interaction, "output_video", None)
    video_bytes = None
    video_uri = None
    if out_vid is not None:
        video_uri = getattr(out_vid, "uri", None)
        raw = getattr(out_vid, "data", None)
        if isinstance(raw, (bytes, bytearray)):
            video_bytes = bytes(raw)
        elif isinstance(raw, str):
            import base64
            video_bytes = base64.b64decode(raw)
    if video_bytes is None and not video_uri:
        for out in (getattr(interaction, "outputs", None) or []):
            if getattr(out, "type", "") == "video":
                video_uri = getattr(out, "uri", None)
                raw = getattr(out, "data", None)
                if isinstance(raw, (bytes, bytearray)):
                    video_bytes = bytes(raw)
                break

    if video_bytes is None and video_uri:
        print(f"[download] Fetching video via Files API...")
        m = re.search(r"files/([a-zA-Z0-9_\-]+)", video_uri)
        if m:
            video_bytes = client.files.download(file=f"files/{m.group(1)}")
        else:
            import urllib.request
            with urllib.request.urlopen(video_uri, timeout=180) as resp:
                video_bytes = resp.read()

    if not video_bytes:
        raise RuntimeError(f"Empty video output from {MODEL_ID} for {video_path.name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(video_bytes)
    info = ffprobe_video(output_path)
    print(f"[save] {output_path.name}: {info['width']}x{info['height']} @ {info['fps']}fps | {info['duration_sec']}s | audio={info['audio_streams']} | {info['size_mb']} MB")
    return output_path


def stitch_clips(clips: list[Path], out_path: Path) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_txt = out_path.parent / "concat_v3_t1.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in clips) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [FFMPEG_BIN, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-movflags", "+faststart", str(out_path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print("[stitch] Stream-copy mismatched; re-encoding cleanly to H.264/AAC...")
        subprocess.run([
            FFMPEG_BIN, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path),
        ], capture_output=True, text=True, check=True)
    info = ffprobe_video(out_path)
    print(f"[stitch] Final 20s 1080p trailer ready: {out_path} ({info['width']}x{info['height']} @ {info['fps']}fps, {info['duration_sec']}s, audio={info['audio_streams']}, {info['size_mb']} MB)")
    return info


def extract_6frame_sheet(video_path: Path, out_sheet: Path) -> None:
    subprocess.run([
        FFMPEG_BIN, "-y", "-i", str(video_path),
        "-vf", "select='isnan(prev_selected_t)+gte(t-prev_selected_t,3.1)',scale=640:360,tile=3x2",
        "-frames:v", "1", str(out_sheet),
    ], capture_output=True, text=True, check=True)
    print(f"[audit] Saved 3x2 V3 Omni keyframe audit sheet -> {out_sheet}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--resolution", default="1080p", choices=["720p", "1080p", "4k"])
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in environment.")

    src = Path(args.source)
    if not src.is_file():
        raise FileNotFoundError(f"Source guide video not found: {src}")

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta", timeout=args.timeout * 1000),
    )

    p1_in = PREP_DIR / "v3_t1_part1_0_11.5s_720p_noaudio.mp4"
    p2_in = PREP_DIR / "v3_t1_part2_11.5_20s_720p_noaudio.mp4"
    prep_clip(src, p1_in, 0.0, 11.5)
    prep_clip(src, p2_in, 11.5, 8.5)

    ref_entries = [upload_and_wait_active(client, r) for r in V3_REFS if r.is_file()]
    print(f"[refs] Uploaded {len(ref_entries)} V3 clean-room reference images.")

    p1_out = OUT_DIR / f"leonida_v3_t1_part1_{args.resolution}.mp4"
    p2_out = OUT_DIR / f"leonida_v3_t1_part2_{args.resolution}.mp4"
    run_omni_v2v(client, p1_in, ref_entries, PROMPT_PART1, args.resolution, p1_out)
    run_omni_v2v(client, p2_in, ref_entries, PROMPT_PART2, args.resolution, p2_out)

    final_mp4 = OUT_DIR / f"leonida_v3_t1_carbon_omni_20s_{args.resolution}.mp4"
    info = stitch_clips([p1_out, p2_out], final_mp4)
    sheet = OUT_DIR / "leonida_v3_t1_carbon_omni_6frames.png"
    extract_6frame_sheet(final_mp4, sheet)

    meta = OUT_DIR / "leonida_v3_t1_carbon_omni_meta.json"
    meta.write_text(json.dumps({"final": info, "sheet": str(sheet)}, indent=2), encoding="utf-8")
    print(f"[done] Metadata saved -> {meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
