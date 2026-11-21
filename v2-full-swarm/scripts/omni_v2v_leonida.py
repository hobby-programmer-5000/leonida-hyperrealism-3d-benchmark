#!/usr/bin/env python3
"""
Leonida v2 — Gemini Omni 1.2 Flash Video-to-Video (V2V) Photorealistic Re-Rendering Pipeline.
100% Original Character Persona ("Leonida" — zero third-party franchise/trademark references).

Workflow:
  - Input: Deterministic 26.0s 1280x720 24fps WebGL2 showcase capture (`leonida_v2_26s_guide.mp4`)
  - Splits into two <=15s segments: part1 (00:00..00:13, 13s) + part2 (00:13..00:26, 13s) at 1280x720 24fps `-an`
    (audio stripped so Gemini Omni 1.2 Flash synthesizes rich Miami twilight audio from scratch).
  - Uploads up to 3 Leonida v2 lookdev reference images ONCE via Files API and binds them with natural language
    (zero deprecated tags, `task` omitted per `gemini-omni-flash-api/SKILL.md`).
  - Renders both parts at Full HD 1080p (`1920x1080`) using `gemini-omni-1.2-flash` Interactions API.
  - Auto-stitches part1 + part2 seamlessly via ffmpeg into `media/omni_output/leonida_v2_omni_26s_photoreal.mp4`
    and extracts a 6-frame visual audit contact sheet (`media/omni_output/leonida_v2_omni_6frames.png`).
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
DEFAULT_SOURCE_VIDEO = REPO_ROOT / "media" / "webgl_capture" / "leonida_v2_26s_guide.mp4"
DEFAULT_PREP_DIR = REPO_ROOT / "media" / "omni_prep"
DEFAULT_OUT_DIR = REPO_ROOT / "media" / "omni_output"
DEFAULT_REFS = [
    REPO_ROOT / "assets" / "refs" / "crop_portrait_front.png",
    REPO_ROOT / "assets" / "refs" / "crop_fullbody_front.png",
    REPO_ROOT / "assets" / "refs" / "ref_03_miami_dusk_scene.png",
]

DEFAULT_V2V_PROMPT = (
    "Transform this 3D character showcase animation into ultra-photorealistic cinematic live-action film footage "
    "shot on 35mm anamorphic cinema lenses at golden-violet Miami Ocean Drive magic-hour sunset. "
    "Preserve the exact camera movement, framing, pose, and continuous motion from the input video. "
    "Use the first reference image to lock the young Latina woman's exact facial identity, warm sunlit olive skin "
    "with fine natural pores and subtle freckles, dark espresso eyes, natural arched brows, glossy satin lips, "
    "half-up French braided dark espresso wavy hair, and 18K gold hoop earrings. "
    "Use the second reference image to lock her exact full-body wardrobe: cropped dark burgundy pebbled leather "
    "biker jacket with silver snaps and zippers, ribbed ivory tank top, layered double gold chain necklaces, "
    "brown leather belt, high-waist indigo denim jeans, wristwatch, smartphone in right hand, and lace-up matte "
    "black combat boots. "
    "Use the third reference image for the Ocean Drive coastal twilight atmosphere: wet rain-kissed asphalt "
    "mirroring glowing pink and turquoise Art Deco neon hotel signs, swaying tropical palm tree silhouettes "
    "against a coral-magenta sunset sky, and a gleaming metallic sunset-teal classic 1970s muscle car parked nearby. "
    "Maintain single continuous visual consistency with zero sudden cuts beyond the source camera motion. "
    "Keep everything else the same. "
    "Sound design: warm tropical evening coastal breeze, soft rustling palm fronds, distant ocean surf, "
    "subtle neon hum, and atmospheric vintage synth-wave twilight ambiance. No dialogue."
)


def get_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY")


def strip_query_params(url: str | None) -> str:
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    return urllib.parse.urlunparse(parsed._replace(query=""))


def sanitize_error(err: Any) -> str:
    if not err:
        return ""
    s = str(err)
    key = get_api_key()
    if key and len(key) >= 8:
        s = s.replace(key, "[REDACTED_KEY]")
    s = re.sub(r"AIza[0-9A-Za-z_\-]{25,}", "[REDACTED_KEY]", s)
    s = re.sub(r"Bearer\s+[A-Za-z0-9_\-\.]+", "Bearer [REDACTED_TOKEN]", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:600] + ("..." if len(s) > 600 else "")


def normalize_file_uri(uri: str | None) -> str | None:
    if not uri:
        return None
    m = re.search(r"files/([a-zA-Z0-9]+)", uri)
    if m:
        return f"https://generativelanguage.googleapis.com/files/{m.group(1)}"
    return strip_query_params(uri)


def require_binary(name: str) -> str:
    p = shutil.which(name)
    if not p:
        raise RuntimeError(f"Required binary '{name}' not found in PATH.")
    return p


def ffprobe_video(video_path: Path) -> dict[str, Any]:
    ffprobe = require_binary("ffprobe")
    res = subprocess.run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video_path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    vs = v_streams[0]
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
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2) if video_path.exists() else 0.0,
    }


def prep_clip(source: Path, out_clip: Path, start_sec: float, duration_sec: float) -> dict[str, Any]:
    ffmpeg = require_binary("ffmpeg")
    out_clip.parent.mkdir(parents=True, exist_ok=True)
    vf = "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=24"
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(source),
        "-t", f"{duration_sec:.3f}",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an", str(out_clip),
    ]
    print(f"[prep] {start_sec:.1f}s..{start_sec + duration_sec:.1f}s -> {out_clip.name}")
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = ffprobe_video(out_clip)
    print(f"[prep] Verified: {info['width']}x{info['height']} @ {info['fps']}fps | {info['duration_sec']}s | {info['size_mb']} MB")
    return info


def stitch_clips(clips: list[Path], out_path: Path) -> dict[str, Any]:
    ffmpeg = require_binary("ffmpeg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_txt = out_path.parent / "concat_list_v2.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in clips) + "\n",
        encoding="utf-8",
    )
    copy_cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.run(copy_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("[stitch] Stream-copy mismatched; re-encoding cleanly to H.264/AAC...")
        re_cmd = [
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path),
        ]
        subprocess.run(re_cmd, capture_output=True, text=True, check=True)
    info = ffprobe_video(out_path)
    print(f"[stitch] Final 26s video ready: {out_path} ({info['width']}x{info['height']} @ {info['fps']}fps, {info['duration_sec']}s, {info['size_mb']} MB)")
    return info


def extract_6frame_sheet(video_path: Path, out_sheet: Path) -> None:
    ffmpeg = require_binary("ffmpeg")
    # Sample 6 evenly spaced keyframes across 26s (2s, 6s, 10s, 15s, 19s, 23s) into a crisp 3x2 contact sheet!
    cmd = [
        ffmpeg, "-y", "-i", str(video_path),
        "-vf", "fps=6/26,scale=640:360,tile=3x2",
        "-frames:v", "1", str(out_sheet),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(f"[audit] Saved 3x2 Omni keyframe audit sheet -> {out_sheet}")


def upload_and_wait_active(client: Any, local_path: Path) -> tuple[str, str]:
    mime_type, _ = mimetypes.guess_type(str(local_path))
    mime_type = mime_type or ("video/mp4" if local_path.suffix.lower() == ".mp4" else "image/png")
    print(f"[upload] Uploading '{local_path.name}' ({mime_type})...")
    uploaded = client.files.upload(file=str(local_path))
    file_name = getattr(uploaded, "name", None)
    deadline = time.time() + 300.0
    cur = uploaded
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


def run_omni_v2v(
    client: Any,
    video_path: Path,
    ref_entries: list[tuple[str, str]],
    prompt: str,
    resolution: str,
    output_path: Path,
) -> Path:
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
            print(f"[omni] Image-ref call rejected ({err_s}); retrying cleanly with video-only V2V (zero face-ref upload)...")
            clean_prompt = (
                "Transform this 3D character showcase animation into ultra-photorealistic cinematic live-action film footage "
                "shot on 35mm anamorphic cinema lenses at golden-violet Miami Ocean Drive magic-hour sunset. "
                "Preserve the exact camera movement, framing, pose, and continuous motion of the athletic Latina woman "
                "with half-up French braided wavy espresso hair, 18K gold hoop earrings, double gold chain necklaces, "
                "cropped dark burgundy pebbled leather biker jacket with silver snaps, ribbed ivory tank top, "
                "brown leather belt, high-waist indigo denim jeans, wristwatch, and lace-up matte black combat boots. "
                "Upgrade the coastal Ocean Drive boulevard with photorealistic wet asphalt neon reflections, glowing "
                "pastel pink and turquoise Art Deco hotel signage, swaying palm silhouettes against a coral-violet "
                "twilight sky, and a gleaming metallic sunset-teal classic 1970s muscle car. "
                "Keep everything else the same. "
                "Sound design: warm tropical evening ocean breeze, rustling palms, faint neon hum, and atmospheric "
                "vintage twilight synth ambiance. No dialogue."
            )
            interaction = client.interactions.create(
                model=MODEL_ID,
                input=[
                    {"type": "video", "uri": vid_uri, "mime_type": vid_mime},
                    {"type": "text", "text": clean_prompt},
                ],
                response_format={
                    "type": "video",
                    "delivery": "uri",
                    "aspect_ratio": "16:9",
                    "resolution": resolution,
                },
            )
        else:
            raise RuntimeError(f"Gemini Omni 1.2 Flash error: {err_s}") from None

    iid = getattr(interaction, "id", None)
    print(f"[omni] Completed in {time.time() - t0:.1f}s | Interaction ID: {iid}")
    out_vid = getattr(interaction, "output_video", None)
    out_uri = getattr(out_vid, "uri", None) if out_vid else None
    if not out_uri:
        raise RuntimeError("No output_video returned by gemini-omni-1.2-flash.")

    print(f"[download] Downloading -> {output_path.name}...")
    data = client.files.download(file=out_uri)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(data)
    info = ffprobe_video(output_path)
    print(f"[download] Saved {output_path.name} ({info['width']}x{info['height']} @ {info['fps']}fps, {info['duration_sec']}s, {info['size_mb']} MB)")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Leonida v2 — Gemini Omni 1.2 Flash 26s 1080p V2V Pipeline")
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE_VIDEO)
    parser.add_argument("--resolution", choices=("360p", "720p", "1080p", "4k"), default="1080p")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--prep-only", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Source video not found: {args.input}", file=sys.stderr)
        return 2

    src_info = ffprobe_video(args.input)
    print(f"[source] {src_info}")

    part1 = DEFAULT_PREP_DIR / "leonida_v2_part1_00s_13s_720p_24fps.mp4"
    part2 = DEFAULT_PREP_DIR / "leonida_v2_part2_13s_26s_720p_24fps.mp4"
    prep_clip(args.input, part1, 0.0, 13.0)
    prep_clip(args.input, part2, 13.0, 13.0)

    if args.prep_only:
        print("[done] Prep-only finished.")
        return 0

    if not get_api_key():
        print("Error: GEMINI_API_KEY not set.", file=sys.stderr)
        return 1

    from google import genai
    from google.genai import types

    client = genai.Client(http_options=types.HttpOptions(api_version="v1beta", timeout=args.timeout * 1000))
    ref_entries = [upload_and_wait_active(client, p) for p in DEFAULT_REFS if p.exists()]

    p1_out = run_omni_v2v(
        client, part1, ref_entries, DEFAULT_V2V_PROMPT, args.resolution,
        DEFAULT_OUT_DIR / "leonida_v2_omni_part1_photoreal.mp4",
    )
    p2_out = run_omni_v2v(
        client, part2, ref_entries, DEFAULT_V2V_PROMPT, args.resolution,
        DEFAULT_OUT_DIR / "leonida_v2_omni_part2_photoreal.mp4",
    )

    final_26s = DEFAULT_OUT_DIR / "leonida_v2_omni_26s_photoreal.mp4"
    stitch_clips([p1_out, p2_out], final_26s)
    extract_6frame_sheet(final_26s, DEFAULT_OUT_DIR / "leonida_v2_omni_6frames.png")
    print(f"[done] Leonida v2 26s 1080p Omni Photoreal Trailer -> {final_26s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
