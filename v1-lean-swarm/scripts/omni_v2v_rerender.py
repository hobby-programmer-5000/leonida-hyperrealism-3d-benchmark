#!/usr/bin/env python3
"""
Gemini Omni 1.2 Flash Video-to-Video (V2V) Photorealistic Re-Rendering Pipeline
for the GTA VI Lucia Caminos WebGL Showcase.

Workflows:
  - --mode hero-10s : Trims 00:04-00:14 (10s, 1280x720, 24fps, audio stripped) -> 1 Omni 1.2 Flash V2V call.
  - --mode full-26s : Slices into part1 (00:00-00:13, 13s) + part2 (00:13-00:26, 13s) at 1280x720, 24fps, -an
                      -> 2 Omni 1.2 Flash V2V calls (with optional up to 6 --image identity refs)
                      -> auto-stitches via ffmpeg concat demuxer into lucia_omni_26s_photoreal.mp4.

Strictly uses the official google-genai Interactions API + Files API with model "gemini-omni-1.2-flash".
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
DEFAULT_SOURCE_VIDEO = str(REPO_ROOT / "media" / "webgl_capture" / "lucia_gta6_showcase.mp4")
DEFAULT_PREP_DIR = REPO_ROOT / "media" / "omni_prep"
DEFAULT_OUT_DIR = REPO_ROOT / "media" / "omni_output"
VALID_RESOLUTIONS = ("360p", "720p", "1080p", "4k")
VALID_ASPECT_RATIOS = ("16:9", "9:16")
MAX_REFERENCE_IMAGES = 6
MAX_EDIT_CLIP_SECONDS = 15.0

DEFAULT_V2V_PROMPT = (
    "Transform this 3D animation into ultra-photorealistic cinematic live-action film footage "
    "shot on 35mm anamorphic cinema lenses at Miami magic-hour sunset. "
    "Keep the exact camera movement, framing, pose, and character continuity of the athletic Latina woman "
    "with braided wavy espresso hair, gold hoop earrings, layered gold necklace, cropped burgundy pebbled "
    "leather biker jacket, ribbed cream tank top, indigo denim jeans, and dark combat boots. "
    "Upgrade the coastal Ocean Drive street with photorealistic wet asphalt neon reflections, glowing pastel "
    "Art Deco hotel signage, swaying palm silhouettes against a coral-violet sunset sky, and a gleaming "
    "metallic teal classic 1970s muscle car. "
    "Keep everything else the same. "
    "Sound design: warm tropical evening ocean breeze, rustling palms, faint neon hum, "
    "and atmospheric twilight synth ambiance. No dialogue."
)


def get_api_key() -> str | None:
    """Reads GEMINI_API_KEY strictly from environment."""
    return os.environ.get("GEMINI_API_KEY")


def strip_query_params(url: str | None) -> str:
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    return urllib.parse.urlunparse(parsed._replace(query=""))


def sanitize_error(err: Any) -> str:
    """Redacts API keys, OAuth tokens, query credentials, and internal hosts from error strings."""
    if not err:
        return ""

    err_str = str(err)
    key = get_api_key()
    if key and len(key) >= 8:
        err_str = err_str.replace(key, "[REDACTED_KEY]")

    err_str = re.sub(r"AIza[0-9A-Za-z_\-]{25,}", "[REDACTED_KEY]", err_str)
    err_str = re.sub(r"AQ\.[0-9A-Za-z_\-]{18,}", "[REDACTED_KEY]", err_str)
    err_str = re.sub(r"ya29\.[0-9A-Za-z_\-]+", "[REDACTED_TOKEN]", err_str)
    err_str = re.sub(r"Bearer\s+[A-Za-z0-9_\-\.]+", "Bearer [REDACTED_TOKEN]", err_str, flags=re.IGNORECASE)
    err_str = re.sub(
        r"([?&](?:key|api_key|apiKey|access_token|auth|signature)=)[^&\s\"'<>()]+",
        r"\1[REDACTED]",
        err_str,
    )
    err_str = re.sub(r"https?://[a-zA-Z0-9.\-_]*\.corp\.goog[^\s\"'<>)]*", "[INTERNAL_HOST]", err_str)
    err_str = re.sub(r"\bbody\s*=.*\Z", "body=[REDACTED_BODY]", err_str, flags=re.IGNORECASE | re.DOTALL)
    err_str = re.sub(r"\s+", " ", err_str).strip()
    return err_str[:500] + ("..." if len(err_str) > 500 else "")


def normalize_file_uri(uri: str | None) -> str | None:
    if not uri:
        return None
    m = re.search(r"files/([a-zA-Z0-9]+)", uri)
    if m:
        return f"https://generativelanguage.googleapis.com/files/{m.group(1)}"
    return strip_query_params(uri)


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Required binary '{name}' not found in PATH.")
    return path


def ffprobe_video(video_path: Path) -> dict[str, Any]:
    """Inspects a video file via ffprobe and returns structured dimensions, fps, duration, and audio stream count."""
    ffprobe = require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not v_streams:
        raise RuntimeError(f"No video stream found in '{video_path}'.")
    vs = v_streams[0]

    # Parse rational frame rate (e.g. "24/1" or "60000/1001")
    r_fps = vs.get("r_frame_rate") or vs.get("avg_frame_rate") or "0/1"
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
        "size_bytes": video_path.stat().st_size if video_path.exists() else 0,
    }


def prep_clip_with_ffmpeg(
    source_video: Path,
    output_clip: Path,
    start_sec: float,
    duration_sec: float,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
    strip_audio: bool = True,
) -> dict[str, Any]:
    """Trims, scales/pads cleanly to 1280x720 without distortion, converts to 24fps, and strips audio."""
    if duration_sec > MAX_EDIT_CLIP_SECONDS:
        raise ValueError(
            f"Omni 1.2 Flash input edit clip must be <= {MAX_EDIT_CLIP_SECONDS}s (requested {duration_sec}s)."
        )

    ffmpeg = require_binary("ffmpeg")
    output_clip.parent.mkdir(parents=True, exist_ok=True)

    # Preserve exact 16:9 aspect ratio via proportional scale + centered black pad (zero stretching)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1,fps={fps}"
    )

    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(source_video),
        "-t",
        f"{duration_sec:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if strip_audio:
        cmd.append("-an")
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    cmd.append(str(output_clip))

    print(f"[prep] Trimming {start_sec:.1f}s..{start_sec + duration_sec:.1f}s ({duration_sec:.1f}s) -> {output_clip}")
    subprocess.run(cmd, capture_output=True, text=True, check=True)

    info = ffprobe_video(output_clip)
    print(
        f"[prep] Verified: {info['width']}x{info['height']} @ {info['fps']}fps | "
        f"duration={info['duration_sec']}s | audio_streams={info['audio_streams']} | "
        f"size={info['size_bytes'] / (1024 * 1024):.2f} MB"
    )
    return info


def stitch_clips_with_ffmpeg(clip_paths: list[Path], final_output: Path) -> dict[str, Any]:
    """Concatenates rendered V2V parts seamlessly using ffmpeg concat demuxer (with re-encode fallback)."""
    ffmpeg = require_binary("ffmpeg")
    final_output.parent.mkdir(parents=True, exist_ok=True)
    concat_file = final_output.parent / "concat_list.txt"

    lines = []
    for p in clip_paths:
        posix_path = p.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{posix_path}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Try lossless stream copy first; fall back to clean H.264/AAC re-encode if stream params differ
    copy_cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(final_output),
    ]
    proc = subprocess.run(copy_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("[stitch] Stream-copy concat mismatched; falling back to clean H.264/AAC re-encode...")
        reencode_cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(final_output),
        ]
        subprocess.run(reencode_cmd, capture_output=True, text=True, check=True)

    info = ffprobe_video(final_output)
    print(
        f"[stitch] Final 26s stitched video ready: {final_output} "
        f"({info['width']}x{info['height']} @ {info['fps']}fps, {info['duration_sec']}s)"
    )
    return info


def upload_and_wait_active(client: Any, local_path: Path, poll_interval: float = 2.0, max_wait: float = 300.0) -> tuple[str, str]:
    """Uploads a local video/image via client.files.upload and polls client.files.get until ACTIVE."""
    mime_type, _ = mimetypes.guess_type(str(local_path))
    if not mime_type:
        mime_type = "video/mp4" if local_path.suffix.lower() == ".mp4" else "image/png"

    print(f"[upload] Uploading '{local_path}' ({mime_type}) via Files API...")
    uploaded = client.files.upload(file=str(local_path))
    file_name = getattr(uploaded, "name", None)
    if not file_name:
        raise RuntimeError(f"Files API upload returned no file name for '{local_path}'.")

    deadline = time.time() + max_wait
    current = uploaded
    while True:
        state_obj = getattr(current, "state", None)
        state_str = getattr(state_obj, "name", str(state_obj or "")).upper()
        if state_str.endswith("ACTIVE"):
            break
        if "FAILED" in state_str:
            raise RuntimeError(f"Files API processing failed for '{local_path}' (state={state_str}).")
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for '{local_path}' to become ACTIVE.")
        time.sleep(poll_interval)
        current = client.files.get(name=file_name)

    uri = normalize_file_uri(getattr(current, "uri", None))
    returned_mime = getattr(current, "mime_type", None) or mime_type
    if not uri:
        raise RuntimeError(f"Files API did not return a URI for '{local_path}'.")
    print(f"[upload] ACTIVE: {strip_query_params(uri)} ({returned_mime})")
    return uri, returned_mime


def build_interactions_payload(
    video_uri: str,
    video_mime: str,
    ref_image_entries: list[tuple[str, str]],
    prompt: str,
    aspect_ratio: str,
    resolution: str,
) -> dict[str, Any]:
    """Builds the exact Interactions API payload for gemini-omni-1.2-flash (zero deprecated tags, task unset)."""
    input_parts: list[dict[str, str]] = [
        {"type": "video", "uri": video_uri, "mime_type": video_mime},
    ]
    for img_uri, img_mime in ref_image_entries:
        input_parts.append({"type": "image", "uri": img_uri, "mime_type": img_mime})

    final_prompt = prompt.strip()
    if ref_image_entries and "reference image" not in final_prompt.lower():
        final_prompt += (
            " Use the provided reference image(s) strictly to lock Lucia Caminos's facial identity, "
            "hair, and outfit consistency across the re-rendered video."
        )

    input_parts.append({"type": "text", "text": final_prompt})

    return {
        "model": MODEL_ID,
        "input": input_parts,
        "response_format": {
            "type": "video",
            "delivery": "uri",
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
        },
    }


def run_omni_v2v_call(
    client: Any,
    video_path: Path,
    ref_image_entries: list[tuple[str, str]],
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    output_path: Path,
) -> Path:
    """Uploads clip, invokes client.interactions.create(model='gemini-omni-1.2-flash', ...), and downloads video."""
    vid_uri, vid_mime = upload_and_wait_active(client, video_path)
    payload = build_interactions_payload(
        video_uri=vid_uri,
        video_mime=vid_mime,
        ref_image_entries=ref_image_entries,
        prompt=prompt,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
    )

    print(
        f"[omni] Calling client.interactions.create(model='{MODEL_ID}', "
        f"aspect_ratio='{aspect_ratio}', resolution='{resolution}', refs={len(ref_image_entries)})..."
    )
    try:
        interaction = client.interactions.create(**payload)
    except Exception as err:
        raise RuntimeError(f"Gemini Omni 1.2 Flash API error: {sanitize_error(err)}") from None

    interaction_id = getattr(interaction, "id", None)
    if interaction_id:
        print(f"[omni] Interaction ID: {interaction_id}")

    output_video = getattr(interaction, "output_video", None)
    output_uri = getattr(output_video, "uri", None) if output_video else None
    if not output_uri:
        raise RuntimeError(
            "No output video returned by gemini-omni-1.2-flash. "
            "IMPORTANT REGIONAL RESTRICTION: Uploading videos for video edits, extensions, or references "
            "is NOT available in the EEA, Switzerland, the United Kingdom, and some US states."
        )

    print(f"[download] Saving rendered video to '{output_path}' via client.files.download...")
    try:
        video_bytes = client.files.download(file=output_uri)
    except Exception as err:
        raise RuntimeError(f"Failed downloading rendered video: {sanitize_error(err)}") from None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(video_bytes)
    print(f"[download] Saved {output_path} ({len(video_bytes) / (1024 * 1024):.2f} MB)")
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gemini Omni 1.2 Flash Video-to-Video Photorealism Pipeline for Lucia Caminos GTA VI Showcase."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(DEFAULT_SOURCE_VIDEO),
        help=f"Source 26s showcase video path (default: {DEFAULT_SOURCE_VIDEO})",
    )
    parser.add_argument(
        "--mode",
        choices=("hero-10s", "full-26s"),
        default="full-26s",
        help="hero-10s: single 10s clip (00:04-00:14); full-26s: part1 (0-13s) + part2 (13-26s) + auto-stitch.",
    )
    parser.add_argument(
        "--resolution",
        choices=VALID_RESOLUTIONS,
        default="720p",
        help="Output resolution (360p, 720p, 1080p, 4k; default: 720p).",
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=VALID_ASPECT_RATIOS,
        default="16:9",
        help="Output aspect ratio (default: 16:9).",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help=f"Optional reference image(s) (repeatable, max {MAX_REFERENCE_IMAGES}) to lock Lucia's face identity.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_V2V_PROMPT,
        help="Natural-language V2V re-rendering prompt (no deprecated tags).",
    )
    parser.add_argument(
        "--prep-dir",
        type=Path,
        default=DEFAULT_PREP_DIR,
        help="Directory for ffmpeg-prepped 1280x720 24fps clips (default: media/omni_prep).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for Omni 1.2 Flash rendered outputs (default: media/omni_output).",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Preserve original audio stream instead of stripping audio (-an) for fresh Vice City audio generation.",
    )
    parser.add_argument(
        "--prep-only",
        action="store_true",
        help="Run ffmpeg preprocessing & ffprobe verification only (no Gemini API calls).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate google-genai SDK + print exact Interactions API payloads without network calls or GEMINI_API_KEY.",
    )
    parser.add_argument(
        "--api-version",
        type=str,
        default="v1beta",
        help="Gemini API version (default: v1beta, required for gemini-omni-1.2-flash).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="HTTP timeout in seconds per Omni Flash request (default: 600; use 900-1200 for 4k).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Validate reference images count & paths upfront
    if len(args.image) > MAX_REFERENCE_IMAGES:
        print(f"Error: Maximum {MAX_REFERENCE_IMAGES} --image reference images allowed (got {len(args.image)}).", file=sys.stderr)
        return 2
    ref_image_paths: list[Path] = []
    for img_str in args.image:
        p = Path(img_str)
        if not p.exists():
            print(f"Error: Reference image not found: {p}", file=sys.stderr)
            return 2
        ref_image_paths.append(p)

    if not args.input.exists():
        print(f"Error: Source video not found: {args.input}", file=sys.stderr)
        return 2

    # Inspect source video
    src_info = ffprobe_video(args.input)
    print(
        f"[source] {src_info['path']} | {src_info['width']}x{src_info['height']} @ {src_info['fps']}fps | "
        f"duration={src_info['duration_sec']}s | audio_streams={src_info['audio_streams']}"
    )

    strip_audio = not args.keep_audio
    prepped_clips: list[tuple[str, Path, dict[str, Any]]] = []

    if args.mode == "hero-10s":
        out_clip = args.prep_dir / "lucia_hero_10s_720p_24fps.mp4"
        info = prep_clip_with_ffmpeg(
            args.input,
            out_clip,
            start_sec=4.0,
            duration_sec=10.0,
            width=1280,
            height=720,
            fps=24,
            strip_audio=strip_audio,
        )
        prepped_clips.append(("hero-10s", out_clip, info))
    else:
        part1 = args.prep_dir / "lucia_part1_00s_13s_720p_24fps.mp4"
        part2 = args.prep_dir / "lucia_part2_13s_26s_720p_24fps.mp4"
        info1 = prep_clip_with_ffmpeg(
            args.input,
            part1,
            start_sec=0.0,
            duration_sec=13.0,
            width=1280,
            height=720,
            fps=24,
            strip_audio=strip_audio,
        )
        info2 = prep_clip_with_ffmpeg(
            args.input,
            part2,
            start_sec=13.0,
            duration_sec=13.0,
            width=1280,
            height=720,
            fps=24,
            strip_audio=strip_audio,
        )
        prepped_clips.append(("part1", part1, info1))
        prepped_clips.append(("part2", part2, info2))

    # Validate google-genai SDK availability & print dry-run payloads when requested
    if args.dry_run or args.prep_only:
        try:
            import google.genai as genai_mod  # noqa: F401
            from google import genai
            from google.genai import types

            sdk_ver = getattr(genai_mod, "__version__", "installed")
            has_interactions = hasattr(genai.Client, "__init__")
            print(f"[sdk-check] google-genai=={sdk_ver} import OK | HttpOptions OK={hasattr(types, 'HttpOptions')} | Client OK={has_interactions}")
        except Exception as err:
            print(f"[sdk-check] Warning: google-genai import issue: {sanitize_error(err)}", file=sys.stderr)
            if not args.prep_only:
                return 1

        if args.dry_run:
            mock_refs = [
                (f"https://generativelanguage.googleapis.com/files/DRY_RUN_IMG_{idx + 1}", "image/png")
                for idx in range(len(ref_image_paths))
            ]
            for label, clip_path, _ in prepped_clips:
                payload = build_interactions_payload(
                    video_uri=f"https://generativelanguage.googleapis.com/files/DRY_RUN_{label.upper()}",
                    video_mime="video/mp4",
                    ref_image_entries=mock_refs,
                    prompt=args.prompt,
                    aspect_ratio=args.aspect_ratio,
                    resolution=args.resolution,
                )
                print(f"[dry-run] Planned Interactions API payload for '{label}' ({clip_path}):")
                print(json.dumps(payload, indent=2))

        if args.prep_only or args.dry_run:
            print("[done] Preprocessing / dry-run validation complete. Zero API calls executed.")
            return 0

    # Live Gemini Omni 1.2 Flash Execution
    if not get_api_key():
        print(
            "Error: GEMINI_API_KEY environment variable is not set.\n"
            "Set it in PowerShell before live rendering:\n"
            '  $env:GEMINI_API_KEY="your-api-key"\n'
            "Or run with --prep-only --dry-run to validate preprocessing & payloads offline.",
            file=sys.stderr,
        )
        return 1

    from google import genai
    from google.genai import types

    client = genai.Client(
        http_options=types.HttpOptions(
            api_version=args.api_version,
            timeout=int(args.timeout) * 1000,
        )
    )

    # Upload optional reference images ONCE and reuse across part1 & part2
    uploaded_refs: list[tuple[str, str]] = []
    for img_path in ref_image_paths:
        uploaded_refs.append(upload_and_wait_active(client, img_path))

    rendered_paths: list[Path] = []
    for label, clip_path, _ in prepped_clips:
        out_name = (
            "lucia_omni_hero_10s_photoreal.mp4"
            if args.mode == "hero-10s"
            else f"lucia_omni_{label}_photoreal.mp4"
        )
        rendered = run_omni_v2v_call(
            client=client,
            video_path=clip_path,
            ref_image_entries=uploaded_refs,
            prompt=args.prompt,
            aspect_ratio=args.aspect_ratio,
            resolution=args.resolution,
            output_path=args.out_dir / out_name,
        )
        rendered_paths.append(rendered)

    if args.mode == "full-26s" and len(rendered_paths) == 2:
        final_26s = args.out_dir / "lucia_omni_26s_photoreal.mp4"
        stitch_clips_with_ffmpeg(rendered_paths, final_26s)
        print(f"[done] Full 26s photorealistic video saved to: {final_26s}")
    else:
        print(f"[done] Hero 10s photorealistic video saved to: {rendered_paths[0]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
