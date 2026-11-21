# Gemini Omni 1.2 Flash — Video-to-Video Photorealism Pipeline

Re-renders the 26-second WebGL showcase capture (`lucia_gta6_showcase.mp4`) into live-action cinematic **GTA VI Vice City** film footage using **`gemini-omni-1.2-flash`** via the official `google-genai` **Interactions API** + **Files API**.

> [!WARNING]
> **Regional Availability Notice:** Uploading videos for video-to-video editing, extensions, or references on `gemini-omni-1.2-flash` is **NOT available** in the EEA, Switzerland, the United Kingdom, and some US states. If a request finishes rapidly with empty video output (`output_video` missing), it is likely due to this regional restriction.

---

## Prerequisites

- Python `>= 3.10` with `google-genai >= 2.30.1` (`pip install -U google-genai`)
- `ffmpeg` and `ffprobe` available in `PATH`
- `GEMINI_API_KEY` environment variable set in PowerShell for live rendering (not needed for `--prep-only --dry-run`)

---

## Workflows & Exact PowerShell Commands

All commands below assume the repository root as the working directory. Default paths are resolved relative to the repo, and the client uses `api_version="v1beta"` by default (`gemini-omni-1.2-flash` returned `404 not_found` on the SDK's default `v1` endpoint; override with `--api-version`).

> [!NOTE]
> **Content-policy lesson learned:** the original prompt that named a commercial game title and its protagonist passed once (10s hero cut) but the 13s segments were rejected with `400 prohibited_content`. The current default prompt describes only cinematography, wardrobe, and environment (no third-party IP names) and rendered the full 26s successfully. See `docs/PROMPTS.md` for every prompt variant and its outcome.

### 1. Offline Preprocessing & Payload Validation (No API Key Required)

Trims & normalizes `media/webgl_capture/lucia_gta6_showcase.mp4` into `1280x720`, `24fps`, audio-stripped (`-an`) clips under `media/omni_prep/` and verifies the `google-genai` SDK + Interactions API JSON payloads:

```powershell
# Full 26s split (part1: 00:00-00:13, part2: 00:13-00:26) + dry-run payload check
python scripts/omni_v2v_rerender.py --mode full-26s --prep-only --dry-run

# Or single 10s hero cut (00:04-00:14) + dry-run payload check
python scripts/omni_v2v_rerender.py --mode hero-10s --prep-only --dry-run
```

### 2. Set `GEMINI_API_KEY` (Live Rendering)

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

### 3. Hero 10s Photoreal Cut (`00:04–00:14`, 1 API Call)

Fastest way to preview photorealistic Vice City skin/hair/neon re-rendering + newly generated Ocean Drive ambient audio:

```powershell
python scripts/omni_v2v_rerender.py `
  --mode hero-10s `
  --resolution 1080p
```

Output: `media/omni_output/lucia_omni_hero_10s_photoreal.mp4`

### 4. Full 26s Photoreal Showcase (`part1` 13s + `part2` 13s + Auto-Stitch)

Because Gemini Omni 1.2 Flash caps input video edits at **15 seconds**, `--mode full-26s` splits the 26s showcase into two `13s` clips (`00:00–00:13` and `00:13–00:26`), renders both with `gemini-omni-1.2-flash`, and auto-stitches them via `ffmpeg` concat into `media/omni_output/lucia_omni_26s_photoreal.mp4`:

```powershell
python scripts/omni_v2v_rerender.py `
  --mode full-26s `
  --resolution 1080p
```

### 5. Lock Lucia's Face Identity Across Both Parts (`--image`, up to 6 refs)

Pass up to 6 portrait/turnaround reference PNGs to keep Lucia's facial identity consistent across `part1` and `part2`:

```powershell
python scripts/omni_v2v_rerender.py `
  --mode full-26s `
  --resolution 1080p `
  --image path/to/lucia_portrait_ref.png `
  --image path/to/lucia_fullbody_ref.png
```

### 6. 4K Ultra-HD Render (Extended Timeout Recommended)

```powershell
python scripts/omni_v2v_rerender.py `
  --mode hero-10s `
  --resolution 4k `
  --timeout 1200
```

---

## Key Pipeline Details

- **Audio Regeneration:** Audio is stripped (`-an`) by default during preprocessing so `gemini-omni-1.2-flash` generates a brand-new Vice City evening soundscape from scratch. Pass `--keep-audio` to preserve source audio instead.
- **Zero Stretching:** Source `1920x954` frames are scaled proportionally and padded cleanly to `1280x720` (`16:9`) at `24fps`.
- **Interactions API Compliance:** Uses `client.files.upload` → poll `ACTIVE` → `client.interactions.create(model="gemini-omni-1.2-flash", input=[...], response_format={"type":"video","delivery":"uri","aspect_ratio":"16:9","resolution":...})` with natural-language prompting (`generation_config.video_config.task` left unset) and `client.files.download`.
