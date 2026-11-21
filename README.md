# Leonida Hyper-Realism 3D & Video Pipeline Benchmark (`v1` → `v2` → `v3 Preset C: Carbon vs Argon vs Neon` → `1080p Omni V2V`)

> **Inspiration & Credit:** Inspired by **`@noclipepe`**'s frontier AI 3D modeling benchmarks on X ([Post 1](https://x.com/noclipepe/status/2123720356930224464) · [Post 2](https://x.com/noclipepe/status/2122881293637521868)).  
> All `v2` & `v3` assets, prompts, signage, and video outputs use the 100% original fictional character **`Leonida`** (zero third-party game franchise trademarks).

---

## 0. NEW Flagship Result — `v3 Preset C` Clean-Room Benchmark (`T1 · Carbon` vs `T2 · Argon` vs `T3 · Neon`) & 20s `1080p` Omni V2V Trailer ★

Built **100% from scratch** under [`WORKFLOW_V3_BLUEPRINT.md`](./WORKFLOW_V3_BLUEPRINT.md) (`Gate 0` IP-clean → `Gate 2.5` pre-flight → `Step 4` live Crossref DOI verification of 8 graphics papers in [`REFERENCES_V3.md`](./v3-preset-c-benchmark/REFERENCES_V3.md) → `Gate 4.5` fresh `0°/90°/180°` orthographic studio refs → `Gate 5.5` independent 6-view 360° WebGL2 QA):

- **RLAIF + Human Champion (`T1 · Carbon` — `One-Shot Gemini 4 Carbon High`):** Passed Gate 5.5 on **1st try with `0` bounce-backs**, smallest GLB (`11.73 MB`), `251.4K` tris, `22` draw calls, `60.0 FPS`, dual-shell wet-cornea catchlights, 3D woven twin French braids + rear clasp, 180° stitched denim back pockets, and live morph `Blink_Both` + `Breath_Chest` + GPU hair sway!
- **V3 Champion 20s `1080p` Omni V2V Trailer (`0` policy blocks, all 3 V3 clean-room refs accepted on 1st try!):** [`v3-preset-c-benchmark/media/omni_output/leonida_v3_t1_carbon_omni_20s_1080p.mp4`](./v3-preset-c-benchmark/media/omni_output/leonida_v3_t1_carbon_omni_20s_1080p.mp4) (`1920×1080 @ 24fps`, `20.075s`, `audio=1`, `15.05 MB`)

![Leonida V3 Champion T1 Carbon — 20s 1080p Gemini Omni 1.2 Flash V2V Keyframes](./docs/gallery/v3_t1_omni_20s_1080p_6frames.png)

### V3 Preset C Live 60 FPS WebGL2 3-Way Paradigm Scoreboard (`1440×900`, RTX 2070, 0 Errors / 0 Warnings / 0 404s)

| Metric | Track 1: **One-Shot Carbon** ★ | Track 2: **Orchestration Argon** | Track 3: **Clean-Room Swarm Neon** |
|---|---|---|---|
| **Model & Paradigm** | `Gemini 4 Carbon (High)` (Zero-Shot Master Prompt) | `Gemini 4 Argon (High)` (Iterative Single-Agent) | `Gemini 4 Neon (XHigh)` (Specialist Asset + Arena + QA) |
| **Gate 5.5 QA** | **PASS (1st Try)** | PASS (Pass 4) | PASS (Pass 5) |
| **Steady FPS (`p5`)** | **`60.00 FPS`** (`59.52`) | **`59.99 FPS`** (`58.48`) | **`60.00 FPS`** (`59.52`) |
| **Tris / Draw Calls / GLB** | `251,364` / `22` DC / **`11.73 MB`** | `204,576` / `99` DC / `21.54 MB` | **`283,664`** / **`17` DC** / `30.00 MB` |
| **RLAIF Composite (1–10)** | **6.8 (#1 — Winner)** | 6.0 (#3) | 6.5 (#2) |

| Track 1: `One-Shot Carbon` (Live WebGL2 6-View 360°) | Track 3: `Clean-Room Swarm Neon` (Live WebGL2 6-View 360°) |
|---|---|
| ![V3 T1 Carbon 6-View](./docs/gallery/v3_t1_carbon_webgl_6view.png) | ![V3 T3 Neon 6-View](./docs/gallery/v3_t3_neon_webgl_6view.png) |

| Track 2: `Orchestration Argon` (Live WebGL2 6-View 360°) | Track 1: `One-Shot Carbon` (`MIAMI_DUSK` Live 8-Paper Shaders) |
|---|---|
| ![V3 T2 Argon 6-View](./docs/gallery/v3_t2_argon_webgl_6view.png) | ![V3 T1 Carbon Dusk Hero](./docs/gallery/v3_t1_carbon_dusk_hero.png) |

---

## 1. Prior Milestone — `v2` 26s Full HD (`1080p`) Gemini Omni 1.2 Flash V2V Trailer

Guided by our deterministic `26.0s` (`624` frames, `1280×720 @ 24fps`, `0` HUD) `v2` WebGL2 3D showcase capture + **3 locked lookdev reference images** (`crop_portrait_front.png`, `crop_fullbody_front.png`, `ref_03_miami_dusk_scene.png`) — **zero policy blocks on the first try** (`1920×1080 @ 24fps`, `26.069s`, `28.97 MB`):

![Leonida v2 — 26s 1080p Gemini Omni 1.2 Flash V2V Keyframes](./docs/gallery/v2_omni_26s_6frames.png)

- **Watch Full 26s 1080p Video:** [`v2-full-swarm/media/omni_output/leonida_v2_omni_26s_photoreal.mp4`](./v2-full-swarm/media/omni_output/leonida_v2_omni_26s_photoreal.mp4) (`28.97 MB`)
- **Compare Against `v1` Baseline 26s Video:** [`v1-lean-swarm/media/omni_output/lucia_omni_26s_photoreal.mp4`](./v1-lean-swarm/media/omni_output/lucia_omni_26s_photoreal.mp4) (`21.63 MB`)

---

## 2. Complete Experimental Progression (`v1` → `v2` → `Blender 5.3` → `Omni V2V`)

| Experiment / Pipeline | Architecture & Tooling | Char / Total Tris | Live WebGL2 FPS (RTX 2070) | Quota / Cost | Key Findings |
|---|---|---:|---:|---|---|
| **`v1` Archive (`v1-lean-swarm/`)** | `2+1` Lean Swarm (`Neon XHigh/High/Medium`), 0 ref images, pure JS `Sphere + gauss2D` lofting | `90.4K` total | `60 FPS` | `66%` Gemini bucket | Proved Lean overloading + blind builders + 0 visual refs hit a hard ceiling. Preserved untouched for post-mortem. |
| **`v2` Procedural (`v2-full-swarm/`, Pass 5.1)** | **`4+1 All-Neon-XHigh` Full Swarm** + 3 Lookdev Refs + Python SDF/Subdiv `.glb` + 4K PBR/AO + Penner 6-Gaussian SSS LUT + Jimenez Dual-Lobe GGX + Hill/Barré-Brisebois RNM + Estevez-Kulla Charlie Sheen + `CleanGTAOPass` + `THREE.AgXToneMapping` + `16×` Anisotropy | `178.2K` / `271.8K` | **60 FPS** (`0` errs/warns) | **`24%`** (Passes 1–3) / `44%` (through Pass 5.1) | **Used LESS quota than `v1` Lean while delivering 3× quality!** 100% seamless 360° `NECK_SEAM`, live blinks/gaze/hair sway; **best 3D guide for Omni V2V**. |
| **`Hunyuan3D-2.1` + Blender 5.3 PBR** | Free HF `tencent/Hunyuan3D-2.1` `/shape_generation` + Blender 5.3 Per-Texel 2K Voronoi Projection + RTX 2070 OptiX AO | `131.5K` / `225.1K` | **60 FPS** | **$0** (Local Blender + Free Space) | 95%+ silhouette & organic leather/denim fold match to `ref_01`; single-mesh `octree=256` head is soft on close-ups. |
| **Blender 5.3 + `MPFB2` Photo (Method A)** | Official MakeHuman `MPFB2` CC0 360° watertight human + landmark-locked 2K `ref_02` photo face/micro-normal + tailored jacket/tank/CC0 jeans + Subsurf-2 `long01` hair + Pass 5 WebGL SSS/RNM | `806.2K` / `899.7K` | **60 FPS** | **$0** (100% Local) | Zero neck seam, zero back hole, AAA face pores/eyes; script-extracted jacket edge & belt fit remain less organic than sculpted clothing. *(Reproducible via `scripts/blender_build_mpfb2_photoreal.py`)* |
| **Blender 5.3 `Super-Hybrid v2` (Pass 7–8)** | Spotless `Hunyuan3D` body + photoreal `ref_02` `MPFB2` head/eyes/hair + clamped neck weld | `158.8K` / `252.4K` | **60 FPS** | **$0** (100% Local) | Strong front silhouette, but back remained flat procedural solid color (no denim pockets/seams) and head/body used mismatched refs. |
| **Omni-Baked 360° `Hybrid B ★` (Pass 9.1, `?v=10`) ★★** | **Closed-Loop Feedback:** Feeds 4 extracted `1920×1080` `v2` Omni frames (`omni_01` torso, `omni_02` dead-straight portrait, `omni_05` **180° back**, `omni_06` front jeans) BACK into Blender 5.3 OptiX (`blender_omni_texture_hunyuan.py` + `blender_build_super_hybrid.py`) with 2K derived body micro-normal, 0.00-delta neck RGB sync, closed collar cap, deflated back-hair lump, and feathered 3D wavy hair! | `159.9K` / `253.5K` | **60 FPS** (`0` errs/warns/404s) | **$0** (100% Local Blender) | **Breakthrough real-time 360° upgrade:** real photographic **180° stitched indigo denim back pockets + orange topstitching + burgundy leather jacket back seams**, lush feathered wavy espresso hair, and dead-straight 1080p Omni pores/freckles/satin lips synced seamlessly to the triple gold-chain chest! |
| **`v2` Omni 1.2 Flash 1080p V2V ★** | Deterministic 624-frame `v2 Proc` guide + 3 locked `v2` refs (`crop_portrait_front`, `crop_fullbody_front`, `ref_03_miami_dusk_scene`) via `gemini-omni-1.2-flash` (`v1beta`) | `1920×1080 @ 24fps` | `26.069s` MP4 | Gemini API (`v1beta`) | **Cinema-grade live-action photorealism** with 100% identity, wardrobe, camera, and Ocean Drive neon lock across all 26s — AND powers the closed-loop 360° texture bake above! |

---

## 3. Visual Audit Gallery (Pass 9.1 Omni-Baked 360° Hybrid ★ & Live 60 FPS WebGL2)

| Pass 9.1 Live 60 FPS WebGL2 — 3/4 Portrait (1080p Omni Face + 0.00-Delta Neck) | Pass 9.1 Live 60 FPS WebGL2 — 180° Back (Real Omni Denim Pockets + Wavy Hair!) |
|---|---|
| ![Pass 9.1 Portrait 3/4](./docs/gallery/v2_pass9_webgl_portrait34.png) | ![Pass 9.1 Back 180° Vice](./docs/gallery/v2_pass9_webgl_back180.png) |

| Pass 9.1 Live 60 FPS WebGL2 — Full Body (`VICE_NEON`, `253.5K tris`) | Pass 9.1 Live 60 FPS WebGL2 — 180° Back (`CREAM_STUDIO` Neutral Albedo) |
|---|---|
| ![Pass 9.1 Full Body](./docs/gallery/v2_pass9_webgl_fullbody.png) | ![Pass 9.1 Back 180° Studio](./docs/gallery/v2_pass9_studio_back180.png) |

| Pass 9.1 OptiX Cycles 6-View 360° Audit — Omni-Baked `Hybrid B ★` | Previous Pass 7/8 `Hybrid B` Before Omni Feedback (Flat Mannequin Back) |
|---|---|
| ![Pass 9.1 Cycles 6-View](./docs/gallery/v2_pass9_omni_hybrid_cycles_6view.png) | ![Cycles 6-View Method B Before](./docs/gallery/blender_cycles_method_b_6view.png) |

| `v2` Pass 5.1 Live 60 FPS WebGL2 (`VICE_NEON`) | `v2` Pass 8 Responsive HUD (`700×900`) |
|---|---|
| ![v2 Pass 5.1 Vice Hero](./docs/gallery/v2_pass5_vice_hero.png) | ![v2 Pass 8 Narrow HUD](./docs/gallery/webgl_pass8_narrow_hud_fixed.png) |

---

## 4. Deep Engineering Docs & Reusable Antigravity Skill

- **[`.agents/skills/benchmark-v3-workflow/`](./.agents/skills/benchmark-v3-workflow/SKILL.md)** — Ready-to-use Antigravity Custom Skill packaging our hardened 6-Step + 4-Gate V3 SOP, empirical `Carbon`/`Argon`/`Neon` routing matrix, 10 post-mortem guardrails, live Crossref DOI verifier (`scripts/verify_crossref_dois.py`), and Windows GPU lock (`scripts/run_blender_locked.py`). Automatically discovered when opening this repo, or copy to `~/.gemini/config/skills/benchmark-v3-workflow/` for global reuse across all projects!
- **[POSTMORTEM.md](./POSTMORTEM.md)** — Full **1,117-step transcript forensic aftermath** documenting all **10 Human-Side Bottlenecks** and **8 AI/Swarm Architecture Bottlenecks** with exact step citations and verbatim excerpts so V3 repeats zero mistakes.
- **[WORKFLOW_V3_BLUEPRINT.md](./WORKFLOW_V3_BLUEPRINT.md)** — Critically reviewed & hardened **Reusable Benchmark Workflow** (User's 6-Step Framework + 4 Battle-Tested Safety/QA Gates + Verified `Carbon` / `Argon` / `Neon` / `Hydrogen` / `Omni` Model-Routing Matrix + 3 Execution Presets).
- **[PROMPTS.md](./PROMPTS.md)** — Verbatim archive of lookdev reference prompts and `v1`/`v2` Omni 1.2 Flash V2V prompts.

---

## 5. Quickstart (Run `v3` & `v2` Live 60 FPS WebGL2 Viewers Locally)

### Run V3 Preset C 3-Track Benchmark Arena (`http://127.0.0.1:8767/`)
```bash
cd v3-preset-c-benchmark
npm install
npx http-server -p 8767 -c-1
# Open http://127.0.0.1:8767/
# Switch T1 · Carbon | T2 · Argon | T3 · Neon + Cream/Neutral/Dusk/Clay/Wire/SSS + 6-View 360° live!
```

### Run `v2` Showcase Viewer (`http://127.0.0.1:8766/`)
```bash
cd v2-full-swarm
npm install
npx http-server -p 8766 -c-1
# Open http://127.0.0.1:8766/
# Use bottom-left MODEL dock to compare: v2 Proc | Hunyuan | MPFB2 A | Hybrid B ★
```

To regenerate the `v3` 20s 1080p Omni V2V trailer (requires `GEMINI_API_KEY` + `ffmpeg` + `google-genai >= 3.2.0`):
```bash
python v3-preset-c-benchmark/scripts/omni_v2v_v3_carbon.py --resolution 1080p --timeout 900
```

---

## 6. Contributors & Role Division

| Contributor | Role & Verified Contributions (Audited Directly from `transcript.jsonl`) |
|---|---|
| **Human Lead Architect** ([`HobbyProgrammer5000`](https://github.com/hobby-programmer-5000)) | Project vision & `@noclipepe` benchmark selection; X authentication, `GEMINI_API_KEY` & Blender 5.3 setup; `"Leonida"` policy/trademark rebrand decision; 4K realism paper & free Blender pipeline direction; hands-on 360° visual QA & closed-loop Omni-to-Hybrid feedback insight; honest bottleneck aftermath, V3 reusable workflow design, Preset C `Carbon vs Argon vs Neon` selection, and RLAIF validation. |
| **AI Engineering Partner** ([`@antigravity-bot`](https://github.com/antigravity-bot), Google Antigravity) | End-to-end engineering, multi-agent orchestration, Crossref-verified academic shader implementation, Blender 5.3 OptiX scripting, automated Gate 5.5 6-view Playwright/WebGL2 QA, 1080p Omni V2V pipelines, and forensic post-mortem.<br>**Contributing Model Lineages:** `gemini-4-carbon-high` (V3 Track 1 One-Shot Frontier Champion), `gemini-4-argon-high` (Phase 1 blueprint & V3 Track 2 Iterative Orchestrator), `gemini-4-neon-xhigh` (Lead Orchestrator, `v2` 4+1 Swarm & V3 Arena/Track 3/Gate 5.5 QA Swarm + Forensic Auditor), `gemini-4-hydrogen-xhigh` (Phase 0 scout & lookdev ref generation), `gemini-3.8-flash` & `claude-opus-5-5-high` (Phase 3 staging), `claude-sonnet-5-5-low` (v2 stall monitor), `gemini-omni-1.2-flash` (`v1`/`v2`/`v3` 1080p V2V photoreal trailers). |

---

## License
Released under the [MIT License](./LICENSE). Official MakeHuman CC0 System Assets referenced by `scripts/blender_build_mpfb2*.py` are CC0 public domain.
