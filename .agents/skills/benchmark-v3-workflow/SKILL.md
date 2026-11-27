---
name: benchmark-v3-workflow
description: >-
  Executes the battle-tested V3 Clean-Room AI Engineering & Research Benchmark
  Workflow (6 Core Steps + 4 Mandatory Safety/QA Gates + 3 Execution Presets
  A/B/C). Use this skill whenever the user provides a benchmark post, link, or
  material to reproduce/surpass, requests a multi-method or multi-model
  technique benchmark (One-Shot Carbon vs Orchestration Argon vs Clean-Room
  Swarm Neon), or asks to build a research-grounded 3D, graphics, web, or
  multimodal prototype from scratch with 2x reference fact-checking and
  automated end-to-end QA.
---

# V3 Clean-Room Benchmark Workflow (`Gate 0` → `Gate 5.5`)

A domain-agnostic, empirically validated engineering SOP distilled from the
`v1 → v2 → v3 Preset C` hyper-realism benchmark series. Prevents IP/policy
blocks, mid-flight environment stalls, reference hallucinations, Frankenstein
mesh/code grafting, and blind verification.

## Mandatory Execution Pipeline

Execute every phase in order — **never skip a Gate**:

### Gate 0 — Policy, IP, Trademark & Scope Lock (Before Step 1)
1. Strip all third-party franchise, trademark, copyrighted character, or policy-sensitive terms immediately; lock an **original persona/project name**.
2. Confirm scope parity upfront via `ask_question` when ambiguous (avoid silent 5× scope expansion vs the target benchmark).
3. Select the execution preset (`Preset A: Best-Effect ★` default | `Preset B: Budget / Fast ROI` | `Preset C: Full Multi-Method / Multi-Model Benchmark`).

### Steps 1–2 — Evidence-First Target Analysis
1. Inspect the provided benchmark link, post, images, video frames, or demo directly (browser subagent or local media inspection) with a strict step budget.
2. Extract concrete quantitative parity targets (FPS, latency, triangle/memory budget, visual framing, audio/video specs).

### Gate 2.5 — Local Hardware, Tooling, Auth & Quota Pre-Flight (Run Once!)
Before designing the architecture, verify in a single shell check:
- Local GPU/VRAM, native tools (e.g., Blender, ffmpeg, Node, Python packages), free ports, and API/CLI auth booleans (`SET/UNSET` only — **never print secrets**).
- Check model quota availability via `swarm(action="models")` before selecting tracks.
- If parallel workers will share a single local GPU (e.g., Blender OptiX on 8 GB VRAM), mandate [run_blender_locked.py](./scripts/run_blender_locked.py) to prevent simultaneous VRAM OOM collisions.

### Steps 3–4 — Literature / GitHub Grounding + 2× Anti-Hallucination Fact-Check
1. Search primary peer-reviewed papers, canonical docs, and open-source repos for techniques applicable to the target domain.
2. Record all citations in `REFERENCES.md` with exact authors, publication year, venue, and DOIs/canonical URLs.
3. **2× Fact-Check Mandatory:**
   - Pass 1: Run live Crossref DOI verification with [verify_crossref_dois.py](./scripts/verify_crossref_dois.py) (`python scripts/verify_crossref_dois.py <REFERENCES.md>`) and fix any year/title/reprint discrepancy verbatim.
   - Pass 2: Run the installed `ref-fact-checker` Tier 0–1 CLI (`python -m ref_factcheck check <file.md> --tier 1 --format compact_diff`).

### Gate 4.5 — Visual Reference Lock & Parity Contract (Before Coding!)
1. For visual/3D/UI tasks, generate or lock clean-room neutral ground-truth references upfront (for 3D characters: symmetrical **0° Front + 90° Side + 180° Back** shadowless turnaround on neutral `#E5E5E5` or `plain green background` + dead-straight **0° macro portrait** with `<1%` L/R lighting delta + lighting mood target). When generating references via Nano Banana (`gemini-nano-banana-2.1` / `gemini-3-pro-image`), if optional companion skill `nano-banana-mastery` (`~/.gemini/config/skills/nano-banana-mastery/SKILL.md`) is installed, consult it in **`production` mode** (otherwise proceed standalone using these inline rules directly): cap reference stacks at **`<=6` clean frontal/close-up images** with minimal labels (`character A`), edit the turnaround grid once to sync accessories across all angles before extracting single views (`"Extract cell number N"`), audit JSON prompts to remove forcing keywords (`visible`/`dramatic`/`exposed`), flatten/reset after 2–3 edits, and always verify full-resolution decoded outputs rather than UI previews.
2. Measure exact pixel/landmark anchors programmatically and write a shared `SPEC_CONTRACT.md` defining:
   - Exact coordinate system / module interface (`createTrack(ctx)` or equivalent plug-in API),
   - **Zero-Grafting Rule:** build each competing architecture cleanly from scratch — never splice heterogeneous outputs together,
   - Strict separation between **real-time**, **offline render**, and **generative video (e.g., Omni V2V)** acceptance KPIs.

### Step 5 — Architecture & Model-Tier Routing
Select the execution paradigm matched to verified model strengths (detailed routing matrix and empirical data in [workflow_v3_blueprint.md](./references/workflow_v3_blueprint.md)):
- **One-Shot Master Prompt:** `gemini-4-carbon-high` — excels when given one complete, self-contained Gate 0–4.5 spec + measured refs (proven 1st-try QA pass and smallest footprint in V3 Preset C).
- **Iterative Single-Agent Orchestrator:** `gemini-4-argon-high` — feed concise structured specs + 2–3 images max per turn to protect quota.
- **Clean-Room Specialist Swarm:** `gemini-4-neon-xhigh` (`4+1` strict non-overlapping folder ownership: dedicated asset/core builders + shared engine/shaders + independent QA verifier — never compress to overloaded Lean or downgrade verifier quality).
- **Offline Photoreal Video Re-Rendering (optional):** `gemini-omni-1.2-flash` (`v1beta`, `<=15s` per clip, strip guide audio `-an` for fresh sound design, natural-language ref binding, zero trademark strings).

### Step 6 — Execute Preset (`A` / `B` / `C`)
- **Preset A (`Best-Effect`, Default ★):** 1 clean from-scratch architecture using the highest-ROI stack (`Carbon` one-shot or `Neon` specialist Swarm) + Gate 5.5 QA.
- **Preset B (`Budget / Fast ROI`):** Single narrow scope only, 1 builder + 1 verifier, `<15%` quota target.
- **Preset C (`Full Technique / Paradigm Benchmark`):** Run independent clean-room tracks side by side inside one shared live comparison arena, evaluated by one automated QA harness and optional RLAIF rubric scoring.

### Gate 5.5 — Mandatory Independent End-to-End / 360° QA Gate
No track or build is marked `[done]` until an independent automated harness verifies:
1. **Strict Zero-Defect Runtime:** `consoleErrors === 0`, `consoleWarnings === 0`, `pageErrors === 0`, `http >= 400 === 0`, steady target FPS, and responsive narrow-pane HUD (`700×900`, `0` overlaps).
2. **Mandatory Multi-Angle Visual Inspection:** Visually read ALL rendered outputs via `read_file` — for 3D assets, ALWAYS include **`180°` Rear Upper & `180°` Rear Lower** alongside Front, 3/4, Side `90°`, and Macro Close-Up (never rely solely on offline renders — live WebGL2 catches `depthWrite`, `TEXCOORD_0`, and shader-injection bugs Cycles misses!).
3. **Clean Close-Out:** Post `[done]` on the Swarm board, kill finished workers, verify `0` secrets and `0` files `>50 MB` before GitHub push, and preserve dual-author attribution when committing.

## References & Reusable Utilities

- Full hardened blueprint & V1–V3 empirical telemetry: [references/workflow_v3_blueprint.md](./references/workflow_v3_blueprint.md)
- Top 10 post-mortem anti-patterns to avoid: [references/postmortem_guardrails.md](./references/postmortem_guardrails.md)
- Live Crossref DOI verifier (Step 4): [scripts/verify_crossref_dois.py](./scripts/verify_crossref_dois.py)
- Cross-process GPU lock for parallel Blender OptiX jobs: [scripts/run_blender_locked.py](./scripts/run_blender_locked.py)
