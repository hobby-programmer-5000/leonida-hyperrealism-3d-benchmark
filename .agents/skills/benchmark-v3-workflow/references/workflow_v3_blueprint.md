# V3 Hardened Benchmark Workflow — Reference Blueprint & Empirical Evidence

## 1. End-to-End Flow

```mermaid
flowchart TD
    G0["Gate 0: Policy, IP & Scope Lock"] --> S1["Step 1: Benchmark Intake"]
    S1 --> S2["Step 2: Evidence-First Media/Demo Analysis"]
    S2 --> G25["Gate 2.5: Local Hardware, Tooling, Auth & Quota Audit"]
    G25 --> S3["Step 3: Academic Papers, GitHub & OSS Discovery"]
    S3 --> S4["Step 4: REFERENCES.md + 2x Crossref/DOI Fact-Check"]
    S4 --> G45["Gate 4.5: Clean-Room Visual Ref Lock & SPEC_CONTRACT"]
    G45 --> S5["Step 5: Architecture & Model-Tier Routing"]
    S5 --> S6["Step 6: Execute Preset A (Best) | B (Budget) | C (Full Benchmark)"]
    S6 --> G55["Gate 5.5: Independent Live 6-View 360° QA (0 Errors)"]
    G55 --> OUT["Optional Omni V2V + RLAIF Evaluation + Clean GitHub Release"]
```

---

## 2. Verified Model-Tier Routing Matrix (Empirically Validated Across `v1 → v2 → v3`)

| Paradigm | Model Tier | Empirical Evidence (`v1 → v2 → v3 Preset C`) | Guardrail |
|---|---|---|---|
| **One-Shot Master Prompt** | `gemini-4-carbon-high` | **V3 Track 1 Champion:** Passed Gate 5.5 on **1st try (`0` bounce-backs)**, smallest GLB (`11.73 MB`), `251.4K` tris, `22` draw calls, `60.0 FPS`, morph blinks/breathing + GPU hair sway. | Must include complete Gate 0 + Gate 4.5 measured refs + contract inside the single prompt. |
| **Iterative Single-Agent Orchestrator** | `gemini-4-argon-high` | **V3 Track 2:** Warmest natural portrait likeness & photo-blended denim wash (`21.54 MB`, `204.6K` tris, `59.99 FPS`), cleanly resolved 5 QA defects in Pass 4. | Cap images per turn (2–3 max) to prevent sudden weekly quota spikes (`v1` Step 150 lesson). |
| **Clean-Room Specialist Swarm** | `gemini-4-neon-xhigh` | **V3 Track 3 + Arena + QA:** Highest geometry detail (`283.7K` tris), lowest draw calls (`17` DC), sharpest 3D garment/boot sculpting; independent QA caught 3 critical live-WebGL2 bugs across Arena/T2/T3. Also proved `4+1 All-XHigh` uses **less** quota (`24%`) than overloaded `2+1` Lean (`66%`). | Strict non-overlapping folder ownership; never downgrade verifier model; never leave builders blind to screenshots. |
| **Scouting / Ref Gen / Mechanical CLI** | `gemini-4-hydrogen-xhigh` / `gemini-3.8-flash` | Fast ref generation & deterministic scouting. | Cap browser subagent turns; never ask Flash-Medium to emit long verbatim license text (recitation deadlock — use MIT). |
| **Offline Photoreal Video V2V** | `gemini-omni-1.2-flash` (`v1beta`) | **V3 Champion Trailer:** `1920×1080 @ 24fps`, `20.075s`, `15.05 MB`, **0 policy blocks** on 1st try with all 3 V3 clean-room refs. | Split cleanly `<=15s` at natural shot boundaries; strip guide audio (`-an`); omit `task` when passing `--image` refs. |

---

## 3. Execution Presets

| Preset | Best For | Structure |
|---|---|---|
| **Preset A — Best-Effect (Default ★)** | Production flagship or single best result | Gate 0–4.5 → 1 clean from-scratch architecture (One-Shot `Carbon` or Specialist `Neon` Swarm) → Gate 5.5 QA → optional 1080p Omni V2V. |
| **Preset B — Budget / Fast ROI** | Tight quota or fast feasibility spike | Strictly 1 axis (no scope creep) → 1 builder + 1 QA verifier → 720p Omni `10s` clip (`<15%` quota). |
| **Preset C — Full Technique / Paradigm Benchmark** | Scientific R&D comparison across models or pipelines | Parallel clean-room tracks (`tracks/track1..N/`) plugged into 1 shared live comparison arena → unified Gate 5.5 automated telemetry & 6-view visual sheets → RLAIF rubric ranking. |
