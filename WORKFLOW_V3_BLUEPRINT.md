# Reusable AI Engineering & Research Benchmark Workflow (V3 Blueprint)

This document critically evaluates the user's proposed **6-Step Reusable Workflow** against empirical evidence from our 15-hour `v1 → v2 → Blender 5.3 → Omni V2V` transcript ([POSTMORTEM.md](./POSTMORTEM.md)) and hardens it into a **general-purpose, domain-agnostic template** reusable across 3D graphics, games, web apps, AI pipelines, and multimedia benchmarks.

---

## 1. Critical Review of the Proposed 6-Step Workflow

### User's Proposed Flow
> `1) Benchmark Post/Topic Input` → `2) Computer/Browser Deep Analysis` → `3) GitHub & Academic Paper Discovery` → `4) Reference Logging + 2× Anti-Hallucination Fact-Check` → `5) Tooling + One-Shot (Carbon) / Orchestration (Argon) / Swarm (Neon) Architecture Design` → `6) Default Best-Quality Mode + Budget Mode + Full-Benchmark Mode`

### Verdict: **Highly Reusable Across Domains (8.5 / 10 Core Architecture — 10 / 10 Once 4 Missing Gates Are Added!)**

**Why the core 6-step skeleton works cleanly for future projects:**
- **Steps 1–2 (Evidence-First Benchmarking):** Inspecting the actual target artifact (posts, screenshots, frame-by-frame videos, live demos) eliminates guesswork and anchors quantitative parity metrics (e.g., FPS, triangle budget, visual framing, latency).
- **Steps 3–4 (Paper/GitHub Grounding + Double Fact-Checking):** Directly mirrors what produced our biggest single leap in `v2` (Pass 5 Penner/Jimenez/Hill/Estevez-Kulla shaders + Blender 5.3/MPFB2 discovery), while the 2× citation audit (`ref-fact-checker` Tier 0–2 + live Crossref/DOI/local file check) eliminates fabricated papers/methods.
- **Steps 5–6 (Model-Tier Routing + 3 Execution Presets):** Matching architecture style to model strengths and offering `Best Default` / `Budget` / `Full Benchmark` presets prevents both premature under-engineering (`v1` Lean failure) and uncontrolled quota burn.

### 4 Critical Gaps Caught by Our `v1/v2` Post-Mortem (Must Be Patched Before V3!)

| Gap in Original 6 Steps | What Happened in `v1/v2` Without It | Hardened Gate Added Below |
|---|---|---|
| **Gap 1: No Policy / IP / Trademark Pre-Flight** | `"GTA 6"` / `"Lucia"` caused 3 separate Google policy blocks (`Steps 149, 341–350`), emergency mid-flight rebranding (`Step 359`), and wasted Omni/Argon quota. | **Gate 0 (IP & Policy Sanitization)** before Step 1 output leaves discovery! |
| **Gap 2: No Local Environment / Token / Quota Pre-Flight** | Missing Blender, Slimjet debug port, `GEMINI_API_KEY`, and free `HF_TOKEN` forced 4 mid-session stalls and blocked ZeroGPU Bust generation (`Steps 24, 299, 722, 956`). | **Gate 2.5 (Local Tooling, Auth & Quota Inventory)** right after analysis! |
| **Gap 3: No Visual Reference Lock or Layer Separation** | `v1` started with 0 visual refs (`Step 180`); real-time WebGL2 quality was repeatedly conflated with offline Omni V2V photorealism (`Steps 671, 1110`). | **Gate 4.5 (Reference Lock + Acceptance Contract)** before coding! |
| **Gap 4: No Closed-Loop 360° Verification & Anti-Context-Loss Handoff** | `lines[-15:]` partial rewarming broke `v1` (`Step 152`); Pass 6 checked 0 rear views and missed a gaping jacket back hole (`Steps 929, 968`). | **Gate 5.5 (Handoff Contract + Mandatory Multi-Angle QA Gate)**! |

---

## 2. Hardened Reusable Workflow (`V3 Standard Operating Procedure`)

```mermaid
flowchart TD
    G0["Gate 0: Policy, IP & Scope Lock\n(Original Persona/Names, 1 Primary Target vs Multi-Axis)"] --> S1["Step 1: Benchmark Link / Material Intake"]
    S1 --> S2["Step 2: Browser / Media Frame-by-Frame Analysis\n(Strict Step Budget on Browser Subagent)"]
    S2 --> G25["Gate 2.5: Local Hardware, Tooling, Auth & Quota Audit\n(GPU, Blender, ffmpeg, API Keys, HF_TOKEN, Model Quotas)"]
    G25 --> S3["Step 3: Academic Papers, GitHub Repos & Open-Source Tools"]
    S3 --> S4["Step 4: Reference Registry + 2x Anti-Hallucination Fact-Check\n(DOI/URL + Local Source/Snippet Verification)"]
    S4 --> G45["Gate 4.5: Lookdev Reference Lock & Parity Contract\n(Separate Real-Time vs Offline vs Generative KPIs)"]
    G45 --> S5["Step 5: Architecture & Model-Tier Routing\n(One-Shot Carbon / Orchestration Argon / Swarm Neon)"]
    S5 --> S6["Step 6: Execute Selected Preset\n(Default Best | Budget | Full Multi-Method Benchmark)"]
    S6 --> G55["Gate 5.5: Mandatory 360° / End-to-End Automated QA\n(Front + Rear + Edge Cases + 0 Console Errors)"]
    G55 --> OUT["Final Deliverable + Aftermath Log + Co-Authored GitHub Release"]
```

---

## 3. Verified Model-Routing Matrix (Step 5 — Fact-Checked Against Current Official Specs)

Verified against `gemini-api-dev/SKILL.md` (`L13-L35`) and empirical quota telemetry from `v1/v2`:

| Execution Pattern | Recommended Model Tier | Verified Role & Strength | Operational Guardrail (Learned from `v1/v2`) |
|---|---|---|---|
| **One-Shot Master Prompt / Deep Single-Agent** | **`gemini-4-carbon`** *(fallback: `gemini-4-neon` XHigh if Carbon unavailable on plan)* | 1M context, strongest frontier reasoning for sustained single-agent coding, proofs, and zero-shot architecture. | Always lock Gate 0 (IP-clean) + Gate 4.5 (refs) inside the single prompt; never rely on implicit memory. |
| **Strategic Orchestration & Tight Research Loops** | **`gemini-4-argon`** | 1M context, efficient frontier reasoning for interactive architecture, research synthesis, and master blueprints. | **Protect weekly quota:** feed concise structured specs + 2–3 key images max per turn (dumping 10 raw screenshots in 1 turn burned `27% → 0%` at `Step 150`!). |
| **Parallel Multi-Agent Swarm (`4+1` Clean Ownership)** | **`gemini-4-neon` (XHigh)** | Empirically our highest-ROI engine: `v2` `4+1 All-XHigh` Swarm used **only 24% quota** (vs `v1` Lean's 66%) with 3× better output! | **Never compress to overloaded `2+1` Lean or downgrade verifier to `Medium`.** Every builder MUST inspect visual outputs directly; monitor stays silent once `[done]` posts. |
| **Scouting, Media Prep & Mechanical Tasks** | **`gemini-4-hydrogen`** / **`gemini-3.8-flash`** | Fast multimodal scouting, reference image generation, CLI scripts. | Cap browser subagent steps (avoid 161-call burn); never ask Flash-Medium to emit long verbatim license text (recitation deadlock; use MIT). |
| **Offline Photoreal Video Re-Rendering** | **`gemini-omni-1.2-flash`** (`v1beta`) | 3s–15s V2V editing (`<= 15s` per clip), up to 30s extension, 1080p/4K output, natural-language ref binding (up to 6 `--image`). | Always strip guide audio (`-an`), keep prompts 100% trademark-free, and include automatic video-only fallback if face-ref upload triggers `400 prohibited_content`. |

---

## 4. Three Reusable Execution Presets (Step 6)

| Preset | When to Choose | Architecture & Cost Profile | Required Outputs |
|---|---|---|---|
| **Preset A — `Best-Effect` (Default ★)** | Production showcase or flagship benchmark (e.g., **V3**) | Gate 0–4.5 complete → **1 clean from-scratch architecture** (no grafting!) → `4+1 All-Neon-XHigh` Swarm (or `Carbon` one-shot) → Blender/native tooling → 360° QA → 1080p Omni V2V. | Interactive live showcase + verified 360° audit + 1080p photoreal video + GitHub release. |
| **Preset B — `Budget / Fast ROI`** | Low remaining quota or rapid prototype validation | Single primary deliverable only (**NO 5× scope creep!** e.g., character studio OR world only) → `Neon XHigh` single orchestrator + 1 verifier → 720p Omni `hero-10s`. | Lean verified prototype using `<15%` bucket quota. |
| **Preset C — `Full Technique Benchmark`** | R&D exploration comparing competing pipelines (like Pass 6–7) | Parallel independent clean builds (e.g., Procedural vs Neural-3D vs CC0 Artist vs Hybrid) — **each built cleanly from scratch without patching previous runs** — evaluated inside one shared live switcher + unified 6-view automated audit. | Apples-to-apples metric table + live comparison switcher + Post-Mortem winner selection. |
