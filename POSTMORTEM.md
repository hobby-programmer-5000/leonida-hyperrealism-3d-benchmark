# Forensic Post-Mortem (Aftermath): v1 → v2 → Blender 5.3 → Omni V2V

> **Methodology:** Every timeline entry, model switch, failure mode, and bottleneck below was audited directly against the complete `1,117`-step conversation log (`transcript.jsonl`, `transcript_full.jsonl`, task logs, and all 13 subagent trajectories spanning `2026-11-20 20:18 KST` → `2026-11-21 11:27 KST`, `~15h 09m` wall-clock). Nothing is reconstructed from memory.

---

## 1. Chronological Execution & Model-Switch Timeline

| Phase | Main Steps | Window (KST) | Main Planner Model | Calls | Outcome & Key Inflection |
|---|---:|---|---|---:|---|
| **Phase 0 — Benchmark Scout** | `1–123` | `20:18–21:17` | `gemini-4-hydrogen-xhigh` | 35 | Slimjet MCP timeout diagnosis (`Steps 16–31`); built-in browser subagent (`9421073b`, `161` calls) scraped `@noclipepe` X posts + 5 videos; manual X login (`Steps 49–60`); wrote `handoff_to_argon.md`. |
| **Phase 1 — Master Blueprint** | `125–150` | `21:32–21:36` | `gemini-4-argon-high` | 7 | Full frame-by-frame audit + **4+1 Full Swarm** blueprint. Hit **Policy Block #1** (`Step 149`). **Single heavy turn burned Argon weekly quota (`27% → 0%`).** |
| **Phase 2 — `v1` Lean Swarm + Omni** | `152–358` | `23:47–01:35` | `gemini-4-neon-xhigh` | 76 | Partial rewarming (`lines[-15:]`) + `/compact` (`Steps 161–162`) → compressed to **`2+1 Lean Swarm`** with **0 ref images**. Built `gta6-lucia-hyperrealism` (`90.4K` tris) + 3 extensions + `gemini-omni-1.2-flash` 26s V2V (`Steps 341–350` hit **Policy Blocks #2 & #3** before trademark cleanup succeeded at `Step 358`). Bucket fell to `5%`. |
| **Phase 3 — Quota Thrash & Deadlock** | `361–416` | `01:38–01:53` | `3.8-flash-high` → `claude-opus-5-5-high` → `3.8-flash-medium` | 22 | Rebranded character to original **`Leonida`** (`Step 359`). Quota thrashing across 3 models triggered forced compaction (`Step 398`) and **4 consecutive Apache-2.0 copyright recitation blocks** (`Steps 408–414`) that Flash-Medium repeatedly misdiagnosed as franchise policy. |
| **Phase 4 — `v1` Audit & `v2` Full Swarm** | `419–595` | `02:16–04:11` | `gemini-4-neon-xhigh` | 70 | Complete transcript audit (`Step 472`) → generated **3 lookdev reference sheets** (`ref_01..03`) → **`4+1 All-Neon-XHigh` Full Swarm** built `leonida-v2-full-swarm` (`271.8K` tris, `60 FPS`) in only **24% quota** (less than `v1` Lean's 66%!). |
| **Phase 5 — Paper-Backed 4K Lookdev** | `596–670` | `04:17–04:48` | `gemini-4-neon-xhigh` | 30 | Implemented Penner 6-Gaussian Skin LUT, Jimenez Dual-Lobe GGX, Hill/Barré-Brisebois RNM, Estevez-Kulla Charlie Sheen, `CleanGTAOPass`, `THREE.AgXToneMapping`, `16×` anisotropy, negative-fill HDR IBL (`44%` cumulative quota, `0` errors/warnings). |
| **Phase 6–8 — Free Blender 5.3 + 360° QA + `v2` Omni** | `671–1162` | `04:52–11:45` | `gemini-4-neon-xhigh` | 100+ | Installed Blender 5.3 + RTX 2070 OptiX + MPFB2 CC0 + free `Hunyuan3D-2.1`. Built live 4-model switcher (`60 FPS`). User 360° audit exposed 4 grafting defects (`Steps 950–1110`), fixed in Passes 7–8, followed by deterministic 26.0s `v2` Omni 1080p V2V. |

---

## 2. Human-Side Bottlenecks (5 Self-Diagnosed + 5 Forensically Discovered)

### A. Verification of the 5 User-Identified Bottlenecks
1. **Partial Context Rewarming on `Argon → Neon` Switch + Immediate `/compact` (`Steps 151–176`):**
   - At `Step 151`, Neon was asked to read only `"handoff 이후의 대화"` (vs `Step 124` where Argon read the full history). Neon sampled only truncated tail snippets (`lines[-15:]`, `Step 152`), skipping `handoff_to_argon.md` and `@noclipepe`'s captured frames. Running `/compact` at `Step 161` immediately before `"방안 A로 가자"` (`Step 163`) erased raw context, causing `v1` to miss `@noclipepe`'s `"Same prompt. Same references."` setup and launch with **0 reference images**.
2. **Quota-Driven Model Switching Causing Context Pollution (`Steps 64, 124, 151, 359, 376, 396, 417`):**
   - **7 planner transitions across 6 distinct models.** Handing a 10-image turn to `Argon High` (`Step 124`) burned its entire weekly bucket (`27% → 0%`) in 1 turn. Later panic-switching `Neon (5%) → Flash High (2%) → Opus 5.5 High (Step 376) → Flash Medium (Step 396)` triggered forced compaction (`Step 398`) and stalled ~40 minutes inside Flash-Medium's recitation deadlock.
3. **Missing Content / Copyright / Trademark Policy Pre-Flight (`Steps 0, 149, 341–350, 359, 408–414`):**
   - Starting `Step 0` with `"GTA 6 가장 유명한 주인공 하나"` propagated `"GTA VI"`, `"Lucia Caminos"`, `"ankle monitor"`, and directory `gta6-lucia-hyperrealism` across all prompts and files — triggering **3 distinct policy blocks** (`Step 149` Argon output filter; `Steps 341–350` two failed 1080p Omni V2V calls with `400 prohibited_content`) and forcing an emergency mid-flight rebrand to **`Leonida`** at `Step 359`.
4. **Late Discovery of Blender, Graphics Papers & Open-Source 3D Tooling (`Steps 0, 470, 607, 673, 722–728`):**
   - Started in pure procedural Three.js (`blender: None` at `Step 470`). Academic 4K realism papers were introduced **8 hours in** (`Step 607`), and Blender 5.3 + MPFB2 **8.5 hours in** (`Step 673`), triggering mid-session installs and pauses (`Steps 722–728`).
5. **Incremental Patching & Mesh Grafting Instead of Clean Redesign (`Steps 254, 684, 952, 968, 972, 1110`):**
   - Repeatedly layering patches/comparisons (`"이것들 적용해봐 하나 씩"`, `"다해보고 뭐가 좋은지 확인해보자"`, `"어 둘 다 해서 비교해봐"`) led directly to slicing a fused Hunyuan3D mesh and welding an MPFB2 head onto it — producing the exact failure chain diagnosed by the user at `Step 968`: *"이미 했던 걸 수정하느라 어색하게 뭉개진걸까?"* (back hole, hip patches, flared neck funnel).

### B. 5 Additional Human-Side Bottlenecks Uncovered in the Transcript
6. **5× Scope Creep vs `@noclipepe` Benchmark Carried Into Both `v1` & `v2` (`Steps 0, 472–473`):**
   - `@noclipepe`'s Astra benchmark spent 48 minutes purely on 1 character in a minimal studio. `Step 0` expanded scope 5× (character + Art Deco hotel + 1970s muscle car + wet Miami Ocean Drive + 26s video pipeline), and `Step 473` kept all 5 axes in `v2` instead of isolating character quality first.
7. **Conflated Visual Acceptance Criteria: Real-Time WebGL2 vs Offline Omni V2V (`Steps 0, 671, 1110`):**
   - Real-time 60 FPS WebGL2 rasterization was compared against photoreal 2D lookdev sheets (`Step 671`), and at `Step 1110` live WebGL2 (`127.0.0.1:8766`) was inspected expecting offline `gemini-omni-1.2-flash` V2V photorealism to appear inside the browser canvas.
8. **Unprepared Local Environment, Credentials & Free Tokens (`Steps 0, 24–27, 49, 299, 706, 751, 956–977`):**
   - Slimjet lacked `--remote-debugging-port` (`Steps 24–27`, 60s MCP timeout); X was unauthenticated (`Step 49`); `GEMINI_API_KEY` was unset (`Step 299`); **no free Hugging Face `HF_TOKEN` and no local PyTorch/CUDA stack** (`Step 967`) directly blocked free ZeroGPU Spaces (`Hunyuan3D-2.1` bust & `TRELLIS` hit `0s left` anonymous quota).
9. **Terse Approvals Without Upfront 360° Visual Acceptance Criteria (`Steps 163, 473, 559, 684, 950–972`):**
   - High-level go-aheads without explicit visual sign-off checklists (e.g., mandatory 360° turntable + close-up portrait + back/hips audit) delayed human orbit inspection until ~14 hours into the session (`Steps 950–972`).
10. **Minor Local Path Detour (`Steps 246–253`):**
    - Running `ffmpeg -i lucia_gta6_showcase.webm` after `cd C:\ffmpeg\bin\` instead of referencing `C:\Users\ckstn\Downloads\`.

---

## 3. AI / Agent Architecture Bottlenecks (8 Transcript-Evidenced Failures)

1. **`v1` Over-Compression (`2+1 Lean Swarm`) + Blind Builders (`Steps 152, 160, 180, 197, 472`):**
   - `character` inspected **0 screenshots** until after Pass 3 (`sub-step 164`), `world-cinema` inspected **0 screenshots** through Fix Round 2 (`sub-step 114`), and `Medium` verifier capped at 2 rounds prematurely approved flawed geometry (`"HUGE leap — flawless!"`). **Proof:** `v2`'s `4+1 All-XHigh` Swarm actually consumed **less quota (`24%` vs `66%`)** because clear domain boundaries + mandatory visual reads eliminated rework thrashing!
2. **Zero Reference Images Before `v1` Pass 1 (`Steps 180, 472`):**
   - Forced blind JS `Sphere + gauss2D` lofting with no visual target.
3. **Omni SDK `v1beta` Omission & Unsanitized Prompts (`Steps 316, 341–350`):**
   - First live Omni call hit `404` on default `v1` (`Step 316`); next two 1080p calls failed with `400 prohibited_content` due to unstripped franchise terms and close-up face ref upload.
4. **Apache-2.0 Recitation Deadlock + 4× Self-Misdiagnosis (`Steps 398, 407–415`):**
   - `gemini-3.8-flash-medium` tried to emit verbatim Apache-2.0 text, hit 4 consecutive recitation blocks, and falsely blamed `"GTA VI"`/`"Lucia"` in every thinking trace instead of switching to short MIT license text.
5. **Missing `swarm_wait` Prompting Confused User Turns (`Steps 560–575`):**
   - Coordinator ended turns without `swarm_wait` while `@face-hair` was still working, triggering `"어 내가 필요하다는데? 뭘 해야해?"` (`Step 563`) and `"내 답변?"` (`Step 571`).
6. **Destructive `bmesh` Slicing + 0 Rear/Side Audit Shots in Pass 6 (`Steps 815, 929, 935, 950–972`):**
   - Pass 6 verification brief requested **8 front/3/4 views and 0 rear (`180°`) views** — so `art-director` signed off `[done]` completely blind to the gaping jacket back hole and rectangular hip patches until the user rotated the camera manually!
7. **Polar Neck-Weld Regression Including Back-Hair Volume (`Steps 985–1111`):**
   - Pass 7 auto-radius measurement at `Z=1.416` sampled back hair (`r ≈ 0.08m`) together with the neck (`r ≈ 0.045m`), flaring MPFB2's neck into a funnel until clamped to `[0.038..0.048m]` in Pass 8.
8. **Unbounded Browser Subagent Burn & Silent Monitor Failover (`Steps 46–123`, `monitor` log):**
   - Browser subagent `9421073b` consumed `161` calls (`2,052` steps) from the shared Gemini bucket; stall monitor `9282aa84` ran 526 steps and silently failed over from `Neon XHigh` to `Claude Sonnet 5.5 Low`.

---

## 4. Concrete V3 Non-Negotiable Engineering Rules

1. **Zero Franchise/IP Strings From Step 0:** Invent original persona, location, and repo names before generating the very first prompt.
2. **One Clean Scratch Architecture — Zero Frankenstein Mesh Grafting:** Decide upfront between (a) Blender 5.3 + MPFB2/artist-sculpted 360° watertight character + real clothing simulation/sculpting, or (b) high-res single-piece neural 3D with a free `HF_TOKEN` / local PyTorch CUDA — never glue two heterogeneous meshes at the neck.
3. **Pre-Flight Tooling & Auth Checklist Before Step 1:** Verify Blender, ffmpeg, `GEMINI_API_KEY`, free `HF_TOKEN` (if using HF Spaces), Playwright/Chrome DevTools, and model quotas *once* before starting.
4. **Lock 3–4 Reference Sheets & Explicit Acceptance Targets Before Pass 1:** Separate Real-Time WebGL2 quality goals from Offline Cycles and Generative Omni V2V goals.
5. **Mandatory 360° 6-View QA Gate on Every Pass:** Every verification pass MUST inspect Front, 3/4 Front, Side, **Rear Upper/Neck (`180°`)**, **Rear Hips/Lower (`180°`)**, and Tight Portrait Close-Up — zero sign-off without rear views.
6. **No Mid-Flight Quota Thrashing / Never Partial-Rewarm:** Commit to one stable planner + `4+1 All-Neon-XHigh` Swarm (proven lower quota than Lean!); if handoff is unavoidable, read the **entire** structured handoff contract verbatim, never `lines[-15:]`.
