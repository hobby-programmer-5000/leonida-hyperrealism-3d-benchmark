# Top 10 Post-Mortem Guardrails (Never Repeat From `v1` / `v2` / `v3`)

1. **Zero Trademark / Franchise Strings From Step 0:** Franchise names caused 3 policy blocks in `v1`; clean-room original naming achieved `0` policy blocks across `v2` and `v3` image gen + 1080p Omni V2V.
2. **Never Partial-Rewarm Context (`lines[-15:]`):** If handing off across models or compactions, read the entire structured handoff contract verbatim before writing code.
3. **Never Graft Heterogeneous 3D Meshes at the Neck:** Slicing a neural mesh and welding a parametric head caused back holes, hip patches, and neck funnels in `v2`. Build 100% continuous watertight anatomy from scratch.
4. **Always Generate an Explicit `180°` Back Reference at Gate 4.5 (With Clean Multi-Ref Hygiene):** Without a rear orthographic turnaround, back views collapse into flat procedural colors or guessing. When using Nano Banana (`gemini-nano-banana-2.1` / `gemini-3-pro-image`) to build Gate 4.5 sheets, keep active references to `<=6` clean frontal/close-up anchors with minimal text labels (`character A`), strip forcing JSON keywords (`visible`/`dramatic`/`exposed`), sync accessory edits directly on the turnaround grid before extracting individual cells, and flatten/reset to a clean session after 2–3 iterative edits.
5. **Offline Cycles PASS ≠ Live WebGL2 PASS:** V3 Gate 5.5 live Playwright WebGL2 QA caught 3 real bugs invisible in Blender Cycles:
   - Shared-material double `onBeforeCompile` GLSL injection crashes (`vV3Uv` / `v3BlendRNM` redefinition),
   - D3D11 ANGLE `warning X4000` from early returns in helper GLSL functions,
   - glTF `alphaMode: "BLEND"` setting `depthWrite = false` (erasing center-back hair behind opaque torso when `transparent = false` was toggled without `depthWrite = true`) + `TEXCOORD_1` UV-layer name mismatches on joined Blender meshes.
6. **Serialize Local GPU Access Across Parallel Tracks:** Always wrap parallel Blender OptiX processes with `scripts/run_blender_locked.py` on single-GPU 8 GB VRAM machines.
7. **Always Run Live Crossref DOI Verification:** Even genuine papers have reprint/chapter DOI year differences (e.g., Penner & Borshukov 2011 *GPU Pro 2* vs 2018 *GPU Pro 360* chapter DOI `10.1201/9781351261524-5`). Verify programmatically before citing.
8. **Separate Real-Time vs Offline vs Generative KPIs Upfront:** Never grade 60 FPS WebGL2 rasterization against offline 2D renders or Omni V2V video; define explicit metrics for each layer in `SPEC_CONTRACT.md`.
9. **Always Park With `swarm_wait` While Workers Run:** Ending a coordinator turn without `swarm_wait` while Swarm workers are mid-task creates confusing user turns.
10. **Verify Repo Hygiene Before Git Push:** Check `0` files `>50 MB`, `0` regex secret hits, exclude `node_modules/` & temp frames, and verify `git ls-remote` HEAD + dual-author commits.
