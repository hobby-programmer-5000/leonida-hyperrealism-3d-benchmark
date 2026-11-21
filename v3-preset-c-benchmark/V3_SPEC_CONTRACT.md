# Leonida V3 — Clean-Room Specification & Track Interface Contract (Preset C)

> **Gate 0 Compliance (NON-NEGOTIABLE):** 100% original fictional character **`Leonida`**. Zero third-party game franchise names, zero trademarked character/city/studio references, zero ankle monitors, zero reused `v1`/`v2` code or `.glb` assets.

---

## 1. Scope & Parity Goal (`@noclipepe` Character-First Studio Parity)

- **Primary Focus:** 100% of every track's polygon, texture, and shader budget is dedicated to **AAA photoreal 360° character fidelity** (facial anatomy, pores/freckles, wet corneal eyes, sculpted half-up braided wavy espresso hair, fitted cropped burgundy leather biker jacket with lapels/snaps/zippers/back seams, ribbed ivory cotton tank top, high-waisted indigo denim jeans with stitched front & back pockets/belt, black lace-up combat boots, 18K gold hoops & layered chains, watch).
- **Stage:** Clean Studio Cyclorama (`Cream Studio`, `Neutral Studio`, `Miami Dusk IBL`, `Sculpt Clay`, `Wireframe`, `SSS Inspector`) served live at **`http://127.0.0.1:8767/`**.
- **Anti-Grafting Mandate (Learned from `v2` Post-Mortem):** **ZERO Frankenstein neck-slicing / two-heterogeneous-mesh grafting.** Every character MUST have a **100% continuous, watertight 360° anatomical head-to-neck-to-torso surface** (either procedural unified mesh OR Blender 5.3 MPFB2 watertight human with fitted 3D clothing).

---

## 2. Locked Anatomical Coordinate System (Three.js Right-Handed Y-Up)

| Landmark | World Coordinate (meters) | Notes |
|---|---|---|
| Ground / Boot Soles | `Y = 0.000` | Feet planted flat on cyclorama floor, centered on `X = 0, Z = 0` |
| Facing Direction | `+Z` | Character looks straight toward `+Z` (Three.js front camera at `(0, y, +d)`) |
| Total Standing Height | `Y = 1.680 ± 0.015` | Boot sole `0.000` to hair crown `~1.680` |
| Pelvis / Hip Center | `Y ≈ 0.890` | Used for Back-Hips 180° audit camera |
| Waist / Belt | `Y ≈ 1.035` | Jacket hem meets high-waisted denim waistband |
| Neck Base / Collarbone | `Y ≈ 1.400` | Continuous anatomical neck (ZERO gap, ZERO seam!) |
| Eye Center Line | `Y ≈ 1.568` | Used for Portrait Macro & 3/4 Portrait audit cameras |

*Blender Z-Up → glTF 2.0 Export Note:* Always export with `export_yup=True`, feet at Blender `Z = 0.000`, character facing Blender `-Y` (which exports to Three.js `+Z`!).

---

## 3. Shared Lookdev Reference Ground Truth (`assets/refs_v3/`)

All 3 benchmark tracks receive the **exact same brand-new clean-room V3 reference images** (verified pixel coordinates below in **Blender bottom-up convention `row 0 = bottom`**):
1. `assets/refs_v3/v3_ref_01_turnaround_front_back.png` (`1376×768`) — **3-Panel Orthographic Studio Turnaround (`0° Front` + `90° Side` + `180° Back`)** on warm cream seamless backdrop (`#EFE7DC`), symmetrical A-pose, pre-cropped cleanly for direct projection:
   - `assets/refs_v3/v3_crop_front.png` (`458×768`): foreground bbox `x=[86..426]`, `cx=256.0`, `y=[16..733]`, **`h=717 px`** (`426.8 px/m` for `1.68m`)
   - `assets/refs_v3/v3_crop_side.png` (`458×768`): foreground bbox `x=[75..318]`, `cx=196.5`, `y=[17..733]`, **`h=716 px`** (`426.2 px/m`)
   - `assets/refs_v3/v3_crop_back.png` (`460×768`): foreground bbox `x=[71..397]`, `cx=234.0`, `y=[18..733]`, **`h=715 px`** (`425.6 px/m`) — note horizontal mirror sign for `+Y` back view: `u_back = cx - x_world * px_per_m`!
2. `assets/refs_v3/v3_ref_02_portrait_macro.png` (`1024×1024`) — **Dead-Straight `0°` Symmetrical Shadowless Beauty Portrait Close-Up**:
   - `L_EYE = (422, 650)`, `R_EYE = (597, 661)` → `cx = 509.5`, `ey = 655.5`, `ipd = 175.0 px`, `mouth_y = 460`, `chin_y = 339`, `eye_to_chin = 316.5 px`
   - Verified lighting symmetry: `cheek_l = [0.902, 0.686, 0.533]` vs `cheek_r = [0.906, 0.694, 0.549]` (`<0.008` delta — pure neutral albedo!)
3. `assets/refs_v3/v3_ref_03_dusk_hero_lookdev.png` (`1376×768`) — **Cinematic Coastal Dusk Lighting Target** (warm sunset key + magenta/cyan rim lookdev target for the `Miami Dusk IBL` mode & final 1080p Omni V2V).

---

## 4. Mandatory Track ES Module Interface (`tracks/<track_id>/index.js`)

Every track (`track1-carbon`, `track2-argon`, `track3-neon`) MUST export:

```js
/**
 * @param {object} ctx - { THREE, GLTFLoader, renderer, sharedShaders, baseUrl }
 * @returns {Promise<{
 *   group: THREE.Group,
 *   update?: (dt: number, elapsed: number, state: object) => void,
 *   setLookdevMode?: (mode: string) => void,
 *   getMeta: () => {
 *     id: string,
 *     name: string,
 *     shortLabel: string,
 *     paradigm: string,
 *     model: string,
 *     technique: string,
 *     glbPath?: string | null,
 *     notes: string
 *   },
 *   dispose?: () => void
 * }>}
 */
export async function createTrack(ctx) { ... }
```

- Any local `.glb` or texture URL MUST resolve cleanly relative to `ctx.baseUrl` (e.g., `${ctx.baseUrl}/leonida_v3.glb?v=1`) with **ZERO 404s**.
- When `sharedShaders.enhanceCharacterMaterial(mat, role)` is available, tracks may invoke it to apply V3's paper-backed Penner/Jimenez SSS, Chiang/Marschner Hair, Heitz Multi-Scatter GGX, Hill RNM, and Estevez-Kulla Charlie Sheen — OR provide their own custom GLSL implementation!

---

## 5. RTX 2070 GPU Serialization Wrapper (`scripts/run_blender_locked.py`)

Because our local machine has one `8 GB` RTX 2070 Max-Q GPU, any track running Blender 5.3 OptiX MUST invoke Blender via:
```powershell
python C:\Users\ckstn\.gemini\antigravity\scratch\leonida-v3-benchmark\scripts\run_blender_locked.py <your_blender_script.py>
```
This acquires an exclusive cross-process file lock so parallel benchmark tracks NEVER collide or OOM on GPU VRAM.

---

## 6. Gate 5.5 — Mandatory 6-View 360° Automated QA Rubric

No track is marked complete until it passes **BOTH**:
1. **Offline Blender OptiX 6-View Audit** (for Blender tracks, via `scripts/audit_v3_cycles_6view.py` → `Front Full`, `3/4 Front`, `Side 90°`, **`180° Back Neck/Hair`**, **`180° Back Hips/Jeans`**, `Portrait Macro`), inspected visually via `read_file`.
2. **Live 60 FPS WebGL2 Arena Audit (`http://127.0.0.1:8767/`)** via `v3-qa-director`:
   - `consoleErrors === 0`, `consoleWarnings === 0`, `pageExceptions === 0`, `networkFailures (404s) === 0`
   - All **6 mandatory camera angles** visually inspected (`Front Full`, `3/4 Front`, `Side 90°`, **`180° Back Upper`**, **`180° Back Lower`**, `Portrait Macro`)
   - `FPS >= 55` at `1440×900` + zero HUD overlap at `700×900`.
