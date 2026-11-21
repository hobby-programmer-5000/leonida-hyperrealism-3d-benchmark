# Verbatim Prompts & Reference Generation Archive

This archive records the key prompts used across `v1`, `v2`, Pass 5 Paper-Backed Shaders, and `v1`/`v2` Gemini Omni 1.2 Flash V2V renders (all new `v2` assets use the 100% original **`Leonida`** persona).

---

## 1. Inspiration Source (Explicit Credit)
- **Original Benchmark Inspiration:** `@noclipepe` on X (`https://x.com/noclipepe/status/2123720356930224464` and `https://x.com/noclipepe/status/2122881293637521868`), comparing frontier coding agents building a hyper-realistic 3D character showcase in Three.js under identical prompt & reference conditions.

---

## 2. `v2` Lookdev Reference Sheet Prompts (`assets/refs/`)

### `ref_01_studio_turnaround.png` (Front, 3/4, Side Warm Cream Studio Turnaround)
> Photorealistic 3D character lookdev turnaround sheet on a seamless warm ivory studio backdrop (#f4eee4), showing three full-body views side-by-side (front standing in confident contrapposto pose with left hand on hip and smartphone in right hand, 3/4 view, and side profile) of an original fictional athletic 27-year-old Latina woman named Leonida (1.68m tall). Half-up French braided wavy dark espresso hair, 18K gold hoop earrings, layered double gold chain necklaces, cropped dark burgundy pebbled leather biker jacket with silver snaps and zippers, ribbed ivory tank top, brown leather belt with brass buckle, high-waist indigo denim jeans, wristwatch, and matte black lace-up combat boots. Soft museum softbox lighting with grounded soft studio shadows, ultra-sharp fabric weave, leather grain, and natural skin tone.

### `ref_02_portrait_closeup.png` (Front & 3/4 Portrait Close-Up Diptych)
> Photorealistic 3D character portrait lookdev diptych (front close-up and 3/4 close-up side-by-side) on a neutral warm grey-taupe studio background, showing the exact same original fictional 27-year-old Latina woman Leonida: sunlit olive skin with fine natural pores and subtle freckles across the nose bridge and cheeks, deep expressive dark espresso-brown eyes with realistic sclera and specular catchlights, natural arched dark brows, delicate lashes, glossy satin rose-nude lips, half-up French braided wavy dark espresso hair, thin 18K gold hoop earrings, double gold chain necklace over collarbones, and dark burgundy pebbled leather biker jacket collar over a ribbed ivory tank top.

### `ref_03_miami_dusk_scene.png` (Ocean Drive Coastal Twilight Environment)
> Photorealistic cinematic environment concept shot of Miami Ocean Drive at golden-violet magic-hour sunset: rain-slicked wet asphalt boulevard with crisp mirror puddles reflecting glowing pastel pink and turquoise Art Deco neon signage ("VICE OCEAN VIEW" / "LEONIDA") on a curved cream stucco coastal hotel, tall swaying tropical palm silhouettes against a coral-magenta twilight sky, and a gleaming metallic sunset-teal classic 1970s muscle car with chrome bumpers and warm quad headlights parked along the curb.

---

## 3. `v2` Gemini Omni 1.2 Flash 1080p V2V Prompt (`scripts/omni_v2v_leonida.py`)

```text
Transform this 3D character showcase animation into ultra-photorealistic cinematic live-action film footage shot on 35mm anamorphic cinema lenses at golden-violet Miami Ocean Drive magic-hour sunset. Preserve the exact camera movement, framing, pose, and continuous motion from the input video. Use the first reference image to lock the young Latina woman's exact facial identity, warm sunlit olive skin with fine natural pores and subtle freckles, dark espresso eyes, natural arched brows, glossy satin lips, half-up French braided dark espresso wavy hair, and 18K gold hoop earrings. Use the second reference image to lock her exact full-body wardrobe: cropped dark burgundy pebbled leather biker jacket with silver snaps and zippers, ribbed ivory tank top, layered double gold chain necklaces, brown leather belt, high-waist indigo denim jeans, wristwatch, smartphone in right hand, and lace-up matte black combat boots. Use the third reference image for the Ocean Drive coastal twilight atmosphere: wet rain-kissed asphalt mirroring glowing pink and turquoise Art Deco neon hotel signs, swaying tropical palm tree silhouettes against a coral-magenta sunset sky, and a gleaming metallic sunset-teal classic 1970s muscle car parked nearby. Maintain single continuous visual consistency with zero sudden cuts beyond the source camera motion. Keep everything else the same. Sound design: warm tropical evening coastal breeze, soft rustling palm fronds, distant ocean surf, subtle neon hum, and atmospheric vintage synth-wave twilight ambiance. No dialogue.
```

---

## 4. `v1` Sanitized Omni 1.2 Flash V2V Prompt (Reference Baseline — `v1-lean-swarm/scripts/omni_v2v_rerender.py`)

```text
Transform this 3D animation into ultra-photorealistic cinematic live-action film footage shot on 35mm anamorphic cinema lenses at Miami magic-hour sunset. Keep the exact camera movement, framing, pose, and character continuity of the athletic Latina woman with braided wavy espresso hair, gold hoop earrings, layered gold necklace, cropped burgundy pebbled leather biker jacket, ribbed cream tank top, indigo denim jeans, and dark combat boots. Upgrade the coastal Ocean Drive street with photorealistic wet asphalt neon reflections, glowing pastel Art Deco hotel signage, swaying palm silhouettes against a coral-violet sunset sky, and a gleaming metallic teal classic 1970s muscle car. Keep everything else the same. Sound design: warm tropical evening ocean breeze, rustling palms, faint neon hum, and atmospheric twilight synth ambiance. No dialogue.
```
