/**
 * Leonida V3 — Track 3: Clean-Room Swarm Neon (Lead Character Asset Track)
 * Loads tracks/track3-neon/leonida_v3_neon.glb, applies V3 Academic Shaders
 * (Penner/Jimenez SSS, Marschner/Chiang Hair, Hill RNM, Heitz Multi-Scatter GGX,
 * Conty Estevez & Kulla Charlie Sheen), and drives subtle organic idle breathing.
 */

const GLB_FILENAME = 'leonida_v3_neon.glb';
const GLB_VERSION = 'v=4';

export async function createTrack(ctx) {
  const { THREE, GLTFLoader, sharedShaders, baseUrl } = ctx;
  const glbUrl = `${baseUrl}/${GLB_FILENAME}?${GLB_VERSION}`;

  const loader = new GLTFLoader();
  const gltf = await new Promise((resolve, reject) => {
    loader.load(glbUrl, resolve, undefined, reject);
  });

  const rootGroup = new THREE.Group();
  rootGroup.name = 'Track3_Neon_Leonida_Root';

  const charPivot = new THREE.Group();
  charPivot.name = 'Track3_Neon_BreathPivot';
  charPivot.add(gltf.scene);
  rootGroup.add(charPivot);

  // Verify exact ground contact at Y = 0.000 (keeps boot lug soles planted cleanly on cyclorama)
  gltf.scene.updateMatrixWorld(true);
  const bbox = new THREE.Box3().setFromObject(gltf.scene);
  if (Number.isFinite(bbox.min.y) && Math.abs(bbox.min.y) > 0.0005) {
    gltf.scene.position.y -= bbox.min.y;
  }

  // Hygiene pass before shader enhancement: crisp ALPHA_MASK on feathered hair/lashes + zero GTAO halo on lashes
  gltf.scene.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (let i = 0; i < mats.length; i++) {
      const m = mats[i];
      if (!m) continue;
      const nm = (m.name || '').toLowerCase();
      if (nm.includes('eyelash')) {
        obj.userData.noGTAO = true;
        m.alphaTest = 0.14;
        m.transparent = false;
        m.depthWrite = true;
        m.side = THREE.DoubleSide;
      } else if (nm.includes('hair_wavy')) {
        m.alphaTest = 0.28;
        m.transparent = false;
        m.depthWrite = true;
        m.side = THREE.DoubleSide;
      } else if (nm.includes('eyes')) {
        obj.userData.noGTAO = true;
      }
      if (m.aoMap && m.aoMapIntensity == null) {
        m.aoMapIntensity = 0.65;
      }
    }
  });

  // Apply Leonida V3 Shared Paper-Backed Shaders (Penner SSS, Chiang Hair, Hill RNM, Heitz GGX, Charlie Sheen)
  let shaderReport = { upgradedCount: 0, roles: {} };
  if (sharedShaders && typeof sharedShaders.enhanceCharacter === 'function') {
    shaderReport = sharedShaders.enhanceCharacter(gltf.scene);
  }

  // Re-ensure eyelash, feathered hair & eye crispness post-upgrade
  gltf.scene.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    const m = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    const nm = ((m && m.name) || '').toLowerCase();
    if (nm.includes('eyelash')) {
      obj.userData.noGTAO = true;
      obj.castShadow = false;
      m.alphaTest = 0.14;
      m.transparent = false;
      m.depthWrite = true;
      m.alphaToCoverage = true;
      m.side = THREE.DoubleSide;
      m.needsUpdate = true;
    } else if (nm.includes('hair_wavy')) {
      m.alphaTest = 0.28;
      m.transparent = false;
      m.depthWrite = true;
      m.alphaToCoverage = true;
      m.side = THREE.DoubleSide;
      m.needsUpdate = true;
    } else if (nm.includes('eyes')) {
      obj.userData.noGTAO = true;
      m.clearcoat = 1.0;
      m.clearcoatRoughness = 0.03;
      m.roughness = 0.08;
      m.needsUpdate = true;
    }
  });

  let currentMode = 'CREAM_STUDIO';

  function update(_dt, elapsed, state) {
    // Freeze micro-sway in Clay/Wireframe or deterministic QA captures at t=0 for crisp pixel comparison
    const t = Number(elapsed) || 0;
    const isInspect = currentMode === 'CLAY' || currentMode === 'WIREFRAME';
    const amp = isInspect ? 0.0 : 1.0;

    // Subtle anatomical breathing & natural postural balance anchored at ground Y = 0.000
    const breath = Math.sin(t * 1.45) * 0.5 + 0.5;
    const sway = Math.sin(t * 0.62) * 0.0042 * amp;
    const nod = Math.sin(t * 0.91 + 0.7) * 0.0022 * amp;

    // Feet stay firmly planted on floor (scale around Y=0 pivot!)
    charPivot.scale.set(
      1.0 + breath * 0.0014 * amp,
      1.0 + breath * 0.0018 * amp,
      1.0 + breath * 0.0016 * amp
    );
    charPivot.rotation.set(nod, sway * 1.4, -sway * 0.45);
    charPivot.position.set(0, 0, 0);

    // Keep deterministic pose neutral at t === 0
    if (state?.deterministic && Math.abs(t) < 1e-4) {
      charPivot.scale.set(1, 1, 1);
      charPivot.rotation.set(0, 0, 0);
    }
  }

  function setLookdevMode(mode) {
    currentMode = String(mode || 'CREAM_STUDIO').toUpperCase();
  }

  function getMeta() {
    return {
      id: 'track3',
      name: 'Track 3: Clean-Room Swarm Neon',
      shortLabel: 'T3 · Neon',
      paradigm: 'Clean-Room Multi-Agent Swarm',
      model: 'Gemini 4 Neon',
      technique:
        'MPFB2 CC0 Watertight Base + Sculpted Twin French Braids & Tailored 3D Wardrobe + RTX 2070 OptiX 2K PBR/AO Baking',
      glbPath: glbUrl,
      notes: `Upgraded ${shaderReport.upgradedCount} PBR materials across ${Object.keys(shaderReport.roles || {}).length} academic shader roles.`,
    };
  }

  function dispose() {
    // Arena's disposeObjectTree cleans geometries, materials & non-shared textures on unmount
  }

  return {
    group: rootGroup,
    update,
    setLookdevMode,
    getMeta,
    dispose,
  };
}
