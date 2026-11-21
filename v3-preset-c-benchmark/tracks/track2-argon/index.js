/**
 * Leonida V3 — Track 2 (`Orchestration Argon`) Runtime ES Module
 * Paradigm: Strategic Iterative Single-Agent Orchestrator (Gemini 4 Argon High)
 * Technique: Blender 5.3 + MPFB2 100% Continuous Watertight Latina Anatomy +
 *            Tailored 3D Sculpted/Solidified Wardrobe + 3-View (0°/90°/180°) Voronoi-Dilated 2K Baking
 */

export async function createTrack(ctx) {
  const { THREE, GLTFLoader, sharedShaders, baseUrl, maxAnisotropy = 16 } = ctx;
  const loader = new GLTFLoader();
  const glbUrl = `${baseUrl}/leonida_v3_argon.glb?v=4`;

  const gltf = await new Promise((resolve, reject) => {
    loader.load(glbUrl, resolve, undefined, reject);
  });

  const group = new THREE.Group();
  group.name = 'Track2_Argon_LeonidaV3';

  const modelRoot = gltf.scene || new THREE.Group();
  modelRoot.name = 'Leonida_V3_Argon_Model';
  group.add(modelRoot);

  const hairMeshes = [];
  const eyeMeshes = [];

  modelRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.castShadow = true;
    obj.receiveShadow = true;

    const meshName = (obj.name || '').toLowerCase();
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];

    for (let i = 0; i < mats.length; i++) {
      const m = mats[i];
      if (!m) continue;
      const matName = (m.name || '').toLowerCase();

      // Ensure clothing shells and hair cards render cleanly from all 360-deg grazing angles
      if (
        matName.includes('jacket') ||
        matName.includes('tank') ||
        matName.includes('jeans') ||
        matName.includes('belt') ||
        matName.includes('boot')
      ) {
        m.side = THREE.DoubleSide;
      }

      if (matName.includes('hair') || matName.includes('lash') || meshName.includes('hair') || meshName.includes('lash')) {
        m.side = THREE.DoubleSide;
        if (matName.includes('wavyespresso') || matName.includes('lash') || meshName.includes('lash')) {
          m.alphaTest = 0.22;
          m.transparent = false;
          m.depthWrite = true;
          if ('alphaToCoverage' in m) {
            m.alphaToCoverage = true;
          }
        }
      }

      if (matName.includes('eye') || meshName.includes('eye')) {
        m.transparent = false;
        m.opacity = 1.0;
        m.depthWrite = true;
      }

      for (const texKey of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
        const tex = m[texKey];
        if (tex && tex.isTexture) {
          tex.anisotropy = Math.max(tex.anisotropy || 1, maxAnisotropy);
          tex.needsUpdate = true;
        }
      }
    }

    if (meshName.includes('hair') && !meshName.includes('braid') && !meshName.includes('scalp')) {
      hairMeshes.push(obj);
    }
    if (meshName.includes('eyes')) {
      eyeMeshes.push(obj);
    }
  });

  // Apply V3 Academic Shader Suite (Penner/Jimenez Skin SSS LUT, Marschner/Chiang Hair, Hill RNM, Heitz MS-GGX, Charlie Sheen)
  if (sharedShaders && typeof sharedShaders.enhanceCharacter === 'function') {
    sharedShaders.enhanceCharacter(group);
  }

  function update(_dt, elapsed, state = {}) {
    if (state.deterministic) {
      modelRoot.position.set(0, 0, 0);
      modelRoot.rotation.set(0, 0, 0);
      modelRoot.scale.set(1, 1, 1);
      return;
    }

    // Subtle organic studio breathing & micro-posture weight shift
    const breath = Math.sin(elapsed * 1.65);
    const microSway = Math.sin(elapsed * 0.72);
    modelRoot.position.y = Math.max(0.0, breath * 0.0008);
    modelRoot.rotation.y = microSway * 0.0065;
    modelRoot.rotation.z = Math.cos(elapsed * 0.85) * 0.0022;

    // Gentle hair wave micro-response
    for (let i = 0; i < hairMeshes.length; i++) {
      hairMeshes[i].rotation.z = Math.sin(elapsed * 1.35 + i) * 0.0025;
    }
  }

  function setLookdevMode(_mode) {
    // Handled reactively by sharedShaders & studio lighting
  }

  function getMeta() {
    return {
      id: 'track2',
      name: 'Track 2: Orchestration Argon',
      shortLabel: 'T2 · Argon',
      paradigm: 'Strategic Iterative Single-Agent Orchestrator',
      model: 'Gemini 4 Argon (High)',
      technique:
        'Blender 5.3 + MPFB2 Watertight Latina Anatomy + Sculpted/Solidified 3D Wardrobe + 3-View (0°/90°/180°) Voronoi-Dilated 2K Baking',
      glbPath: `${baseUrl}/leonida_v3_argon.glb`,
      notes:
        '100% continuous watertight MPFB2 body (zero neck grafting), landmark-locked 2K v3_ref_02 face, opaque wet-cornea high-poly eyes, sculpted twin French-braid crown + feathered wavy espresso hair, and 3-view (0°/90°/180°) projected biker jacket & high-waisted indigo jeans with real 180° stitched back pockets.',
    };
  }

  function dispose() {
    // Geometry & textures disposed by arena unmount handler
  }

  return {
    group,
    update,
    setLookdevMode,
    getMeta,
    dispose,
  };
}
