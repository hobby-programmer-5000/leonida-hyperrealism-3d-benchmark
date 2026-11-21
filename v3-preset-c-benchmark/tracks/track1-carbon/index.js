/**
 * Leonida V3 — Track 1: One-Shot Carbon (`tracks/track1-carbon/index.js`)
 * Paradigm: Zero-Shot Single Master Prompt Frontier Engineering (Gemini 4 Carbon High)
 * Technique: 100% Watertight Anatomical Mesh + Sculpted 3D Braids/Wardrobe + 2K Multi-View PBR
 *            + Real-Time glTF Morph Targets (Blink_Both, Breath_Chest) & GPU Vertex Hair Sway
 *
 * Strictly grounded in V3_SPEC_CONTRACT.md & REFERENCES_V3.md:
 *  - Penner & Borshukov (2011/2018) + Jimenez et al. (2015) Skin SSS
 *  - Marschner (2003) + Chiang et al. (2016) Dual-Lobe Anisotropic Hair (R + TRT + TT)
 *  - Barré-Brisebois & Hill (2012) Reoriented Normal Mapping (RNM)
 *  - Heitz et al. (2016) Smith Multiple-Scattering GGX
 *  - Conty Estevez & Kulla (2017) D_Charlie Microfiber Cloth Sheen
 */

const GLB_FILENAME = 'leonida_v3_carbon.glb';
const ASSET_CACHE_VER = '4';

// Single-return HLSL/ANGLE D3D11 safe replacement for v3ComputeTangentFrame (eliminates warning X4000!)
const HLSL_SAFE_TANGENT_FN = /* glsl */ `mat3 v3ComputeTangentFrame( vec3 eyePos, vec3 surfNorm, vec2 uvCoord ) {
  vec3 q0 = dFdx( eyePos );
  vec3 q1 = dFdy( eyePos );
  vec2 st0 = dFdx( uvCoord );
  vec2 st1 = dFdy( uvCoord );
  vec3 N = normalize( surfNorm );
  vec3 q1perp = cross( q1, N );
  vec3 q0perp = cross( N, q0 );
  vec3 T = q1perp * st0.x + q0perp * st1.x;
  vec3 B = q1perp * st0.y + q0perp * st1.y;
  float det = max( dot( T, T ), dot( B, B ) );
  vec3 upAxis = abs( N.y ) < 0.92 ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 );
  vec3 Tfb = normalize( cross( upAxis, N ) );
  vec3 Bfb = cross( N, Tfb );
  float invScale = inversesqrt( max( det, 1e-10 ) );
  vec3 Tfin = det < 1e-10 ? Tfb : ( T * invScale );
  vec3 Bfin = det < 1e-10 ? Bfb : ( B * invScale );
  return mat3( Tfin, Bfin, N );
}`;

/**
 * Evaluates a natural human eyelid blink curve (fast 85ms closure, smooth 155ms reopen)
 * scheduled so t in [0..2.25s] is 100% wide-open for deterministic static 6-view QA captures,
 * followed by organic periodic blinks (~4.1s period + occasional double-blink).
 */
function evaluateNaturalBlink(elapsed) {
  if (elapsed < 7.2) return 0.0;
  const cycle = 4.4;
  const local = (elapsed - 7.2) % cycle;
  const cycleIdx = Math.floor((elapsed - 7.2) / cycle);

  const singlePulse = (t) => {
    if (t < 0.0 || t > 0.24) return 0.0;
    if (t < 0.085) {
      const u = t / 0.085;
      return u * u * (3.0 - 2.0 * u);
    }
    const u = (t - 0.085) / 0.155;
    const inv = 1.0 - Math.min(1.0, Math.max(0.0, u));
    return inv * inv * (3.0 - 2.0 * inv);
  };

  let w = singlePulse(local);
  if (cycleIdx % 3 === 2) {
    w = Math.max(w, singlePulse(local - 0.34) * 0.92);
  }
  return w;
}

/**
 * Applies ANGLE/D3D11 zero-warning HLSL sanitization + optional GPU vertex hair breeze sway
 * onto enhanced V3 materials without mutating shared files outside `tracks/track1-carbon/`.
 */
function finalizeTrack1MaterialShader(mat, isSwayHair, hairUniforms) {
  if (!mat || mat.userData?.t1ShaderFinalized) return;
  const roleTag = mat.userData?.v3Enhanced || 'std';
  const prevOBC = mat.onBeforeCompile;
  const cacheSuffix = isSwayHair ? 'sway' : 'clean';

  mat.customProgramCacheKey = () => `leonida_v3_t1_${roleTag}_${cacheSuffix}_v4`;
  mat.onBeforeCompile = (shader, glRenderer) => {
    if (typeof prevOBC === 'function') {
      prevOBC(shader, glRenderer);
    }

    // Sanitize multi-return v3ComputeTangentFrame -> single-return (0 D3D11 X4000 warnings!)
    const tfRegex = /mat3\s+v3ComputeTangentFrame\s*\([^)]*\)\s*\{[\s\S]*?return\s+mat3\(\s*T\s*\*\s*invScale,\s*B\s*\*\s*invScale,\s*N\s*\);\s*\}/;
    if (tfRegex.test(shader.fragmentShader)) {
      shader.fragmentShader = shader.fragmentShader.replace(tfRegex, HLSL_SAFE_TANGENT_FN);
    }

    if (isSwayHair && !shader.vertexShader.includes('uT1HairTime')) {
      shader.uniforms.uT1HairTime = hairUniforms.uT1HairTime;
      shader.uniforms.uT1HairAmp = hairUniforms.uT1HairAmp;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
uniform float uT1HairTime;
uniform float uT1HairAmp;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
float t1SwayMask = clamp( ( 1.49 - position.y ) / 0.30, 0.0, 1.0 );
t1SwayMask = t1SwayMask * t1SwayMask;
float t1WaveA = sin( uT1HairTime * 1.65 + position.y * 14.0 + position.x * 9.0 );
float t1WaveB = cos( uT1HairTime * 1.15 + position.y * 21.0 - position.x * 7.0 );
transformed.x += t1SwayMask * uT1HairAmp * ( 0.0028 * t1WaveA );
transformed.z += t1SwayMask * uT1HairAmp * ( 0.0020 * t1WaveB - 0.0006 );`
        );
    }
  };

  mat.userData.t1ShaderFinalized = true;
  mat.needsUpdate = true;
}

/**
 * @param {object} ctx - { THREE, GLTFLoader, renderer, sharedShaders, baseUrl, maxAnisotropy }
 */
export async function createTrack(ctx) {
  const { THREE, GLTFLoader, sharedShaders, baseUrl } = ctx;
  const loader = new GLTFLoader();
  const glbUrl = `${baseUrl}/${GLB_FILENAME}?v=${ASSET_CACHE_VER}`;

  const gltf = await new Promise((resolve, reject) => {
    loader.load(glbUrl, resolve, undefined, reject);
  });

  const group = new THREE.Group();
  group.name = 'Track1_Carbon_LeonidaV3';
  const modelRoot = gltf.scene || gltf.scenes?.[0];
  if (!modelRoot) {
    throw new Error('leonida_v3_carbon.glb contained no root scene');
  }
  group.add(modelRoot);

  // Verify exact Y = [0.000 .. 1.680]m grounding in Three.js Y-Up coordinates
  group.updateMatrixWorld(true);
  const bbox = new THREE.Box3().setFromObject(modelRoot);
  const rawHeight = bbox.max.y - bbox.min.y;
  if (rawHeight > 0.1 && (Math.abs(rawHeight - 1.68) > 0.006 || Math.abs(bbox.min.y) > 0.004)) {
    const s = 1.68 / rawHeight;
    modelRoot.scale.multiplyScalar(s);
    modelRoot.updateMatrixWorld(true);
    const b2 = new THREE.Box3().setFromObject(modelRoot);
    modelRoot.position.y -= b2.min.y;
    modelRoot.updateMatrixWorld(true);
  }

  // Isolate shared material instances & disambiguate metallic hardware mesh names BEFORE enhanceCharacter()
  // so every silver mesh (`Eyelets`, `Buckle`, `Hardware`, `Watch`) classifies cleanly as `metal` with zero double-wrap!
  group.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    if (/Silver_BootEyelets/i.test(obj.name)) obj.name = 'T1_Silver_Eyelets';
    else if (/Silver_BeltBuckle/i.test(obj.name)) obj.name = 'T1_Silver_Buckle';
    else if (/Silver_JacketHardware/i.test(obj.name)) obj.name = 'T1_Silver_Hardware';

    obj.material = Array.isArray(obj.material)
      ? obj.material.map((m) => (m ? m.clone() : m))
      : obj.material.clone();

    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (let i = 0; i < mats.length; i++) {
      const m = mats[i];
      if (!m) continue;
      const nm = `${m.name || ''} ${obj.name || ''}`;
      if (/Eyelash/i.test(nm)) {
        m.transparent = false;
        m.alphaTest = 0.54;
        m.alphaToCoverage = true;
        m.depthWrite = true;
        m.side = THREE.DoubleSide;
      } else if (/T1_Hair_WavyLocks/i.test(nm)) {
        m.transparent = false;
        m.alphaTest = 0.25;
        m.alphaToCoverage = true;
        m.depthWrite = true;
        m.side = THREE.DoubleSide;
      }
    }
  });

  // Apply V3 Shared Academic Shaders (Penner/Jimenez SSS, Marschner/Chiang Hair, Hill RNM, Heitz GGX, Charlie Sheen)
  if (sharedShaders && typeof sharedShaders.enhanceCharacter === 'function') {
    sharedShaders.enhanceCharacter(group);
  }

  const blinkTargets = [];
  const breathTargets = [];
  const eyePivots = [];
  const hairUniforms = {
    uT1HairTime: { value: 0.0 },
    uT1HairAmp: { value: 1.0 },
  };

  let meshCount = 0;
  let triCount = 0;

  group.traverse((obj) => {
    if (obj.name === 'T1_Eye_L' || obj.name === 'T1_Eye_R') {
      eyePivots.push({
        node: obj,
        baseQuat: obj.quaternion.clone(),
      });
    }

    if (!obj.isMesh) return;
    meshCount++;
    const geom = obj.geometry;
    if (geom) {
      triCount += geom.index ? Math.floor(geom.index.count / 3) : Math.floor((geom.attributes?.position?.count || 0) / 3);
    }

    const isCornea = /cornea/i.test(obj.name) || /cornea/i.test(obj.material?.name || '');
    if (isCornea) {
      obj.userData.noGTAO = true;
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 4;
    }

    const isSwayHair = /T1_Hair_WavyLocks/i.test(obj.name);
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (let i = 0; i < mats.length; i++) {
      const m = mats[i];
      if (!m) continue;

      if (/T1_Skin_FaceBody/i.test(m.name || '') && m.normalScale) {
        m.normalScale.set(0.14, 0.14);
      }
      // Broaden directional-light wet corneal specular lobe (~0.085) so crisp catchlights gleam on both eyes!
      if (/T1_Cornea_WetLens/i.test(m.name || '')) {
        m.opacity = 0.02;
        m.envMapIntensity = 0.15;
        m.roughness = 0.085;
        m.clearcoat = 1.0;
        m.clearcoatRoughness = 0.085;
        m.specularIntensity = 1.0;
      } else if (/T1_Eyes_IrisSclera/i.test(m.name || '')) {
        m.envMapIntensity = 0.30;
        m.roughness = 0.09;
        m.clearcoat = 1.0;
        m.clearcoatRoughness = 0.085;
        m.specularIntensity = 1.0;
      }

      finalizeTrack1MaterialShader(m, isSwayHair, hairUniforms);
    }

    // Bind glTF Morph Targets (`Blink_Both`, `Breath_Chest`)
    const dict = obj.morphTargetDictionary;
    const infl = obj.morphTargetInfluences;
    if (dict && Array.isArray(infl)) {
      if (typeof dict.Blink_Both === 'number') {
        blinkTargets.push({ influences: infl, index: dict.Blink_Both });
      }
      if (typeof dict.Breath_Chest === 'number') {
        breathTargets.push({ influences: infl, index: dict.Breath_Chest });
      }
    }
  });

  const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
  const _deltaQ = new THREE.Quaternion();
  let currentLookdev = 'CREAM_STUDIO';

  function update(_dt, elapsed = 0.0, state = {}) {
    const t = Number(elapsed) || 0.0;
    hairUniforms.uT1HairTime.value = t;
    hairUniforms.uT1HairAmp.value = state?.deterministic && t === 0.0 ? 0.0 : 1.0;

    // 1. Organic ribcage & clavicle breathing (~0.26 Hz smooth inhalation)
    const breathPhase = 0.5 - 0.5 * Math.cos(t * 1.62);
    const breathWeight = (state?.deterministic && t === 0.0) ? 0.12 : (0.10 + 0.68 * breathPhase);
    for (let i = 0; i < breathTargets.length; i++) {
      const bt = breathTargets[i];
      bt.influences[bt.index] = breathWeight;
    }

    // 2. Natural periodic eyelid blinks (100% open during [0..2.25s] initial audit window)
    const blinkWeight = evaluateNaturalBlink(t);
    for (let i = 0; i < blinkTargets.length; i++) {
      const bl = blinkTargets[i];
      bl.influences[bl.index] = blinkWeight;
    }

    // 3. Subtle conjugate eye-gaze micro-fixations (smoothly zeroed at t = 0)
    const gazeRamp = Math.min(1.0, Math.max(0.0, (t - 0.5) * 0.6));
    const yaw = gazeRamp * (Math.sin(t * 0.73) * 0.020 + Math.sin(t * 1.91) * 0.008);
    const pitch = gazeRamp * (Math.cos(t * 0.57) * 0.011);
    _euler.set(pitch, yaw, 0.0);
    _deltaQ.setFromEuler(_euler);
    for (let i = 0; i < eyePivots.length; i++) {
      const ep = eyePivots[i];
      ep.node.quaternion.copy(ep.baseQuat).multiply(_deltaQ);
    }

    // 4. Ultra-subtle organic posture micro-sway around grounded boot soles (Y = 0)
    const swayRamp = (state?.deterministic && t === 0.0) ? 0.0 : Math.min(1.0, t * 0.5);
    modelRoot.rotation.y = swayRamp * Math.sin(t * 0.62) * 0.0055;
    modelRoot.rotation.z = swayRamp * Math.cos(t * 0.48) * 0.0022;
  }

  function setLookdevMode(mode) {
    currentLookdev = String(mode || 'CREAM_STUDIO');
    if (currentLookdev !== 'CLAY' && currentLookdev !== 'WIREFRAME') {
      group.traverse((obj) => {
        if (!obj.isMesh || !obj.material) return;
        const isSwayHair = /T1_Hair_WavyLocks/i.test(obj.name);
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => finalizeTrack1MaterialShader(m, isSwayHair, hairUniforms));
      });
    }
  }

  function getMeta() {
    return {
      id: 'track1',
      name: 'Track 1: One-Shot Carbon',
      shortLabel: 'T1 · Carbon',
      paradigm: 'One-Shot Frontier',
      model: 'Gemini 4 Carbon (High)',
      technique: 'Watertight MPFB2+BMesh Sculpt · 2K Tri-View Voronoi PBR · Morph Blink/Breath + GPU Hair Sway',
      glbPath: `tracks/track1-carbon/${GLB_FILENAME}`,
      notes: `${meshCount} meshes, ${triCount.toLocaleString()} tris. Zero neck grafting, 3D woven twin French braids, dual-shell wet-cornea eyes, stitched 180° denim pockets & pebbled burgundy biker jacket.`,
    };
  }

  function dispose() {
    // Textures & geometries inside `group` are disposed cleanly by arena.js `disposeObjectTree`
  }

  update(0.0, 0.0, { deterministic: true });

  return {
    group,
    update,
    setLookdevMode,
    getMeta,
    dispose,
  };
}
