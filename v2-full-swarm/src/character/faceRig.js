/**
 * Leonida v2 — Pass 5 Face, Eyes, Eyelids, Crown-Braided Hair & Earrings Rig Loader
 * Loads offline-sculpted `assets/models/leonida_head_hair.glb`, streams native 4K facial PBR maps
 * (albedo, pore-zone normal, Jimenez sebum roughness, baked cavity AO) + 2K hair maps in parallel,
 * wires Eric Penner Pre-Integrated Skin LUT + Jimenez Dual-Lobe GGX + Hill RNM + Marschner/Kajiya-Kay hair,
 * and drives natural blinks, micro-gaze tracking, and coastal breeze hair/earring sway.
 */

import * as THREE from 'three';

const MODEL_URL = './assets/models/leonida_head_hair.glb';
const FACE_ALBEDO_URL = './assets/textures/face_albedo.png';
const FACE_NORMAL_URL = './assets/textures/face_normal.png';
const FACE_ROUGHNESS_URL = './assets/textures/face_roughness.png';
const FACE_AO_URL = './assets/textures/face_ao.png';
const THICKNESS_TEX_URL = './assets/textures/face_thickness.png';
const HAIR_ALBEDO_URL = './assets/textures/face_hair_albedo.png';
const HAIR_ALPHA_URL = './assets/textures/face_hair_alpha.png';
const HAIR_NORMAL_URL = './assets/textures/face_hair_normal.png';

function loadTextureSafe(texLoader, url, { srgb = false, repeat = false } = {}) {
  return new Promise((resolve) => {
    texLoader.load(
      url,
      (tex) => {
        tex.flipY = false; // Match glTF 2.0 UV convention (v=0 top-left)
        tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
        tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
        tex.channel = 0;
        tex.needsUpdate = true;
        resolve(tex);
      },
      undefined,
      () => resolve(null)
    );
  });
}

/**
 * Load and wire the Leonida v2 head & hair GLB mounted in Head-Pivot Local Coordinates.
 * @param {Object} params
 * @param {import('three/addons/loaders/GLTFLoader.js').GLTFLoader} params.gltfLoader
 * @param {Object} [params.shaderHelpers]
 * @param {Object} [params.config]
 */
export async function loadLeonidaFaceAndHair({ gltfLoader, shaderHelpers = null, config = null } = {}) {
  if (!gltfLoader) {
    throw new Error('loadLeonidaFaceAndHair requires a configured gltfLoader');
  }

  // Load lean GLB + native 4K facial PBR maps + 2K hair maps in parallel (< 2s total)
  const texLoader = new THREE.TextureLoader();
  const [
    gltf,
    faceAlbedo4k,
    faceNormal4k,
    faceRoughness4k,
    faceAo4k,
    thicknessMap,
    hairAlbedo2k,
    hairAlpha2k,
    hairNormal2k,
  ] = await Promise.all([
    gltfLoader.loadAsync(MODEL_URL),
    loadTextureSafe(texLoader, FACE_ALBEDO_URL, { srgb: true, repeat: false }),
    loadTextureSafe(texLoader, FACE_NORMAL_URL, { srgb: false, repeat: false }),
    loadTextureSafe(texLoader, FACE_ROUGHNESS_URL, { srgb: false, repeat: false }),
    loadTextureSafe(texLoader, FACE_AO_URL, { srgb: false, repeat: false }),
    loadTextureSafe(texLoader, THICKNESS_TEX_URL, { srgb: false, repeat: false }),
    loadTextureSafe(texLoader, HAIR_ALBEDO_URL, { srgb: true, repeat: true }),
    loadTextureSafe(texLoader, HAIR_ALPHA_URL, { srgb: false, repeat: true }),
    loadTextureSafe(texLoader, HAIR_NORMAL_URL, { srgb: false, repeat: true }),
  ]);

  const group = new THREE.Group();
  group.name = 'LeonidaFaceAndHairRoot';
  const sceneRoot = gltf.scene || new THREE.Group();
  sceneRoot.name = 'LeonidaHeadGLBScene';
  group.add(sceneRoot);

  // Locate required named rig nodes
  const head = sceneRoot.getObjectByName('HeadMesh') || null;
  const leftEye = sceneRoot.getObjectByName('LeftEye') || null;
  const rightEye = sceneRoot.getObjectByName('RightEye') || null;
  const leftUpperLid = sceneRoot.getObjectByName('LeftUpperLid') || null;
  const rightUpperLid = sceneRoot.getObjectByName('RightUpperLid') || null;
  const hairRoot = sceneRoot.getObjectByName('HairRoot') || null;
  const leftEarring = sceneRoot.getObjectByName('LeftEarring') || null;
  const rightEarring = sceneRoot.getObjectByName('RightEarring') || null;

  // Optional animated hair strand clusters inside HairRoot
  const hairStrandsLeft = sceneRoot.getObjectByName('HairStrandsLeft') || null;
  const hairStrandsRight = sceneRoot.getObjectByName('HairStrandsRight') || null;
  const hairStrandsBack = sceneRoot.getObjectByName('HairStrandsBack') || null;

  // Upgraded shared cornea clearcoat dome material (razor-sharp pinpoint catchlight, ZERO milky disc!)
  const corneaMat = new THREE.MeshPhysicalMaterial({
    name: 'LeonidaCorneaPhysical',
    color: new THREE.Color(0x000000),
    roughness: 0.015,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.015,
    ior: 1.376,
    reflectivity: 0.14,
    transparent: true,
    opacity: 0.025,
    depthWrite: false,
    envMapIntensity: 0.28,
  });

  const lidSkinMeshes = [];

  const meshes = [];
  const originalMaterials = new Map();
  const meshCategories = new Map(); // mesh -> 'skin' | 'hair' | 'eye' | 'cornea' | 'gold' | 'lash'
  const materials = {
    skin: null,
    eyelid: null,
    eye: null,
    cornea: corneaMat,
    hairSolid: null,
    hairStrands: null,
    lashes: null,
    gold: null,
  };

  // Traverse and configure shadows, PBR upgrades, and GLSL lookdev shaders
  sceneRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    meshes.push(obj);

    const meshName = obj.name || '';
    const matName = obj.material?.name || '';

    // 1. Cornea transparent catchlight dome
    if (meshName.includes('Cornea') || matName === 'LeonidaCornea') {
      obj.material = corneaMat;
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.renderOrder = 4;
      obj.userData.ignoreGTAO = true;
      originalMaterials.set(obj, corneaMat);
      meshCategories.set(obj, 'cornea');
      return;
    }

    // 2. Head + Ears hero skin mesh (4K PBR + Cavity AO + Penner LUT + Jimenez Dual-Lobe + Hill RNM!)
    // Preserves 1:1 locked NECK_SEAM shader invariant with @body-wardrobe!
    if (meshName === 'HeadMesh' || matName === 'LeonidaFaceSkin') {
      let mat = obj.material;
      if (shaderHelpers?.upgradeToPhysical) {
        mat = shaderHelpers.upgradeToPhysical(mat, {
          clearcoat: 0.03,
          clearcoatRoughness: 0.48,
          envMapIntensity: 0.78,
        });
      }
      if (faceAlbedo4k) mat.map = faceAlbedo4k;
      if (faceNormal4k) {
        mat.normalMap = faceNormal4k;
        mat.normalScale = new THREE.Vector2(0.84, 0.84);
      }
      if (faceRoughness4k) {
        mat.roughnessMap = faceRoughness4k;
        mat.roughness = 1.0;
        mat.metalness = 0.0;
        mat.metalnessMap = null;
      }
      if (faceAo4k) {
        mat.aoMap = faceAo4k;
        mat.aoMapIntensity = 0.65;
      }
      if (shaderHelpers?.applySkinSSS) {
        shaderHelpers.applySkinSSS(mat, {
          isFace: true,
          thicknessMap,
          sssStrength: 0.44,
          wrap: 0.38,
          curvature: 0.42,
          microRepeat: 28.0,
          microStrength: 0.24,
          lobe2Strength: 0.07,
        });
      }
      mat.needsUpdate = true;
      obj.material = mat;
      obj.castShadow = true;
      obj.receiveShadow = true;
      materials.skin = mat;
      originalMaterials.set(obj, mat);
      meshCategories.set(obj, 'skin');
      return;
    }

    // 3. Upper animated blinking eyelids (hidden cleanly at rest blink=0 so ZERO corner sliver!)
    if (meshName.includes('LidSkin') || matName === 'LeonidaEyelidSkin') {
      let mat = obj.material;
      if (shaderHelpers?.upgradeToPhysical) {
        mat = shaderHelpers.upgradeToPhysical(mat, {
          roughness: 0.66,
          clearcoat: 0.02,
          clearcoatRoughness: 0.56,
          envMapIntensity: 0.76,
        });
      }
      if (shaderHelpers?.applySkinSSS) {
        shaderHelpers.applySkinSSS(mat, {
          isFace: true,
          thicknessMap: null,
          sssStrength: 0.36,
          wrap: 0.36,
          lobe2Strength: 0.04,
        });
      }
      obj.material = mat;
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.visible = false; // Hidden when eyes are open; revealed smoothly during blinks!
      lidSkinMeshes.push(obj);
      materials.eyelid = mat;
      originalMaterials.set(obj, mat);
      meshCategories.set(obj, 'lidSkin');
      return;
    }

    // 4. Curved 3D upper eyelashes (rich dark matte espresso!)
    if (meshName.includes('Lashes') || matName === 'LeonidaEyelashes') {
      obj.material.color = new THREE.Color(0x160f0c);
      obj.material.side = THREE.DoubleSide;
      obj.material.roughness = 0.72;
      obj.material.envMapIntensity = 0.30;
      obj.castShadow = true;
      obj.receiveShadow = false;
      materials.lashes = obj.material;
      originalMaterials.set(obj, obj.material);
      meshCategories.set(obj, 'lash');
      return;
    }

    // 5. Inner eyeballs (deep dark chestnut-espresso iris + crisp non-washed-out reflection!)
    if (meshName.includes('EyeInner') || matName === 'LeonidaEyeScleraIris') {
      let mat = obj.material;
      if (shaderHelpers?.upgradeToPhysical) {
        mat = shaderHelpers.upgradeToPhysical(mat, {
          roughness: 0.22,
          metalness: 0.0,
          clearcoat: 0.18,
          clearcoatRoughness: 0.03,
          envMapIntensity: 0.26,
        });
      } else {
        mat.roughness = 0.22;
        mat.metalness = 0.0;
        mat.envMapIntensity = 0.26;
      }
      obj.material = mat;
      obj.castShadow = false;
      obj.receiveShadow = true;
      materials.eye = mat;
      originalMaterials.set(obj, mat);
      meshCategories.set(obj, 'eye');
      return;
    }

    // 6. Hair scalp cap, 3-strand crown braids, and wavy ribbon strands (2K maps + Marschner/Kajiya-Kay Dual-Lobe!)
    if (
      meshName.includes('Hair') ||
      matName === 'LeonidaHairSolid' ||
      matName === 'LeonidaHairStrands'
    ) {
      const isCard = matName === 'LeonidaHairStrands' || meshName.includes('Strands') || meshName.includes('Wisps');
      const isBraid = meshName.includes('Braid');
      // Clone shared solid material for braids cleanly (resetting onBeforeCompile/userData flags so both compile tailored Marschner/KK uniforms!)
      let mat = obj.material;
      if (isBraid) {
        mat = obj.material.clone();
        mat.name = 'LeonidaHairBraids';
        mat.userData = {};
        mat.onBeforeCompile = THREE.Material.prototype.onBeforeCompile;
      }
      obj.material = mat;

      if (hairAlbedo2k) mat.map = hairAlbedo2k;
      if (hairNormal2k) {
        mat.normalMap = hairNormal2k;
        mat.normalScale = new THREE.Vector2(isCard ? 1.05 : 0.96, isCard ? 1.05 : 0.96);
      }

      mat.side = isCard ? THREE.DoubleSide : THREE.FrontSide;
      // Rich deep dark espresso IBL balance (prevents dusty ash-grey wash on crown & cascading back hair!)
      mat.envMapIntensity = isCard ? 0.26 : (isBraid ? 0.24 : 0.22);
      if (isCard) {
        if (hairAlpha2k) mat.alphaMap = hairAlpha2k;
        mat.roughness = 0.58;
        mat.alphaTest = 0.28;
        mat.transparent = false;
        mat.depthWrite = true;
        if ('alphaToCoverage' in mat) {
          mat.alphaToCoverage = true;
        }
        materials.hairStrands = mat;
      } else {
        mat.roughness = isBraid ? 0.58 : 0.62;
        materials.hairSolid = mat;
      }
      if (shaderHelpers?.applyHairAniso) {
        shaderHelpers.applyHairAniso(mat, {
          primaryPower: isCard ? 96.0 : 84.0,
          secondaryPower: 28.0,
          primaryStrength: isCard ? 0.09 : (isBraid ? 0.08 : 0.07),
          secondaryStrength: isCard ? 0.13 : (isBraid ? 0.11 : 0.10),
          rimBacklightStrength: isCard ? 0.07 : (isBraid ? 0.05 : 0.04),
          primaryColor: new THREE.Color(isCard ? 0xcab09c : 0xbaa08c),
          secondaryColor: new THREE.Color(isCard ? 0x5c2f19 : 0x4b2513),
          rimColor: new THREE.Color(0x4a2414),
        });
      }
      mat.needsUpdate = true;
      obj.castShadow = true;
      obj.receiveShadow = true;
      originalMaterials.set(obj, mat);
      meshCategories.set(obj, 'hair');
      return;
    }

    // 7. Pierced 18k Gold Hoop Earrings
    if (meshName.includes('Earring') || matName === 'LeonidaGold18k') {
      obj.material.metalness = 1.0;
      obj.material.roughness = 0.14;
      obj.material.envMapIntensity = 1.45;
      obj.castShadow = true;
      obj.receiveShadow = true;
      materials.gold = obj.material;
      originalMaterials.set(obj, obj.material);
      meshCategories.set(obj, 'gold');
      return;
    }

    // Default fallback
    obj.castShadow = true;
    obj.receiveShadow = true;
    originalMaterials.set(obj, obj.material);
    meshCategories.set(obj, 'skin');
  });

  // Fallback local lookdev view-mode materials if caller omits modeMaterials
  let fallbackModeMats = null;
  function getModeMaterials(modeMaterials) {
    if (modeMaterials) return modeMaterials;
    if (!fallbackModeMats) {
      fallbackModeMats = shaderHelpers?.createViewModeMaterials
        ? shaderHelpers.createViewModeMaterials()
        : {
            clay: new THREE.MeshStandardMaterial({ color: 0xcbc4ba, roughness: 0.62, metalness: 0.04 }),
            clayDark: new THREE.MeshStandardMaterial({ color: 0xa69d92, roughness: 0.68, metalness: 0.04, side: THREE.DoubleSide }),
            wireframe: new THREE.MeshBasicMaterial({ color: 0x52e5ff, wireframe: true }),
            wireframeAccent: new THREE.MeshBasicMaterial({ color: 0xff72b8, wireframe: true }),
          };
    }
    return fallbackModeMats;
  }

  function setViewMode(mode, modeMaterials = null) {
    const mats = getModeMaterials(modeMaterials);
    const isClay = mode === 'CLAY';
    const isWire = mode === 'WIREFRAME';
    const isSss = mode === 'SSS_INSPECTOR';

    if (shaderHelpers?.setSssDebugMode) {
      shaderHelpers.setSssDebugMode(isSss);
    }

    for (const mesh of meshes) {
      const cat = meshCategories.get(mesh) || 'skin';
      if (cat === 'lidSkin') {
        mesh.material = isClay ? mats.clay : isWire ? mats.wireframe : (originalMaterials.get(mesh) || mesh.material);
        mesh.visible = blinkPhase >= 0;
        continue;
      }
      if (isClay) {
        if (cat === 'cornea') {
          mesh.visible = false;
        } else if (cat === 'hair' || cat === 'lash') {
          mesh.visible = true;
          mesh.material = mats.clayDark || mats.clay;
        } else {
          mesh.visible = true;
          mesh.material = mats.clay;
        }
      } else if (isWire) {
        if (cat === 'cornea') {
          mesh.visible = false;
        } else if (cat === 'hair' || cat === 'gold' || cat === 'lash') {
          mesh.visible = true;
          mesh.material = mats.wireframeAccent || mats.wireframe;
        } else {
          mesh.visible = true;
          mesh.material = mats.wireframe;
        }
      } else {
        mesh.visible = true;
        const orig = originalMaterials.get(mesh);
        if (orig) mesh.material = orig;
      }
    }
  }

  // --- Live Facial Animation State (Blinks, Clamped Micro-Gaze, Coastal Breeze Sway) ---
  let nextBlinkAt = 2.8;
  let blinkPhase = -1.0; // <0 inactive; [0, blinkDuration] active
  let blinkDuration = 0.20;
  let doubleBlinkQueued = false;
  let blinkSeed = 17;

  function nextPseudoRand() {
    blinkSeed = (blinkSeed * 16807) % 2147483647;
    return (blinkSeed - 1) / 2147483646;
  }

  const smoothGaze = { yaw: 0.0, pitch: 0.0 };
  const tmpInvMat = new THREE.Matrix4();
  const tmpLocalTarget = new THREE.Vector3();
  const defaultLook = config?.eyeLookTargetDefault
    ? new THREE.Vector3(...config.eyeLookTargetDefault)
    : new THREE.Vector3(0.0, 1.56, 2.5);

  function update(elapsedSec = 0, deltaSec = 0.016, cameraWorldPos = null) {
    const dt = Math.min(Math.max(deltaSec || 0.016, 0.001), 0.1);

    // 1. Natural Organic Eye Blinking (every 3.5–5.0s, occasional natural double-blink)
    if (blinkPhase < 0 && elapsedSec >= nextBlinkAt) {
      blinkPhase = 0.0;
      blinkDuration = 0.18 + nextPseudoRand() * 0.05;
      if (!doubleBlinkQueued && nextPseudoRand() < 0.16) {
        doubleBlinkQueued = true;
      }
    }

    let blinkAmount = 0.0;
    if (blinkPhase >= 0) {
      blinkPhase += dt;
      const t = blinkPhase / blinkDuration;
      if (t >= 1.0) {
        blinkPhase = -1.0;
        if (doubleBlinkQueued) {
          doubleBlinkQueued = false;
          nextBlinkAt = elapsedSec + 0.16;
        } else {
          nextBlinkAt = elapsedSec + 3.5 + nextPseudoRand() * 1.5;
        }
      } else {
        // Asymmetric human blink envelope: fast smooth close (0..0.38), gentle open (0.38..1.0)
        if (t < 0.38) {
          const u = t / 0.38;
          blinkAmount = u * u * (3.0 - 2.0 * u);
        } else {
          const u = (t - 0.38) / 0.62;
          blinkAmount = 1.0 - (u * u * (3.0 - 2.0 * u));
        }
      }
    }

    // Subtle natural upper-lid blink motion (lidSkinMeshes hidden at rest -> ZERO outer-corner sliver!)
    const lidRotX = blinkAmount * 0.64;
    const isBlinking = blinkAmount > 0.008;
    for (const lidMesh of lidSkinMeshes) {
      lidMesh.visible = isBlinking;
    }
    if (leftUpperLid) leftUpperLid.rotation.x = lidRotX;
    if (rightUpperLid) rightUpperLid.rotation.x = lidRotX;

    // 2. Clamped Smooth Micro-Gaze Eye Tracking toward cameraWorldPos
    if (leftEye || rightEye) {
      const targetWorld = cameraWorldPos && cameraWorldPos.isVector3 ? cameraWorldPos : defaultLook;
      group.updateWorldMatrix(true, false);
      tmpInvMat.copy(group.matrixWorld).invert();
      tmpLocalTarget.copy(targetWorld).applyMatrix4(tmpInvMat);

      // Compute relative vector from eye center height (0, 0.091, 0.0752)
      const dx = tmpLocalTarget.x;
      const dy = tmpLocalTarget.y - 0.091;
      const dz = Math.max(tmpLocalTarget.z - 0.0752, 0.18);

      // Only actively track camera when in front hemisphere; otherwise relax gracefully forward
      const inFront = tmpLocalTarget.z > 0.12;
      let targetYaw = inFront ? Math.atan2(dx, dz) * 0.62 : 0.0;
      let targetPitch = inFront ? -Math.atan2(dy, Math.hypot(dx, dz)) * 0.52 : 0.0;

      // Subtle living micro-saccade drift
      targetYaw += Math.sin(elapsedSec * 0.85) * 0.014 + Math.sin(elapsedSec * 2.1) * 0.006;
      targetPitch += Math.cos(elapsedSec * 0.63) * 0.009;

      // Clamp to realistic human eye socket comfort range
      targetYaw = THREE.MathUtils.clamp(targetYaw, -0.24, 0.24);
      targetPitch = THREE.MathUtils.clamp(targetPitch, -0.15, 0.14);

      const lerpAlpha = 1.0 - Math.exp(-dt * 6.5);
      smoothGaze.yaw += (targetYaw - smoothGaze.yaw) * lerpAlpha;
      smoothGaze.pitch += (targetPitch - smoothGaze.pitch) * lerpAlpha;

      // Slight natural vergence when camera is close
      const vergence = inFront ? THREE.MathUtils.clamp(0.018 / Math.max(dz, 0.35), 0.0, 0.045) : 0.0;
      if (leftEye) {
        leftEye.rotation.y = smoothGaze.yaw - vergence;
        leftEye.rotation.x = smoothGaze.pitch;
      }
      if (rightEye) {
        rightEye.rotation.y = smoothGaze.yaw + vergence;
        rightEye.rotation.x = smoothGaze.pitch;
      }
    }

    // 3. Gentle Coastal Breeze Sway on Cascading Hair Strands & Gold Hoop Earrings
    const breeze = Math.sin(elapsedSec * 1.35) * 0.65 + Math.sin(elapsedSec * 2.45 + 0.8) * 0.35;
    if (hairStrandsLeft) {
      hairStrandsLeft.rotation.z = breeze * 0.022 + 0.006;
      hairStrandsLeft.rotation.x = Math.sin(elapsedSec * 1.7 + 0.4) * 0.014;
    }
    if (hairStrandsRight) {
      hairStrandsRight.rotation.z = breeze * 0.020 - 0.006;
      hairStrandsRight.rotation.x = Math.sin(elapsedSec * 1.65 + 1.3) * 0.014;
    }
    if (hairStrandsBack) {
      hairStrandsBack.rotation.x = breeze * 0.018 + 0.008;
      hairStrandsBack.rotation.z = Math.sin(elapsedSec * 1.15 + 2.0) * 0.016;
    }

    // Subtle pendulum glints on pierced 18k gold hoops
    if (leftEarring) {
      leftEarring.rotation.z = Math.sin(elapsedSec * 1.6 + 0.2) * 0.038;
      leftEarring.rotation.x = Math.cos(elapsedSec * 1.25 + 0.7) * 0.024;
    }
    if (rightEarring) {
      rightEarring.rotation.z = Math.sin(elapsedSec * 1.6 + 0.9) * 0.038;
      rightEarring.rotation.x = Math.cos(elapsedSec * 1.25 + 1.5) * 0.024;
    }
  }

  return {
    group,
    joints: {
      head,
      leftEye,
      rightEye,
      leftUpperLid,
      rightUpperLid,
      hairRoot,
      leftEarring,
      rightEarring,
    },
    meshes,
    materials,
    update,
    setViewMode,
  };
}

export default loadLeonidaFaceAndHair;
