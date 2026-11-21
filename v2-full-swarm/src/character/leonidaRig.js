/**
 * Leonida v2 — Unified Character Rig (Pass 5 — 4K Multi-Scale PBR + Penner LUT +
 * Jimenez Dual-Lobe Skin + Hill/Barré-Brisebois RNM + Estevez-Kulla Charlie Sheen + Cavity AO)
 *
 * Loads lean `./assets/models/leonida_body.glb` alongside external 4K hero denim/leather maps,
 * 2K baked cavity AO maps, 256×256 Penner Pre-Integrated Skin LUT, and 512×512 seamless RNM
 * micro-detail normal maps, pairs seamlessly with `./faceRig.js` at exact `NECK_SEAM (Y=1.4650)`
 * & `headPivot = (0, 1.485, -0.006)`, drives alive idle motion, 5 view modes, and custom `.glb` head swapper.
 */

import * as THREE from 'three';
import { ANATOMY_CONFIG, VIEW_MODES } from '../config.js';
import {
  shaderHelpers,
  applySkinSSS,
  applyMicroDetailRNM,
  setSssDebugMode,
  upgradeToPhysical,
  createViewModeMaterials,
} from '../shaders/sssAndMaterials.js';
import { loadLeonidaFaceAndHair } from './faceRig.js';

const BODY_MODEL_URL = './assets/models/leonida_body.glb';

const TEX_URLS = {
  bodyThickness: './assets/textures/body_skin_thickness.png',
  skinSssLut: './assets/textures/body_skin_sss_lut.png',
  microSkinNormal: './assets/textures/body_micro_skin_normal.png',
  microLeatherNormal: './assets/textures/body_micro_leather_normal.png',
  microClothNormal: './assets/textures/body_micro_cloth_normal.png',
  denimAlbedo4k: './assets/textures/wardrobe_denim_albedo.png',
  denimNormal4k: './assets/textures/wardrobe_denim_normal.png',
  denimAo: './assets/textures/wardrobe_denim_ao.png',
  leatherAlbedo4k: './assets/textures/wardrobe_leather_albedo.png',
  leatherNormal4k: './assets/textures/wardrobe_leather_normal.png',
  leatherAo: './assets/textures/wardrobe_leather_ao.png',
  tankAo: './assets/textures/wardrobe_tank_ao.png',
  bootsAo: './assets/textures/wardrobe_boots_ao.png',
};

const SKIN_MATCH_COLOR = new THREE.Color(0xc48760);

function loadOptionalTexture(url, { srgb = false, clamp = false, mipmaps = true, repeat = 1.0 } = {}) {
  const loader = new THREE.TextureLoader();
  return new Promise((resolve) => {
    loader.load(
      url,
      (tex) => {
        tex.flipY = false; // Match glTF 2.0 UV convention (v=0 top-left)
        tex.channel = 0;
        tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        tex.wrapS = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
        tex.wrapT = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
        if (!mipmaps) {
          tex.minFilter = THREE.LinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.generateMipmaps = false;
        }
        if (repeat !== 1.0) {
          tex.repeat.set(repeat, repeat);
        }
        tex.needsUpdate = true;
        resolve(tex);
      },
      undefined,
      () => resolve(null)
    );
  });
}

function cloneRepeatTexture(srcTex, repeatX, repeatY = repeatX) {
  if (!srcTex) return null;
  const clone = srcTex.clone();
  clone.flipY = false;
  clone.colorSpace = srcTex.colorSpace;
  clone.wrapS = THREE.RepeatWrapping;
  clone.wrapT = THREE.RepeatWrapping;
  clone.repeat.set(repeatX, repeatY);
  clone.needsUpdate = true;
  return clone;
}

function countGeometryStats(rootObj) {
  let triangles = 0;
  let vertices = 0;
  let meshes = 0;
  if (!rootObj) return { triangles, vertices, meshes };

  rootObj.traverse((obj) => {
    if (!obj.isMesh || !obj.visible || !obj.geometry) return;
    let p = obj.parent;
    while (p) {
      if (p.visible === false) return;
      p = p.parent;
    }
    const pos = obj.geometry.attributes?.position;
    if (!pos) return;
    meshes += 1;
    vertices += pos.count;
    if (obj.geometry.index) {
      triangles += Math.floor(obj.geometry.index.count / 3);
    } else {
      triangles += Math.floor(pos.count / 3);
    }
  });
  return { triangles, vertices, meshes };
}

/**
 * Create and assemble the complete Leonida v2 1.68m character rig.
 *
 * @param {Object} params
 * @param {import('three/addons/loaders/GLTFLoader.js').GLTFLoader} params.gltfLoader
 * @param {Object} [params.config]
 */
export async function createLeonidaCharacter({ gltfLoader, config = ANATOMY_CONFIG } = {}) {
  if (!gltfLoader) {
    throw new Error('createLeonidaCharacter requires a configured gltfLoader');
  }

  // Load lean body GLB, face+hair rig, Penner LUT, 4K hero maps, 2K AO maps & 512 RNM micro normals in parallel
  const [
    bodyGltf,
    faceRig,
    bodyThicknessMap,
    skinSssLut,
    microSkinNormal,
    microLeatherNormal,
    microClothNormal,
    denimAlbedo4k,
    denimNormal4k,
    denimAo,
    leatherAlbedo4k,
    leatherNormal4k,
    leatherAo,
    tankAo,
    bootsAo,
  ] = await Promise.all([
    gltfLoader.loadAsync(BODY_MODEL_URL),
    loadLeonidaFaceAndHair({ gltfLoader, shaderHelpers, config }),
    loadOptionalTexture(TEX_URLS.bodyThickness),
    loadOptionalTexture(TEX_URLS.skinSssLut, { clamp: true, mipmaps: false }),
    loadOptionalTexture(TEX_URLS.microSkinNormal),
    loadOptionalTexture(TEX_URLS.microLeatherNormal),
    loadOptionalTexture(TEX_URLS.microClothNormal),
    loadOptionalTexture(TEX_URLS.denimAlbedo4k, { srgb: true }),
    loadOptionalTexture(TEX_URLS.denimNormal4k),
    loadOptionalTexture(TEX_URLS.denimAo),
    loadOptionalTexture(TEX_URLS.leatherAlbedo4k, { srgb: true }),
    loadOptionalTexture(TEX_URLS.leatherNormal4k),
    loadOptionalTexture(TEX_URLS.leatherAo),
    loadOptionalTexture(TEX_URLS.tankAo),
    loadOptionalTexture(TEX_URLS.bootsAo),
  ]);

  // Dedicated repeat-scaled clearcoatNormalMap instances for leather jacket & combat boots
  const leatherClearcoatNormal = cloneRepeatTexture(microLeatherNormal, 22, 22);
  const bootsClearcoatNormal = cloneRepeatTexture(microLeatherNormal, 16, 16);

  const root = new THREE.Group();
  root.name = 'LeonidaCharacterRoot';
  root.position.set(0, 0, 0);

  // Breath/weight-shift container anchored strictly at (0, 0, 0) so boots at Y=0.0000
  // stay mathematically glued to the floor while body + neck + head move in lockstep!
  const breathGroup = new THREE.Group();
  breathGroup.name = 'LeonidaBreathContainer';
  root.add(breathGroup);

  const bodyScene = bodyGltf.scene || new THREE.Group();
  bodyScene.name = 'LeonidaBodyGLBScene';
  breathGroup.add(bodyScene);

  // Neck joint pivoted at exact NECK_SEAM (0, 1.465, -0.006) so subtle head turns
  // never open a gap between body neck collar and face-hair neck!
  const neckSeamPos = config?.neckSeamCenter || [0.0, 1.465, -0.006];
  const headPivotPos = config?.headPivot || [0.0, 1.485, -0.006];

  const neckJoint = new THREE.Group();
  neckJoint.name = 'NeckJoint';
  neckJoint.position.set(neckSeamPos[0], neckSeamPos[1], neckSeamPos[2]);
  breathGroup.add(neckJoint);

  // Head mount positioned at exact world headPivot = (0, 1.485, -0.006)
  const headMount = new THREE.Group();
  headMount.name = 'HeadMountPivot';
  headMount.position.set(
    headPivotPos[0] - neckSeamPos[0],
    headPivotPos[1] - neckSeamPos[1],
    headPivotPos[2] - neckSeamPos[2],
  );
  neckJoint.add(headMount);

  if (faceRig?.group) {
    faceRig.group.position.set(0, 0, 0);
    faceRig.group.rotation.set(0, 0, 0);
    faceRig.group.scale.set(1, 1, 1);
    headMount.add(faceRig.group);
  }

  // Dedicated container for optional Custom .GLB Head Swap
  const customHeadHolder = new THREE.Group();
  customHeadHolder.name = 'CustomHeadHolder';
  customHeadHolder.visible = false;
  headMount.add(customHeadHolder);

  // -------------------------------------------------------------------------
  // Pass 5 Body & Wardrobe Material Calibration (4K + Cavity AO + Penner LUT + RNM + Charlie Sheen)
  // -------------------------------------------------------------------------
  const bodyMeshes = [];
  const bodyOriginalMaterials = new Map();
  const bodyMeshCategories = new Map();

  const materials = {
    bodySkin: null,
    faceSkin: faceRig?.materials?.skin || null,
    hairSolid: faceRig?.materials?.hairSolid || null,
    hairStrands: faceRig?.materials?.hairStrands || null,
    eye: faceRig?.materials?.eye || null,
    cornea: faceRig?.materials?.cornea || null,
    jacket: null,
    tankTop: null,
    denim: null,
    belt: null,
    boots: null,
    gold: null,
    silver: null,
    brass: null,
    phoneScreen: null,
  };

  let phoneScreenMesh = null;

  bodyScene.traverse((obj) => {
    if (!obj.isMesh) return;
    bodyMeshes.push(obj);
    obj.castShadow = true;
    obj.receiveShadow = true;

    const meshName = obj.name || '';
    const matName = obj.material?.name || '';
    let mat = obj.material;

    if (matName === 'BodySkin' || meshName.includes('Skin')) {
      // Exact 1:1 locked skin contract with faceRig.js at NECK_SEAM (Y=1.4650)
      mat = upgradeToPhysical(mat, {
        clearcoat: 0.03,
        clearcoatRoughness: 0.48,
        envMapIntensity: 0.78,
      });
      applySkinSSS(mat, {
        isFace: false,
        thicknessMap: bodyThicknessMap,
        sssLut: skinSssLut,
        microNormalMap: microSkinNormal,
        sssStrength: 0.40,
        wrap: 0.38,
        curvature: 0.42,
        microRepeat: 24.0,
        microStrength: 0.22,
        lobe2Strength: 0.04,
      });
      obj.material = mat;
      materials.bodySkin = mat;
      bodyMeshCategories.set(obj, 'skin');
    } else if (matName === 'BurgundyLeather' || meshName.includes('Jacket')) {
      // 4K espresso-burgundy pebble leather + clearcoatNormalMap + baked cavity AO + RNM micro-grain
      const oldMap = mat.map;
      const oldNrm = mat.normalMap;
      mat = upgradeToPhysical(mat, {
        map: leatherAlbedo4k || oldMap,
        normalMap: leatherNormal4k || oldNrm,
        normalScale: new THREE.Vector2(1.18, 1.18),
        aoMap: leatherAo || null,
        aoMapIntensity: 0.68,
        clearcoat: 0.22,
        clearcoatRoughness: 0.34,
        clearcoatNormalMap: leatherClearcoatNormal || null,
        clearcoatNormalScale: new THREE.Vector2(0.65, 0.65),
        sheen: 0.08,
        sheenRoughness: 0.65,
        sheenColor: new THREE.Color(0x4a2a33),
        envMapIntensity: 0.82,
      });
      if (leatherAlbedo4k && oldMap && oldMap !== leatherAlbedo4k) oldMap.dispose?.();
      if (leatherNormal4k && oldNrm && oldNrm !== leatherNormal4k) oldNrm.dispose?.();
      applyMicroDetailRNM(mat, {
        microNormalMap: microLeatherNormal,
        repeat: 22.0,
        strength: 0.48,
      });
      obj.material = mat;
      materials.jacket = mat;
      bodyMeshCategories.set(obj, 'leather');
    } else if (matName === 'IndigoDenim' || meshName.includes('Jeans')) {
      // 4K 45° diagonal twill deep indigo denim + subtle Estevez-Kulla Charlie sheen + 2K cavity AO + RNM twill
      const oldMap = mat.map;
      const oldNrm = mat.normalMap;
      mat = upgradeToPhysical(mat, {
        color: new THREE.Color(0xc8d2e0),
        map: denimAlbedo4k || oldMap,
        normalMap: denimNormal4k || oldNrm,
        normalScale: new THREE.Vector2(1.34, 1.34),
        aoMap: denimAo || null,
        aoMapIntensity: 0.76,
        sheen: 0.14,
        sheenRoughness: 0.86,
        sheenColor: new THREE.Color(0x4b6485),
        envMapIntensity: 0.46,
      });
      if (denimAlbedo4k && oldMap && oldMap !== denimAlbedo4k) oldMap.dispose?.();
      if (denimNormal4k && oldNrm && oldNrm !== denimNormal4k) oldNrm.dispose?.();
      applyMicroDetailRNM(mat, {
        microNormalMap: microClothNormal,
        repeat: 38.0,
        strength: 0.54,
      });
      obj.material = mat;
      materials.denim = mat;
      bodyMeshCategories.set(obj, 'cloth');
    } else if (matName === 'RibbedTank' || meshName.includes('Tank')) {
      // Off-white ribbed cotton tank + Estevez-Kulla Charlie fabric sheen + baked lapel/bust cavity AO + RNM weave
      mat = upgradeToPhysical(mat, {
        aoMap: tankAo || null,
        aoMapIntensity: 0.65,
        sheen: 0.44,
        sheenRoughness: 0.86,
        sheenColor: new THREE.Color(0xf4eee4),
        envMapIntensity: 0.48,
      });
      applyMicroDetailRNM(mat, {
        microNormalMap: microClothNormal,
        repeat: 30.0,
        strength: 0.26,
      });
      obj.material = mat;
      materials.tankTop = mat;
      bodyMeshCategories.set(obj, 'cloth');
    } else if (matName === 'BrownBeltLeather' || meshName.includes('Belt')) {
      mat = upgradeToPhysical(mat, {
        clearcoat: 0.12,
        clearcoatRoughness: 0.44,
        envMapIntensity: 0.74,
      });
      applyMicroDetailRNM(mat, {
        microNormalMap: microLeatherNormal,
        repeat: 14.0,
        strength: 0.32,
      });
      obj.material = mat;
      materials.belt = mat;
      bodyMeshCategories.set(obj, 'leather');
    } else if (matName === 'BlackBootLeather' || meshName.includes('BootsUpper')) {
      // Oiled matte-satin combat boot leather + clearcoatNormalMap + scuffed roughness + recessed lace AO + RNM
      mat = upgradeToPhysical(mat, {
        aoMap: bootsAo || null,
        aoMapIntensity: 0.72,
        clearcoat: 0.16,
        clearcoatRoughness: 0.38,
        clearcoatNormalMap: bootsClearcoatNormal || null,
        clearcoatNormalScale: new THREE.Vector2(0.55, 0.55),
        envMapIntensity: 0.80,
      });
      applyMicroDetailRNM(mat, {
        microNormalMap: microLeatherNormal,
        repeat: 18.0,
        strength: 0.42,
      });
      obj.material = mat;
      materials.boots = mat;
      bodyMeshCategories.set(obj, 'leather');
    } else if (matName === 'RubberSole' || meshName.includes('BootsSole')) {
      mat.roughness = 0.88;
      mat.metalness = 0.0;
      mat.envMapIntensity = 0.42;
      bodyMeshCategories.set(obj, 'cloth');
    } else if (matName === 'Gold18k' || meshName.includes('Necklace')) {
      mat.metalness = 0.98;
      mat.roughness = 0.16;
      mat.envMapIntensity = 1.75;
      materials.gold = mat;
      bodyMeshCategories.set(obj, 'metal');
    } else if (matName === 'SilverMetal' || meshName.includes('Silver')) {
      mat.metalness = 0.94;
      mat.roughness = 0.22;
      mat.envMapIntensity = 1.45;
      materials.silver = mat;
      bodyMeshCategories.set(obj, 'metal');
    } else if (matName === 'BrushedBrass' || meshName.includes('Brass')) {
      mat.metalness = 0.88;
      mat.roughness = 0.28;
      mat.envMapIntensity = 1.30;
      materials.brass = mat;
      bodyMeshCategories.set(obj, 'metal');
    } else if (matName === 'PhoneScreen' || meshName.includes('SmartphoneScreen')) {
      mat.emissive = new THREE.Color(0x3a9eb8);
      mat.emissiveIntensity = 0.20;
      mat.roughness = 0.18;
      mat.metalness = 0.04;
      mat.envMapIntensity = 0.35;
      obj.castShadow = false;
      phoneScreenMesh = obj;
      materials.phoneScreen = mat;
      bodyMeshCategories.set(obj, 'screen');
    } else if (matName === 'PhoneMetal' || meshName.includes('SmartphoneChassis')) {
      mat.roughness = 0.46;
      mat.metalness = 0.45;
      mat.envMapIntensity = 0.40;
      bodyMeshCategories.set(obj, 'metal');
    } else {
      mat.envMapIntensity = 0.72;
      bodyMeshCategories.set(obj, 'cloth');
    }

    bodyOriginalMaterials.set(obj, obj.material);
  });

  // -------------------------------------------------------------------------
  // Smartphone Soft Vice Screen PointLight (subtle finger glow, zero thigh blowout)
  // -------------------------------------------------------------------------
  const phoneLightPos = new THREE.Vector3(-0.205, 0.828, 0.082);
  if (phoneScreenMesh) {
    phoneScreenMesh.geometry.computeBoundingBox();
    const bb = phoneScreenMesh.geometry.boundingBox;
    if (bb) {
      bb.getCenter(phoneLightPos);
      phoneLightPos.x += 0.032;
      phoneLightPos.z += 0.028;
    }
  }
  const phoneLight = new THREE.PointLight(0x52c8e8, 0.045, 0.28, 2.2);
  phoneLight.name = 'SmartphoneGlowLight';
  phoneLight.position.copy(phoneLightPos);
  phoneLight.castShadow = false;
  breathGroup.add(phoneLight);

  const lights = { phoneLight };
  const modeMaterials = createViewModeMaterials();
  let currentViewMode = VIEW_MODES.VICE_NEON;

  // -------------------------------------------------------------------------
  // Custom .GLB Head Swapper State & Helpers
  // -------------------------------------------------------------------------
  let customHeadScene = null;
  let customHeadName = null;
  let customHeadBaseScale = 1.0;
  let customHeadBaseOffset = new THREE.Vector3();
  const customHeadOrigMaterials = new Map();
  const customHeadSkinMats = new Map();
  let customHeadStats = { triangles: 0, vertices: 0, meshes: 0 };
  const customTransform = {
    scale: 1.0,
    offsetX: 0.0,
    offsetY: 0.0,
    offsetZ: 0.0,
    rotY: 0.0,
    skinMatch: false,
  };

  function applyCustomHeadMaterialState() {
    if (!customHeadScene) return;
    const isClay = currentViewMode === VIEW_MODES.CLAY;
    const isWire = currentViewMode === VIEW_MODES.WIREFRAME;

    customHeadScene.traverse((obj) => {
      if (!obj.isMesh) return;
      if (isClay) {
        obj.material = modeMaterials.clay;
      } else if (isWire) {
        obj.material = modeMaterials.wireframe;
      } else if (customTransform.skinMatch && customHeadSkinMats.has(obj)) {
        obj.material = customHeadSkinMats.get(obj);
      } else if (customHeadOrigMaterials.has(obj)) {
        obj.material = customHeadOrigMaterials.get(obj);
      }
    });
  }

  function applyCustomHeadTransform() {
    if (!customHeadScene) return;
    const finalScale = customHeadBaseScale * customTransform.scale;
    customHeadHolder.scale.setScalar(finalScale);
    customHeadHolder.position.set(
      customTransform.offsetX,
      customTransform.offsetY,
      customTransform.offsetZ,
    );
    customHeadHolder.rotation.set(0, customTransform.rotY, 0);
    customHeadScene.position.copy(customHeadBaseOffset);
    applyCustomHeadMaterialState();
  }

  function disposeCustomHead() {
    if (!customHeadScene) return;
    customHeadHolder.remove(customHeadScene);
    for (const mat of customHeadSkinMats.values()) {
      mat.dispose?.();
    }
    customHeadOrigMaterials.clear();
    customHeadSkinMats.clear();
    customHeadScene = null;
    customHeadName = null;
    customHeadStats = { triangles: 0, vertices: 0, meshes: 0 };
    customHeadHolder.visible = false;
  }

  function mountCustomHead(gltfScene, opts = {}) {
    if (!gltfScene) {
      throw new Error('mountCustomHead requires a valid Three.js scene/Object3D');
    }
    disposeCustomHead();

    customHeadScene = gltfScene;
    customHeadName = opts.name || opts.filename || gltfScene.name || 'custom_head.glb';

    gltfScene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(gltfScene);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.y, size.x, size.z, 1e-4);
    const targetHeadHeight = 0.225;
    customHeadBaseScale = (maxDim < 0.12 || maxDim > 0.36) ? (targetHeadHeight / maxDim) : 1.0;

    customHeadBaseOffset.set(
      -center.x,
      -box.min.y - 0.015,
      -center.z,
    );

    gltfScene.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.castShadow = true;
      obj.receiveShadow = true;
      customHeadOrigMaterials.set(obj, obj.material);

      const srcMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
      if (srcMat) {
        const matched = upgradeToPhysical(srcMat, {
          color: SKIN_MATCH_COLOR.clone(),
          roughness: 0.48,
          metalness: 0.0,
          clearcoat: 0.03,
          clearcoatRoughness: 0.48,
          envMapIntensity: 0.78,
        });
        applySkinSSS(matched, {
          isFace: true,
          thicknessMap: null,
          sssLut: skinSssLut,
          microNormalMap: microSkinNormal,
          sssStrength: 0.42,
          curvature: 0.42,
          microRepeat: 24.0,
          microStrength: 0.20,
          lobe2Strength: 0.07,
        });
        customHeadSkinMats.set(obj, matched);
      }
    });

    customHeadHolder.add(gltfScene);
    customHeadHolder.visible = true;
    if (faceRig?.group) {
      faceRig.group.visible = false;
    }

    customTransform.scale = opts.scale !== undefined ? Number(opts.scale) : 1.0;
    customTransform.offsetX = opts.offsetX !== undefined ? Number(opts.offsetX) : 0.0;
    customTransform.offsetY = opts.offsetY !== undefined ? Number(opts.offsetY) : 0.0;
    customTransform.offsetZ = opts.offsetZ !== undefined ? Number(opts.offsetZ) : 0.0;
    customTransform.rotY = opts.rotY !== undefined
      ? Number(opts.rotY)
      : (opts.rotationY !== undefined ? Number(opts.rotationY) : 0.0);
    customTransform.skinMatch = Boolean(opts.skinMatch);

    applyCustomHeadTransform();
    customHeadStats = countGeometryStats(customHeadHolder);

    return getHeadInfo();
  }

  function updateCustomHeadTransform(opts = {}) {
    if (opts.scale !== undefined) customTransform.scale = Number(opts.scale);
    if (opts.offsetX !== undefined) customTransform.offsetX = Number(opts.offsetX);
    if (opts.offsetY !== undefined) customTransform.offsetY = Number(opts.offsetY);
    if (opts.offsetZ !== undefined) customTransform.offsetZ = Number(opts.offsetZ);
    if (opts.rotY !== undefined) customTransform.rotY = Number(opts.rotY);
    else if (opts.rotationY !== undefined) customTransform.rotY = Number(opts.rotationY);
    if (opts.skinMatch !== undefined) customTransform.skinMatch = Boolean(opts.skinMatch);

    applyCustomHeadTransform();
    return getHeadInfo();
  }

  function restoreProceduralHead() {
    disposeCustomHead();
    if (faceRig?.group) {
      faceRig.group.visible = true;
    }
    setViewMode(currentViewMode);
    return getHeadInfo();
  }

  function getHeadInfo() {
    if (customHeadScene) {
      return {
        mode: 'custom',
        isCustom: true,
        name: customHeadName,
        filename: customHeadName,
        triangles: customHeadStats.triangles,
        vertices: customHeadStats.vertices,
        meshes: customHeadStats.meshes,
        transform: { ...customTransform },
      };
    }
    const faceStats = countGeometryStats(faceRig?.group);
    return {
      mode: 'procedural',
      isCustom: false,
      name: 'Leonida Sculpt',
      triangles: faceStats.triangles,
      vertices: faceStats.vertices,
      meshes: faceStats.meshes,
      transform: { ...customTransform },
    };
  }

  // -------------------------------------------------------------------------
  // Unified View Mode Switcher (VICE_NEON, CREAM_STUDIO, CLAY, WIREFRAME, SSS_INSPECTOR)
  // -------------------------------------------------------------------------
  function setViewMode(mode) {
    currentViewMode = mode;
    const isClay = mode === VIEW_MODES.CLAY;
    const isWire = mode === VIEW_MODES.WIREFRAME;
    const isSss = mode === VIEW_MODES.SSS_INSPECTOR;
    const isStudio = mode === VIEW_MODES.CREAM_STUDIO;

    setSssDebugMode(isSss);

    for (const mesh of bodyMeshes) {
      const cat = bodyMeshCategories.get(mesh) || 'cloth';
      if (isClay) {
        mesh.material = (cat === 'leather' || cat === 'metal') ? modeMaterials.clayDark : modeMaterials.clay;
      } else if (isWire) {
        mesh.material = (cat === 'skin' || cat === 'metal') ? modeMaterials.wireframeAccent : modeMaterials.wireframe;
      } else {
        const orig = bodyOriginalMaterials.get(mesh);
        if (orig) mesh.material = orig;
      }
    }

    if (materials.phoneScreen) {
      materials.phoneScreen.emissiveIntensity = isStudio ? 0.04 : (isClay || isWire ? 0.0 : 0.20);
    }
    phoneLight.intensity = isStudio || isClay || isWire || isSss ? 0.0 : 0.045;

    if (faceRig && typeof faceRig.setViewMode === 'function') {
      faceRig.setViewMode(mode, modeMaterials);
    }

    if (customHeadScene) {
      applyCustomHeadMaterialState();
    }
  }

  // -------------------------------------------------------------------------
  // Alive Idle Animation (Breathing, Micro Weight Shift, Head Poise, Face/Hair)
  // -------------------------------------------------------------------------
  function update(elapsedSec = 0, deltaSec = 0.016, cameraWorldPos = null) {
    const t = elapsedSec || 0;

    const breath = Math.sin(t * 1.48);
    const breath2 = Math.sin(t * 0.74 + 0.6);
    breathGroup.scale.set(
      1.0 + breath * 0.0014,
      1.0 + breath * 0.0012,
      1.0 + breath * 0.0020,
    );
    breathGroup.rotation.z = breath2 * 0.0032;
    breathGroup.rotation.y = Math.sin(t * 0.42) * 0.008;

    neckJoint.rotation.y = Math.sin(t * 0.55 + 0.3) * 0.032 + Math.sin(t * 1.15) * 0.008;
    neckJoint.rotation.x = Math.sin(t * 0.72 + 1.1) * 0.014 - breath * 0.006;
    neckJoint.rotation.z = Math.cos(t * 0.48 + 0.5) * 0.012;

    if (currentViewMode === VIEW_MODES.VICE_NEON) {
      phoneLight.intensity = 0.042 + Math.sin(t * 3.8) * 0.005 + Math.sin(t * 7.1) * 0.003;
    }

    if (faceRig && typeof faceRig.update === 'function' && faceRig.group?.visible) {
      faceRig.update(t, deltaSec, cameraWorldPos);
    }
  }

  function getStats() {
    return countGeometryStats(root);
  }

  const joints = {
    root,
    breathGroup,
    neck: neckJoint,
    headMount,
    customHeadHolder,
    head: faceRig?.joints?.head || headMount,
    leftEye: faceRig?.joints?.leftEye || null,
    rightEye: faceRig?.joints?.rightEye || null,
    leftUpperLid: faceRig?.joints?.leftUpperLid || null,
    rightUpperLid: faceRig?.joints?.rightUpperLid || null,
    hairRoot: faceRig?.joints?.hairRoot || null,
    leftEarring: faceRig?.joints?.leftEarring || null,
    rightEarring: faceRig?.joints?.rightEarring || null,
  };

  return {
    root,
    joints,
    materials,
    lights,
    update,
    setViewMode,
    getStats,
    mountCustomHead,
    updateCustomHeadTransform,
    restoreProceduralHead,
    getHeadInfo,
  };
}

export default createLeonidaCharacter;
