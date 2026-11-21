/**
 * Leonida v2 — Main WebGL2 PBR Pipeline, Post-Processing, Character Studio HUD
 * & Deterministic Verification API (`window.__LEONIDA_V2__`).
 */

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

import {
  ANATOMY_CONFIG,
  VIEW_MODES,
  VIEW_MODE_META,
  CHARACTER_MODELS,
  CAMERA_PRESETS,
  REFERENCE_SHEETS,
  SHOWCASE_DURATION_SEC,
} from './config.js';
import { CameraAndRecorderController } from './cinema/cameraAndRecorder.js';
import {
  createSharedGltfLoader,
  parseCustomHeadBuffer,
  bindHeadSwapperUI,
} from './cinema/glbHeadLoader.js';
import {
  CleanGTAOPass,
  GTAO_AO_PARAMS,
  GTAO_PD_PARAMS,
  FilmicFinishShader,
  applyGlobalAnisotropy,
} from './cinema/lookdevPostFx.js';
import { createLeonidaCharacter } from './character/leonidaRig.js';
import { upgradeToPhysical, applySkinSSS } from './shaders/sssAndMaterials.js';
import { createViceCityWorld } from './world/viceCityScene.js';

// ---------------------------------------------------------------------------
// 1. Early Runtime Error Capture
// ---------------------------------------------------------------------------
const runtimeErrors = [];

function recordRuntimeError(source, detail) {
  const msg = `[${source}] ${detail}`;
  runtimeErrors.push(msg);
  if (runtimeErrors.length > 100) {
    runtimeErrors.shift();
  }
}

window.addEventListener('error', (event) => {
  const loc = event.filename ? ` (${event.filename}:${event.lineno}:${event.colno})` : '';
  recordRuntimeError('error', `${event.message || 'Unknown error'}${loc}`);
});

window.addEventListener('unhandledrejection', (event) => {
  const reason = event.reason instanceof Error
    ? `${event.reason.message}`
    : String(event.reason || 'Unhandled promise rejection');
  recordRuntimeError('unhandledrejection', reason);
});

// ---------------------------------------------------------------------------
// 2. DOM References
// ---------------------------------------------------------------------------
const viewportEl = document.getElementById('viewport');
const canvas = document.getElementById('webgl-canvas');
const loadingOverlayEl = document.getElementById('loading-overlay');
const loadingStatusEl = document.getElementById('loading-status');
const loadingBarFillEl = document.getElementById('loading-bar-fill');

const hudModeBadgeEl = document.getElementById('hud-mode-badge');
const hudModelBadgeEl = document.getElementById('hud-model-badge');
const hudPresetBadgeEl = document.getElementById('hud-preset-badge');
const statFpsEl = document.getElementById('stat-fps');
const statTrisEl = document.getElementById('stat-tris');
const statMeshesEl = document.getElementById('stat-meshes');

const modeButtonsWrap = document.getElementById('mode-buttons');
const modelButtonsWrap = document.getElementById('model-buttons');
const presetButtonsWrap = document.getElementById('preset-buttons');
const refStripEl = document.getElementById('ref-strip');
const refStripItemsEl = document.getElementById('ref-strip-items');
const btnToggleFx = document.getElementById('btn-toggle-fx');
const btnToggleRefs = document.getElementById('btn-toggle-refs');
const btnToggleHud = document.getElementById('btn-toggle-hud');
const btnShowHudFloat = document.getElementById('btn-show-hud-float');

const btnCinePlay = document.getElementById('btn-cine-play');
const cineShotLabelEl = document.getElementById('cine-shot-label');
const cineTimeReadoutEl = document.getElementById('cine-time-readout');
const cineScrubberEl = document.getElementById('cine-scrubber');
const btnRecord26s = document.getElementById('btn-record-26s');
const recBtnLabelEl = document.getElementById('rec-btn-label');

const refLightboxEl = document.getElementById('ref-lightbox');
const refLightboxTitleEl = document.getElementById('ref-lightbox-title');
const refLightboxImgEl = document.getElementById('ref-lightbox-img');
const btnRefMatch = document.getElementById('btn-ref-match');
const btnRefClose = document.getElementById('btn-ref-close');

function setLoadingProgress(percent, text) {
  if (loadingBarFillEl) loadingBarFillEl.style.width = `${percent}%`;
  if (loadingStatusEl) loadingStatusEl.textContent = text;
}

// ---------------------------------------------------------------------------
// 3. Renderer, Scene, Camera & Post-Processing Pipeline
// ---------------------------------------------------------------------------
const initialWidth = Math.max(window.innerWidth || 1280, 1);
const initialHeight = Math.max(window.innerHeight || 720, 1);
const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);

const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: 'high-performance',
  preserveDrawingBuffer: true,
});
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = VIEW_MODE_META.VICE_NEON.exposure;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.setPixelRatio(pixelRatio);
renderer.setSize(initialWidth, initialHeight, false);

canvas.addEventListener('webglcontextlost', (ev) => {
  ev.preventDefault();
  recordRuntimeError('webgl', 'WebGL context lost');
});

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  CAMERA_PRESETS.FULL_BODY.fov,
  initialWidth / initialHeight,
  0.04,
  180,
);

const msaaSamples = renderer.capabilities.isWebGL2
  ? Math.min(4, renderer.capabilities.maxSamples || 4)
  : 0;

const renderTarget = new THREE.WebGLRenderTarget(initialWidth, initialHeight, {
  type: THREE.HalfFloatType,
  samples: msaaSamples,
});

const composer = new EffectComposer(renderer, renderTarget);
const renderPass = new RenderPass(scene, camera);
const gtaoPass = new CleanGTAOPass(
  scene,
  camera,
  initialWidth,
  initialHeight,
  undefined,
  GTAO_AO_PARAMS,
  GTAO_PD_PARAMS,
);
gtaoPass.blendIntensity = VIEW_MODE_META.VICE_NEON.gtaoBlendIntensity;

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(initialWidth, initialHeight),
  VIEW_MODE_META.VICE_NEON.bloomStrength,
  VIEW_MODE_META.VICE_NEON.bloomRadius,
  VIEW_MODE_META.VICE_NEON.bloomThreshold,
);
const outputPass = new OutputPass();
const filmicPass = new ShaderPass(FilmicFinishShader);
filmicPass.uniforms.uResolution.value.set(initialWidth * pixelRatio, initialHeight * pixelRatio);

composer.addPass(renderPass);
composer.addPass(gtaoPass);
composer.addPass(bloomPass);
composer.addPass(outputPass);
composer.addPass(filmicPass);
composer.setPixelRatio(pixelRatio);
composer.setSize(initialWidth, initialHeight);

const { gltfLoader, dracoLoader } = createSharedGltfLoader();

// ---------------------------------------------------------------------------
// 4. Shared Runtime State
// ---------------------------------------------------------------------------
let character = null;
let world = null;
let headUiHandle = null;

let activeViewMode = VIEW_MODES.VICE_NEON;
let activeCharacterModelId = 'procedural';
let modelSwitchTicket = 0;
let lookdevFxEnabled = true;
let anisotropyStats = { upgradedCount: 0, anisotropy: 1 };
let hudVisible = true;

// Dedicated mount group & session cache for Blender / Open-Source comparison GLBs
const blenderModelRoot = new THREE.Group();
blenderModelRoot.name = 'BlenderComparisonModelRoot';
blenderModelRoot.visible = false;
scene.add(blenderModelRoot);

const blenderModelCache = new Map();
const blenderClayMat = new THREE.MeshStandardMaterial({
  name: 'BlenderComparisonClay',
  color: new THREE.Color('#c8bfb4'),
  roughness: 0.78,
  metalness: 0.0,
  envMapIntensity: 0.55,
});
const blenderWireMat = new THREE.MeshStandardMaterial({
  name: 'BlenderComparisonWire',
  color: new THREE.Color('#44e6f5'),
  emissive: new THREE.Color('#135868'),
  emissiveIntensity: 0.55,
  roughness: 0.4,
  metalness: 0.1,
  wireframe: true,
});
let refStripUserOverride = null; // null = auto (visible in CREAM_STUDIO), boolean = explicit user toggle
let activeLightboxSheet = null;

let simElapsedSec = 0;
let lastFrameMs = performance.now();
let fpsEma = 60;
let lastTelemetryUpdateMs = 0;
let isReady = false;

const _cameraWorldPos = new THREE.Vector3();

// ---------------------------------------------------------------------------
// 5. Camera & 26s Recorder Controller
// ---------------------------------------------------------------------------
const camController = new CameraAndRecorderController({
  camera,
  domElement: canvas,
  canvas,
  onPresetChange(presetId) {
    const preset = CAMERA_PRESETS[presetId];
    if (hudPresetBadgeEl && preset) {
      hudPresetBadgeEl.textContent = preset.label.toUpperCase();
    }
    if (presetButtonsWrap) {
      presetButtonsWrap.querySelectorAll('.pill-btn').forEach((btn) => {
        btn.classList.toggle('is-active', btn.dataset.preset === presetId);
      });
    }
  },
  onCinematicUpdate({ time, duration, playing, shotName }) {
    if (cineTimeReadoutEl) {
      cineTimeReadoutEl.textContent = `${time.toFixed(1).padStart(4, '0')} / ${duration.toFixed(1)}s`;
    }
    if (cineShotLabelEl && shotName) {
      cineShotLabelEl.textContent = shotName;
    }
    if (cineScrubberEl && document.activeElement !== cineScrubberEl) {
      cineScrubberEl.value = time.toFixed(2);
    }
    if (btnCinePlay) {
      btnCinePlay.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;';
      btnCinePlay.classList.toggle('is-playing', playing);
    }
  },
  onRecordStateChange({ recording, error }) {
    if (error) {
      recordRuntimeError('recorder', error);
    }
    if (btnRecord26s) {
      btnRecord26s.classList.toggle('is-recording', Boolean(recording));
    }
    if (recBtnLabelEl) {
      recBtnLabelEl.textContent = recording ? 'STOP REC' : 'REC 26s';
    }
  },
});

// ---------------------------------------------------------------------------
// 6. View Mode, Reference Strip & HUD Synchronization
// ---------------------------------------------------------------------------
function updateRefStripVisibility() {
  if (!refStripEl) return;
  const shouldShow = hudVisible && (
    refStripUserOverride !== null
      ? refStripUserOverride
      : activeViewMode === VIEW_MODES.CREAM_STUDIO
  );
  refStripEl.classList.toggle('is-visible', shouldShow);
  if (btnToggleRefs) {
    btnToggleRefs.classList.toggle('is-active', shouldShow);
  }
}

function setHudVisible(visible, { showRestorePill = false } = {}) {
  hudVisible = Boolean(visible);
  document.body.classList.toggle('hud-hidden', !hudVisible);
  if (btnShowHudFloat) {
    btnShowHudFloat.hidden = hudVisible || !showRestorePill;
  }
  if (!hudVisible) {
    closeRefLightbox();
  }
  updateRefStripVisibility();
}

function syncLookdevFxPasses() {
  const meta = VIEW_MODE_META[activeViewMode] || VIEW_MODE_META.VICE_NEON;

  const gtaoActive = lookdevFxEnabled && Boolean(meta.gtaoEnabled);
  gtaoPass.enabled = gtaoActive;
  gtaoPass.blendIntensity = meta.gtaoBlendIntensity ?? 0.65;

  filmicPass.enabled = lookdevFxEnabled;
  const f = meta.filmic || VIEW_MODE_META.VICE_NEON.filmic;
  filmicPass.uniforms.uSharpen.value = f.sharpen;
  filmicPass.uniforms.uContrast.value = f.contrast;
  filmicPass.uniforms.uGrain.value = f.grain;
  filmicPass.uniforms.uVignette.value = f.vignette;
  filmicPass.uniforms.uChroma.value = f.chroma;

  if (btnToggleFx) {
    btnToggleFx.classList.toggle('is-active', lookdevFxEnabled);
    btnToggleFx.setAttribute('aria-pressed', lookdevFxEnabled ? 'true' : 'false');
  }
}

function setLookdevFx(enabled) {
  lookdevFxEnabled = Boolean(enabled);
  syncLookdevFxPasses();
  renderSingleFrame(0);
  return lookdevFxEnabled;
}

function setViewMode(mode) {
  if (!VIEW_MODES[mode]) {
    throw new Error(`Unknown view mode: ${mode}`);
  }
  activeViewMode = mode;
  const meta = VIEW_MODE_META[mode];

  // Apply theme
  document.body.classList.toggle('theme-light', Boolean(meta.lightTheme));

  // Configure selective UnrealBloomPass (strictly disabled in CREAM_STUDIO / CLAY)
  const bloomActive = meta.bloomStrength > 0.001;
  bloomPass.enabled = bloomActive;
  bloomPass.strength = meta.bloomStrength;
  bloomPass.radius = meta.bloomRadius;
  bloomPass.threshold = meta.bloomThreshold;

  // Configure GTAOPass + 35mm FilmicFinishPass for active mode
  syncLookdevFxPasses();

  // Baseline AgX exposure (world.setViewMode may refine for its exact lighting rig)
  renderer.toneMappingExposure = meta.exposure;

  if (world && typeof world.setViewMode === 'function') {
    world.setViewMode(mode);
  }
  if (character && typeof character.setViewMode === 'function') {
    character.setViewMode(mode);
  }
  applyViewModeToActiveBlenderModel(mode);

  // Update HUD badges & mode buttons
  if (hudModeBadgeEl) {
    hudModeBadgeEl.textContent = meta.label.toUpperCase();
  }
  if (modeButtonsWrap) {
    modeButtonsWrap.querySelectorAll('.pill-btn').forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.mode === mode);
    });
  }

  updateRefStripVisibility();
  renderSingleFrame(0);
}

// ---------------------------------------------------------------------------
// 7. Reference Sheet Strip & Lightbox
// ---------------------------------------------------------------------------
function openRefLightbox(sheet) {
  if (!refLightboxEl || !sheet) return;
  activeLightboxSheet = sheet;
  if (refLightboxTitleEl) refLightboxTitleEl.textContent = sheet.label;
  if (refLightboxImgEl) {
    refLightboxImgEl.src = sheet.src;
    refLightboxImgEl.alt = sheet.label;
  }
  refLightboxEl.hidden = false;
}

function closeRefLightbox() {
  if (!refLightboxEl) return;
  refLightboxEl.hidden = true;
  activeLightboxSheet = null;
}

function initReferenceStrip() {
  if (!refStripItemsEl) return;
  refStripItemsEl.innerHTML = '';

  REFERENCE_SHEETS.forEach((sheet) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'ref-thumb';
    btn.title = `Inspect ${sheet.label}`;

    const img = document.createElement('img');
    img.className = 'ref-thumb__img';
    img.src = sheet.src;
    img.alt = sheet.label;
    img.loading = 'eager';

    const cap = document.createElement('span');
    cap.className = 'ref-thumb__caption';
    cap.textContent = sheet.shortLabel;

    btn.appendChild(img);
    btn.appendChild(cap);
    btn.addEventListener('click', () => openRefLightbox(sheet));
    refStripItemsEl.appendChild(btn);
  });

  if (btnRefClose) {
    btnRefClose.addEventListener('click', closeRefLightbox);
  }
  if (refLightboxEl) {
    refLightboxEl.addEventListener('click', (ev) => {
      if (ev.target === refLightboxEl) closeRefLightbox();
    });
  }
  if (btnRefMatch) {
    btnRefMatch.addEventListener('click', () => {
      if (!activeLightboxSheet) return;
      setViewMode(activeLightboxSheet.recommendedMode);
      camController.setPreset(activeLightboxSheet.recommendedPreset, { instant: false });
      closeRefLightbox();
    });
  }
}

// ---------------------------------------------------------------------------
// 8. Custom Head (.GLB) Swapper Integration
// ---------------------------------------------------------------------------
async function loadCustomHeadFromBuffer(buf, name = 'custom_head.glb', opts = {}) {
  if (!character || typeof character.mountCustomHead !== 'function') {
    throw new Error('Character rig is not ready yet.');
  }
  const parsed = await parseCustomHeadBuffer(gltfLoader, buf, name);
  const mountOpts = {
    name: parsed.filename,
    filename: parsed.filename,
    stats: parsed.stats,
    ...opts,
  };
  const res = character.mountCustomHead(parsed.scene, mountOpts);
  applyGlobalAnisotropy(parsed.scene, renderer.capabilities.getMaxAnisotropy());
  if (headUiHandle) {
    headUiHandle.syncSlidersFromState(mountOpts);
    headUiHandle.refreshStatus();
  }
  renderSingleFrame(0);
  return {
    mounted: true,
    filename: parsed.filename,
    stats: parsed.stats,
    info: getHeadInfo(),
    result: res,
  };
}

function updateCustomHeadTransform(opts = {}) {
  if (!character || typeof character.updateCustomHeadTransform !== 'function') {
    return null;
  }
  const res = character.updateCustomHeadTransform(opts);
  if (headUiHandle) {
    headUiHandle.syncSlidersFromState(opts);
    headUiHandle.refreshStatus();
  }
  renderSingleFrame(0);
  return res;
}

function restoreProceduralHead() {
  if (!character || typeof character.restoreProceduralHead !== 'function') {
    return null;
  }
  const res = character.restoreProceduralHead();
  if (headUiHandle) {
    headUiHandle.refreshStatus();
  }
  renderSingleFrame(0);
  return res;
}

function getHeadInfo() {
  if (!character || typeof character.getHeadInfo !== 'function') {
    return { mode: 'procedural', isCustom: false, name: 'Leonida Sculpt' };
  }
  return character.getHeadInfo();
}

// ---------------------------------------------------------------------------
// 8B. Live 4-Model Blender + Open-Source Comparison Switcher
// ---------------------------------------------------------------------------
function measureBlenderGroupStats(root) {
  let triangles = 0;
  let vertices = 0;
  let meshes = 0;

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    meshes += 1;
    const geom = obj.geometry;
    const pos = geom.attributes?.position;
    if (pos) {
      vertices += pos.count;
      triangles += geom.index ? Math.floor(geom.index.count / 3) : Math.floor(pos.count / 3);
    }
  });

  return { triangles, vertices, meshes };
}

function polishBlenderMaterial(mat, obj) {
  if (!mat) return mat;
  let resultMat = mat;
  const name = (mat.name || '').toLowerCase();

  if (name.includes('mpfb2photolatinaskin')) {
    const phys = upgradeToPhysical(mat, {
      clearcoat: 0.03,
      clearcoatRoughness: 0.48,
      envMapIntensity: 0.80,
    });
    applySkinSSS(phys, {
      isFace: true,
      sssStrength: 0.36,
      lobe2Strength: 0.05,
      microRepeat: 24.0,
      microStrength: 0.16,
    });
    resultMat = phys;
  } else if (name.includes('mpfb2espressolonghair')) {
    mat.alphaTest = 0.14;
    if ('alphaToCoverage' in mat) {
      mat.alphaToCoverage = true;
    }
    mat.transparent = false;
    mat.depthWrite = true;
    mat.side = THREE.DoubleSide;
    mat.roughness = 0.54;
    mat.envMapIntensity = 0.88;
    mat.needsUpdate = true;
  } else if (name.includes('mpfb2espressohair')) {
    mat.alphaTest = 0.18;
    mat.transparent = false;
    mat.depthWrite = true;
    if ('alphaToCoverage' in mat) {
      mat.alphaToCoverage = true;
    }
    mat.side = THREE.DoubleSide;
    mat.roughness = 0.56;
    mat.envMapIntensity = 0.90;
    mat.needsUpdate = true;
  } else if (name.includes('mpfb2browneyes')) {
    mat.alphaTest = 0.5;
    mat.transparent = false;
    mat.depthWrite = true;
    mat.roughness = 0.06;
    mat.envMapIntensity = 1.25;
    mat.needsUpdate = true;
  } else if (name.includes('mpfb2_eyebrows') || name.includes('mpfb2_eyelashes')) {
    mat.transparent = true;
    mat.depthWrite = false;
    mat.alphaTest = 0.02;
    mat.side = THREE.DoubleSide;
    mat.polygonOffset = true;
    mat.polygonOffsetFactor = -1;
    mat.needsUpdate = true;
    obj.renderOrder = 3;
    obj.castShadow = false;
    obj.userData.isBlenderAlphaCard = true;
  } else if (name.includes('mpfb2latinaskin')) {
    mat.roughness = 0.48;
    mat.envMapIntensity = 0.88;
    mat.needsUpdate = true;
  } else if (
    name.includes('leonida18kgold') ||
    name.includes('leonidabrushedsilver') ||
    name.includes('leonidabeltbrass') ||
    name.includes('superhybridgoldhoops')
  ) {
    mat.metalness = 0.96;
    mat.roughness = 0.18;
    mat.envMapIntensity = 1.4;
    mat.needsUpdate = true;
  }

  return resultMat;
}

function polishBlenderModelMaterials(root) {
  const originalMaterials = new Map();
  const meshes = [];

  root.traverse((obj) => {
    if (!obj.isMesh) return;
    meshes.push(obj);
    obj.castShadow = true;
    obj.receiveShadow = true;
    if (obj.isSkinnedMesh) {
      obj.frustumCulled = false;
    }

    if (Array.isArray(obj.material)) {
      obj.material = obj.material.map((m) => polishBlenderMaterial(m, obj));
    } else if (obj.material) {
      obj.material = polishBlenderMaterial(obj.material, obj);
    }

    // Store upgraded material so CLAY/WIREFRAME restores the Pass 5 SSS/RNM & PBR look cleanly
    originalMaterials.set(obj, obj.material);
  });

  applyGlobalAnisotropy(root, renderer.capabilities.getMaxAnisotropy());
  return { originalMaterials, meshes };
}

function normalizeBlenderModelTransform(modelScene) {
  const wrapper = new THREE.Group();
  wrapper.add(modelScene);

  // Update world & skinned skeleton matrices before measuring bounds (preserve +Z facing)
  wrapper.updateMatrixWorld(true);
  modelScene.traverse((obj) => {
    if (obj.isSkinnedMesh && obj.skeleton) {
      obj.skeleton.update();
    }
  });

  const box = new THREE.Box3().setFromObject(modelScene, true);
  if (!box.isEmpty()) {
    const height = box.max.y - box.min.y;
    if (height > 0.05 && Math.abs(height - ANATOMY_CONFIG.totalHeight) > 0.01) {
      modelScene.scale.multiplyScalar(ANATOMY_CONFIG.totalHeight / height);
      wrapper.updateMatrixWorld(true);
      box.setFromObject(modelScene, true);
    }

    const centerX = (box.min.x + box.max.x) * 0.5;
    const centerZ = (box.min.z + box.max.z) * 0.5;
    modelScene.position.x -= centerX;
    modelScene.position.z -= centerZ;
    modelScene.position.y -= box.min.y;
    wrapper.updateMatrixWorld(true);
  }

  return wrapper;
}

function applyViewModeToActiveBlenderModel(mode) {
  if (activeCharacterModelId === 'procedural') return;
  const entry = blenderModelCache.get(activeCharacterModelId);
  if (!entry) return;

  for (let i = 0; i < entry.meshes.length; i += 1) {
    const mesh = entry.meshes[i];
    if (mode === VIEW_MODES.CLAY) {
      mesh.material = blenderClayMat;
      mesh.visible = !mesh.userData.isBlenderAlphaCard;
    } else if (mode === VIEW_MODES.WIREFRAME) {
      mesh.material = blenderWireMat;
      mesh.visible = true;
    } else {
      mesh.material = entry.originalMaterials.get(mesh);
      mesh.visible = true;
    }
  }
}

function updateModelButtonsUI(selectedId, loadingId = null) {
  const meta = CHARACTER_MODELS[selectedId] || CHARACTER_MODELS.procedural;
  if (hudModelBadgeEl) {
    hudModelBadgeEl.textContent = meta.label.toUpperCase();
  }
  if (modelButtonsWrap) {
    modelButtonsWrap.querySelectorAll('[data-model]').forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.model === selectedId);
      btn.classList.toggle('is-loading', btn.dataset.model === loadingId);
    });
  }
}

async function setCharacterModel(id) {
  const spec = CHARACTER_MODELS[id];
  if (!spec) {
    throw new Error(`Unknown character model: ${id}`);
  }

  const ticket = ++modelSwitchTicket;

  if (id === 'procedural') {
    activeCharacterModelId = 'procedural';
    blenderModelRoot.visible = false;
    for (const entry of blenderModelCache.values()) {
      entry.group.visible = false;
    }
    if (character?.root) {
      character.root.visible = true;
    }
    updateModelButtonsUI('procedural', null);
    updateTelemetryUI(performance.now() + 500);
    renderSingleFrame(0);
    return activeCharacterModelId;
  }

  let entry = blenderModelCache.get(id);
  if (!entry) {
    updateModelButtonsUI(activeCharacterModelId, id);
    const gltf = await gltfLoader.loadAsync(spec.url);
    const modelScene = gltf.scene || (gltf.scenes && gltf.scenes[0]);
    if (!modelScene) {
      throw new Error(`No scene found in ${spec.url}`);
    }

    const group = normalizeBlenderModelTransform(modelScene);
    group.name = `BlenderModel_${id}`;
    const { originalMaterials, meshes } = polishBlenderModelMaterials(group);
    const stats = measureBlenderGroupStats(group);

    group.visible = false;
    blenderModelRoot.add(group);
    entry = { id, group, stats, originalMaterials, meshes };
    blenderModelCache.set(id, entry);
  }

  // Abort if a newer switch superseded this async load
  if (ticket !== modelSwitchTicket) {
    return activeCharacterModelId;
  }

  activeCharacterModelId = id;
  if (character?.root) {
    character.root.visible = false;
  }
  for (const [cachedId, cached] of blenderModelCache.entries()) {
    cached.group.visible = cachedId === id;
  }
  blenderModelRoot.visible = true;
  blenderModelRoot.scale.set(1, 1, 1);
  blenderModelRoot.rotation.set(0, 0, 0);

  applyViewModeToActiveBlenderModel(activeViewMode);
  updateModelButtonsUI(id, null);
  updateTelemetryUI(performance.now() + 500);
  renderSingleFrame(0);
  return activeCharacterModelId;
}

// ---------------------------------------------------------------------------
// 9. Stats Aggregation & HUD Telemetry
// ---------------------------------------------------------------------------
function getStats() {
  let charStats = { triangles: 0, vertices: 0, meshes: 0 };
  if (activeCharacterModelId === 'procedural') {
    if (character && typeof character.getStats === 'function') {
      charStats = character.getStats();
    }
  } else {
    const entry = blenderModelCache.get(activeCharacterModelId);
    if (entry && entry.stats) {
      charStats = entry.stats;
    }
  }
  const worldStats = (world && typeof world.getStats === 'function')
    ? world.getStats()
    : { triangles: 0, vertices: 0, meshes: 0 };

  const triangles = (charStats.triangles || 0) + (worldStats.triangles || 0);
  const vertices = (charStats.vertices || 0) + (worldStats.vertices || 0);
  const meshes = (charStats.meshes || 0) + (worldStats.meshes || 0);

  const headInfo = getHeadInfo();
  const headMode = headInfo && (headInfo.mode === 'custom' || headInfo.isCustom)
    ? 'custom'
    : 'procedural';

  return {
    fps: Math.round(fpsEma),
    triangles,
    vertices,
    meshes,
    characterTriangles: charStats.triangles || 0,
    worldTriangles: worldStats.triangles || 0,
    drawCalls: renderer.info.render.calls,
    viewMode: activeViewMode,
    characterModel: activeCharacterModelId,
    preset: camController.activePreset,
    headMode,
    lookdevFx: lookdevFxEnabled,
    gtaoEnabled: gtaoPass.enabled,
    toneMapping: 'AgX',
    anisotropy: anisotropyStats.anisotropy,
    recording: camController.recording,
    errors: [...runtimeErrors],
  };
}

function updateTelemetryUI(nowMs) {
  if (nowMs - lastTelemetryUpdateMs < 250) return;
  lastTelemetryUpdateMs = nowMs;
  const stats = getStats();
  if (statFpsEl) statFpsEl.textContent = `${stats.fps} FPS`;
  if (statTrisEl) {
    const triLabel = stats.triangles >= 1000
      ? `${(stats.triangles / 1000).toFixed(1)}K`
      : String(stats.triangles);
    statTrisEl.textContent = `${triLabel} tris`;
  }
  if (statMeshesEl) statMeshesEl.textContent = `${stats.meshes} meshes`;
}

// ---------------------------------------------------------------------------
// 10. Frame Rendering & Animation Loop
// ---------------------------------------------------------------------------
function renderSingleFrame(deltaSec = 0) {
  if (deltaSec > 0) {
    simElapsedSec += deltaSec;
  }

  camController.update(deltaSec);
  camera.getWorldPosition(_cameraWorldPos);

  const evalTime = camController.activePreset === 'CINEMATIC_26S'
    ? camController.cinematicTime
    : simElapsedSec;

  if (activeCharacterModelId === 'procedural') {
    if (character && typeof character.update === 'function') {
      character.update(evalTime, deltaSec, _cameraWorldPos);
    }
  } else if (blenderModelRoot.visible) {
    // Subtle alive idle breathing & stance micro-sway anchored at Y=0.0000 (zero foot slip)
    const breath = Math.sin(evalTime * 1.55);
    blenderModelRoot.scale.set(1 + breath * 0.0014, 1 + breath * 0.0022, 1 + breath * 0.0016);
    blenderModelRoot.rotation.y = Math.sin(evalTime * 0.42) * 0.009;
  }
  if (world && typeof world.update === 'function') {
    world.update(evalTime, deltaSec, camera);
  }

  filmicPass.uniforms.uTime.value = evalTime;
  composer.render(deltaSec);
}

function animate(nowMs) {
  requestAnimationFrame(animate);
  const rawDt = (nowMs - lastFrameMs) / 1000;
  lastFrameMs = nowMs;
  const deltaSec = Math.min(Math.max(rawDt, 0.001), 0.1);

  if (rawDt > 0.001 && rawDt < 0.5) {
    fpsEma = fpsEma * 0.9 + (1 / rawDt) * 0.1;
  }

  renderSingleFrame(deltaSec);
  updateTelemetryUI(nowMs);
}

// ---------------------------------------------------------------------------
// 11. UI Event Binding & Resize Handling
// ---------------------------------------------------------------------------
function bindStudioUI() {
  initReferenceStrip();

  if (modeButtonsWrap) {
    modeButtonsWrap.addEventListener('click', (ev) => {
      const btn = ev.target.closest('[data-mode]');
      if (!btn) return;
      setViewMode(btn.dataset.mode);
    });
  }

  if (modelButtonsWrap) {
    modelButtonsWrap.addEventListener('click', (ev) => {
      const btn = ev.target.closest('[data-model]');
      if (!btn) return;
      setCharacterModel(btn.dataset.model).catch((err) => {
        recordRuntimeError('model', err instanceof Error ? err.message : String(err));
        updateModelButtonsUI(activeCharacterModelId, null);
      });
    });
  }

  if (presetButtonsWrap) {
    presetButtonsWrap.addEventListener('click', (ev) => {
      const btn = ev.target.closest('[data-preset]');
      if (!btn) return;
      camController.setPreset(btn.dataset.preset, { instant: false });
    });
  }

  if (btnToggleFx) {
    btnToggleFx.addEventListener('click', () => {
      setLookdevFx(!lookdevFxEnabled);
    });
  }

  if (btnToggleRefs) {
    btnToggleRefs.addEventListener('click', () => {
      const currentlyVisible = refStripEl.classList.contains('is-visible');
      refStripUserOverride = !currentlyVisible;
      updateRefStripVisibility();
    });
  }

  if (btnToggleHud) {
    btnToggleHud.addEventListener('click', () => setHudVisible(false, { showRestorePill: true }));
  }

  if (btnShowHudFloat) {
    btnShowHudFloat.addEventListener('click', () => setHudVisible(true));
  }

  if (btnCinePlay) {
    btnCinePlay.addEventListener('click', () => camController.toggleCinematicPlayback());
  }

  if (cineScrubberEl) {
    cineScrubberEl.max = String(SHOWCASE_DURATION_SEC);
    cineScrubberEl.addEventListener('input', () => {
      const sec = parseFloat(cineScrubberEl.value);
      camController.setCinematicTime(sec, { pause: true });
      renderSingleFrame(0);
    });
  }

  if (btnRecord26s) {
    btnRecord26s.addEventListener('click', () => {
      if (camController.recording) {
        camController.stopRecording();
      } else {
        camController.startRecording26s().catch((err) => {
          recordRuntimeError('recorder', err.message || String(err));
        });
      }
    });
  }

  headUiHandle = bindHeadSwapperUI({
    drawerEl: document.getElementById('head-drawer'),
    toggleBtnEl: document.getElementById('btn-toggle-head-drawer'),
    fileInputEl: document.getElementById('head-file-input'),
    chooseBtnEl: document.getElementById('btn-choose-head'),
    restoreBtnEl: document.getElementById('btn-restore-head'),
    resetBtnEl: document.getElementById('btn-reset-head-xform'),
    statusEl: document.getElementById('head-status-badge'),
    metaEl: document.getElementById('head-meta-text'),
    dropZoneEl: document.getElementById('drop-zone'),
    viewportEl,
    sliders: {
      scale: document.getElementById('slider-head-scale'),
      scaleVal: document.getElementById('val-head-scale'),
      offsetY: document.getElementById('slider-head-y'),
      offsetYVal: document.getElementById('val-head-y'),
      offsetZ: document.getElementById('slider-head-z'),
      offsetZVal: document.getElementById('val-head-z'),
      rotY: document.getElementById('slider-head-rot'),
      rotYVal: document.getElementById('val-head-rot'),
      skinMatch: document.getElementById('check-head-skinmatch'),
    },
    onLoadBuffer: loadCustomHeadFromBuffer,
    onUpdateTransform: updateCustomHeadTransform,
    onRestore: restoreProceduralHead,
    getHeadInfo,
  });

  window.addEventListener('keydown', (ev) => {
    const tag = ev.target?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    if (ev.key === 'Escape' && refLightboxEl && !refLightboxEl.hidden) {
      closeRefLightbox();
      return;
    }
    if (ev.key === 'h' || ev.key === 'H') {
      setHudVisible(!hudVisible, { showRestorePill: !hudVisible ? false : true });
    } else if (ev.key === 'f' || ev.key === 'F') {
      setLookdevFx(!lookdevFxEnabled);
    } else if (ev.key === 'r' || ev.key === 'R') {
      const currentlyVisible = refStripEl.classList.contains('is-visible');
      refStripUserOverride = !currentlyVisible;
      updateRefStripVisibility();
    } else if (ev.key === ' ') {
      ev.preventDefault();
      camController.toggleCinematicPlayback();
    } else if (ev.key === '1') {
      setViewMode(VIEW_MODES.VICE_NEON);
    } else if (ev.key === '2') {
      setViewMode(VIEW_MODES.CREAM_STUDIO);
    } else if (ev.key === '3') {
      setViewMode(VIEW_MODES.CLAY);
    } else if (ev.key === '4') {
      setViewMode(VIEW_MODES.WIREFRAME);
    } else if (ev.key === '5') {
      setViewMode(VIEW_MODES.SSS_INSPECTOR);
    }
  });

  window.addEventListener('resize', () => {
    const w = Math.max(window.innerWidth || 1280, 1);
    const h = Math.max(window.innerHeight || 720, 1);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h, false);
    composer.setPixelRatio(dpr);
    composer.setSize(w, h);
    filmicPass.uniforms.uResolution.value.set(w * dpr, h * dpr);
    renderSingleFrame(0);
  });
}

// ---------------------------------------------------------------------------
// 12. Deterministic Verification & Automation API (`window.__LEONIDA_V2__`)
// ---------------------------------------------------------------------------
const api = {
  get ready() {
    return isReady;
  },
  setViewMode(mode) {
    setViewMode(mode);
    return activeViewMode;
  },
  setCharacterModel(id) {
    return setCharacterModel(id);
  },
  getCharacterModel() {
    return activeCharacterModelId;
  },
  setCameraPreset(id, { instant = false } = {}) {
    camController.setPreset(id, { instant });
    if (instant) {
      renderSingleFrame(0);
    }
    return camController.activePreset;
  },
  setCinematicTime(sec) {
    camController.setCinematicTime(sec, { pause: true });
    renderSingleFrame(0);
    return camController.cinematicTime;
  },
  setHudVisible(bool) {
    setHudVisible(Boolean(bool), { showRestorePill: false });
    return hudVisible;
  },
  setLookdevFx(bool) {
    return setLookdevFx(bool);
  },
  getLookdevFx() {
    return lookdevFxEnabled;
  },
  startRecording26s(opts) {
    return camController.startRecording26s(opts);
  },
  stopRecording() {
    return camController.stopRecording();
  },
  loadCustomHeadFromBuffer(buf, name, opts) {
    return loadCustomHeadFromBuffer(buf, name, opts);
  },
  updateCustomHeadTransform(opts) {
    return updateCustomHeadTransform(opts);
  },
  restoreProceduralHead() {
    return restoreProceduralHead();
  },
  getHeadInfo() {
    return getHeadInfo();
  },
  getStats() {
    return getStats();
  },
};

window.__LEONIDA_V2__ = api;

// ---------------------------------------------------------------------------
// 13. Async Bootstrap — Set `ready = true` strictly AFTER both GLBs + 2 frames
// ---------------------------------------------------------------------------
function waitTwoAnimationFrames() {
  return new Promise((resolve) => {
    requestAnimationFrame(() => {
      requestAnimationFrame(resolve);
    });
  });
}

async function bootstrap() {
  bindStudioUI();
  setLoadingProgress(28, 'Loading Leonida Character & Ocean Drive World (.GLB)…');

  try {
    const [charRig, viceWorld] = await Promise.all([
      createLeonidaCharacter({ gltfLoader, config: ANATOMY_CONFIG }),
      createViceCityWorld({ renderer, scene, gltfLoader, config: ANATOMY_CONFIG }),
    ]);

    character = charRig;
    world = viceWorld;

    if (world?.root && !world.root.parent) {
      scene.add(world.root);
    }
    if (character?.root && !character.root.parent) {
      scene.add(character.root);
    }

    setLoadingProgress(82, 'Upgrading 16x Anisotropy, AgX & GTAO Lookdev…');
    anisotropyStats = applyGlobalAnisotropy(scene, renderer.capabilities.getMaxAnisotropy());

    // Initialize default lookdev mode and framing
    setViewMode(VIEW_MODES.VICE_NEON);
    camController.setPreset('FULL_BODY', { instant: true });
    if (headUiHandle) headUiHandle.refreshStatus();

    // Optional `?model=<id>` URL param for direct comparison launch (default: 'procedural')
    const urlModel = new URLSearchParams(window.location.search).get('model');
    if (urlModel && CHARACTER_MODELS[urlModel] && urlModel !== 'procedural') {
      setLoadingProgress(90, `Loading ${CHARACTER_MODELS[urlModel].label} (.GLB)…`);
      await setCharacterModel(urlModel);
    } else {
      updateModelButtonsUI('procedural', null);
    }

    // Start live animation loop and wait for 2 rendered frames before marking ready
    lastFrameMs = performance.now();
    requestAnimationFrame(animate);
    await waitTwoAnimationFrames();

    // Catch any deferred async PBR textures loaded after initial mount
    const deferred = applyGlobalAnisotropy(scene, renderer.capabilities.getMaxAnisotropy());
    anisotropyStats.upgradedCount += deferred.upgradedCount;

    setLoadingProgress(100, 'Ready');
    isReady = true;
    if (loadingOverlayEl) {
      loadingOverlayEl.classList.add('is-done');
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    recordRuntimeError('bootstrap', msg);
    setLoadingProgress(100, `Load Error: ${msg}`);
    console.error('[Leonida v2] Bootstrap failed:', err);
  }
}

window.addEventListener('beforeunload', () => {
  camController.dispose();
  if (world && typeof world.dispose === 'function') world.dispose();
  blenderClayMat.dispose();
  blenderWireMat.dispose();
  dracoLoader.dispose();
  gtaoPass.dispose();
  filmicPass.dispose();
  composer.dispose();
  renderer.dispose();
});

bootstrap();
