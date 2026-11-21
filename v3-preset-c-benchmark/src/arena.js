/**
 * Leonida V3 — Shared 3-Track Live Benchmark Arena Engine & Deterministic QA Harness
 * Exposes window.__LEONIDA_V3__ for Gate 5.5 Automated 6-View 360° Auditing & Omni V2V Capture
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

import {
  ARENA_VERSION,
  TRACKS,
  LOOKDEV_MODES,
  CAMERA_PRESETS,
  resolveTrackConfig,
} from './config_v3.js';
import { createSharedShaders, createPostPipeline } from './shaders_v3.js';
import { createStudioLighting } from './lighting_studio.js';
import { createArenaHud } from './hud_arena.js';

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0.0, Math.min(1.0, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
  return t * t * (3.0 - 2.0 * t);
}

function lerpVec3(a, b, t, out) {
  out.set(
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t
  );
  return out;
}

function toVec3(input, fallback = [0, 0, 0]) {
  if (Array.isArray(input) && input.length >= 3) {
    return new THREE.Vector3(Number(input[0]) || 0, Number(input[1]) || 0, Number(input[2]) || 0);
  }
  if (input && typeof input === 'object') {
    return new THREE.Vector3(Number(input.x) || 0, Number(input.y) || 0, Number(input.z) || 0);
  }
  return new THREE.Vector3(fallback[0], fallback[1], fallback[2]);
}

function countSceneGeometry(rootGroup) {
  let triangles = 0;
  let vertices = 0;
  let meshes = 0;
  const matSet = new Set();

  if (!rootGroup) {
    return { triangles, vertices, meshes, materials: 0 };
  }

  rootGroup.traverse((obj) => {
    if (!obj.isMesh || !obj.visible || obj.userData?.v3WireOverlay) return;
    meshes++;
    const geom = obj.geometry;
    if (geom) {
      const posAttr = geom.attributes?.position;
      if (posAttr) vertices += posAttr.count;
      if (geom.index) {
        triangles += Math.floor(geom.index.count / 3);
      } else if (posAttr) {
        triangles += Math.floor(posAttr.count / 3);
      }
    }
    if (obj.material) {
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m) => m && matSet.add(m.uuid));
      } else {
        matSet.add(obj.material.uuid);
      }
    }
  });

  return { triangles, vertices, meshes, materials: matSet.size };
}

function disposeObjectTree(root) {
  if (!root) return;
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();

  root.traverse((obj) => {
    if (obj.geometry) geometries.add(obj.geometry);
    if (obj.material) {
      const list = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (let i = 0; i < list.length; i++) {
        const m = list[i];
        if (!m) continue;
        materials.add(m);
        for (const key of Object.keys(m)) {
          const val = m[key];
          if (val && val.isTexture && !val.userData?.v3Shared) {
            textures.add(val);
          }
        }
      }
    }
  });

  geometries.forEach((g) => g.dispose());
  materials.forEach((m) => m.dispose());
  textures.forEach((t) => t.dispose());
}

// ============================================================================
// Main Arena Bootstrap
// ============================================================================

const viewportEl = document.getElementById('viewport');
const hudRootEl = document.getElementById('hud-root');

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  powerPreference: 'high-performance',
  alpha: false,
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 1.02;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
viewportEl.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(36, window.innerWidth / window.innerHeight, 0.05, 45.0);
camera.position.set(0.0, 0.94, 3.05);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.075;
controls.minDistance = 0.35;
controls.maxDistance = 8.2;
controls.maxPolarAngle = Math.PI * 0.515;
controls.target.set(0.0, 0.86, 0.0);
controls.update();

const sharedShaders = createSharedShaders(renderer);
const studio = createStudioLighting(renderer, scene, sharedShaders);
const post = createPostPipeline(renderer, scene, camera, window.innerWidth, window.innerHeight);

const characterAnchor = new THREE.Group();
characterAnchor.name = 'V3_Character_Anchor';
scene.add(characterAnchor);

// ============================================================================
// Arena Runtime State
// ============================================================================

const runtimeErrors = [];
const trackCacheVersions = { track1: 1, track2: 1, track3: 1 };

const state = {
  activeTrack: 'track1',
  trackStatus: 'loading', // 'loading' | 'ready' | 'pending' | 'standby' | 'error'
  trackMeta: null,
  standbyMessage: '',
  lookdevMode: 'CREAM_STUDIO',
  cameraPreset: 'FRONT_FULL',
  fxEnabled: true,
  hudVisible: true,
  showcaseCut: false,
  turntableRunning: false,
  turntableTime: 0.0,
  turntableDeterministic: false,
  loadTimeMs: 0,
  geomStats: { triangles: 0, vertices: 0, meshes: 0, materials: 0 },
};

let activeTrackInstance = null;
let activeTrackGroup = null;
let loadRequestCounter = 0;
let currentLoadPromise = Promise.resolve();

// Camera transition tween state
const camTween = {
  active: false,
  elapsed: 0,
  duration: 0.55,
  startPos: new THREE.Vector3(),
  endPos: new THREE.Vector3(),
  startTarget: new THREE.Vector3(),
  endTarget: new THREE.Vector3(),
  startFov: 36,
  endFov: 36,
};

// Cancel automatic turntable/tween if user manually drags the orbit camera
controls.addEventListener('start', () => {
  camTween.active = false;
  state.turntableRunning = false;
  state.turntableDeterministic = false;
  if (state.showcaseCut) {
    state.showcaseCut = false;
    syncHudState();
  }
});

// ============================================================================
// Deterministic Camera & 20s Showcase Choreography
// ============================================================================

const _tmpPos = new THREE.Vector3();
const _tmpTgt = new THREE.Vector3();

function evaluateTurntablePose(sec, showcaseCut) {
  const duration = CAMERA_PRESETS.TURNTABLE.durationSec || 20.0;
  const wrapped = ((sec % duration) + duration) % duration;

  if (!showcaseCut) {
    // Pure uniform 360-degree studio orbit starting from Front 0° (+Z)
    const angle = (wrapped / duration) * Math.PI * 2.0;
    const radius = 2.95;
    _tmpPos.set(Math.sin(angle) * radius, 0.96, Math.cos(angle) * radius);
    _tmpTgt.set(0.0, 0.88, 0.0);
    return { pos: _tmpPos, target: _tmpTgt, fov: 36.0 };
  }

  // 20s Cinematic Showcase Cut (for Omni V2V capture):
  // [0..6s] Front 0° -> 3/4 -> Side 90° full-body orbit
  // [6..11.5s] Smooth rise & close-up Portrait Macro sweep (-32° -> +32°)
  // [11.5..16.5s] Pull out & sweep across 180° Back (braids, jacket back, jeans pockets)
  // [16.5..20s] Glide back into Hero 3/4 Front
  let radius = 2.95;
  let camY = 0.96;
  let tgtY = 0.86;
  let fov = 36.0;
  let angle = 0.0;

  if (wrapped < 6.0) {
    const t = smoothstep(0.0, 6.0, wrapped);
    angle = t * (Math.PI * 0.52);
    radius = 3.05 - 0.15 * t;
    camY = 0.94 + 0.03 * t;
    tgtY = 0.86;
    fov = 36.0;
  } else if (wrapped < 11.5) {
    const u = (wrapped - 6.0) / 5.5;
    const zoomIn = smoothstep(0.0, 0.32, u);
    const zoomOut = 1.0 - smoothstep(0.74, 1.0, u);
    const macroWeight = zoomIn * zoomOut;
    const macroSweep = -0.55 + smoothstep(0.15, 0.85, u) * 1.10;
    angle = (1.0 - macroWeight) * (Math.PI * 0.52 + u * 0.45) + macroWeight * macroSweep;
    radius = 2.90 * (1.0 - macroWeight) + 0.84 * macroWeight;
    camY = 0.97 * (1.0 - macroWeight) + 1.54 * macroWeight;
    tgtY = 0.86 * (1.0 - macroWeight) + 1.52 * macroWeight;
    fov = 36.0 * (1.0 - macroWeight) + 31.0 * macroWeight;
  } else if (wrapped < 16.5) {
    const u = (wrapped - 11.5) / 5.0;
    const t = smoothstep(0.0, 1.0, u);
    // Sweep cleanly around 180° Back (Math.PI)
    angle = Math.PI * 0.68 + t * (Math.PI * 0.68);
    const backFocus = Math.sin(t * Math.PI);
    radius = 2.65 - 0.85 * backFocus;
    camY = 1.02 + 0.24 * backFocus;
    tgtY = 0.90 + 0.24 * backFocus;
    fov = 35.5 - 1.0 * backFocus;
  } else {
    const t = smoothstep(16.5, 20.0, wrapped);
    // Return smoothly from rear-left back to Hero 3/4 Front (~0.50 rad)
    angle = Math.PI * 1.36 + t * (Math.PI * 0.64 + 0.50);
    radius = 2.65 + (3.02 - 2.65) * t;
    camY = 1.02 + (0.96 - 1.02) * t;
    tgtY = 0.90 + (0.86 - 0.90) * t;
    fov = 35.5 + 0.5 * t;
  }

  _tmpPos.set(Math.sin(angle) * radius, camY, Math.cos(angle) * radius);
  _tmpTgt.set(0.0, tgtY, 0.0);
  return { pos: _tmpPos, target: _tmpTgt, fov };
}

function applyCameraPoseImmediate(posVec, targetVec, fov) {
  camTween.active = false;
  camera.position.copy(posVec);
  controls.target.copy(targetVec);
  if (typeof fov === 'number' && Number.isFinite(fov) && fov > 5 && fov < 120) {
    if (Math.abs(camera.fov - fov) > 1e-4) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
  }
  controls.update();
}

function setCameraPose(pos, target, fov) {
  state.turntableRunning = false;
  state.turntableDeterministic = false;
  state.showcaseCut = false;
  const p = toVec3(pos, [0, 0.94, 3.05]);
  const t = toVec3(target, [0, 0.86, 0]);
  applyCameraPoseImmediate(p, t, fov);
  renderOneFrame();
  syncHudState();
}

function setCameraPreset(presetId, opts = {}) {
  const key = String(presetId || 'FRONT_FULL').toUpperCase();
  const preset = CAMERA_PRESETS[key] || CAMERA_PRESETS.FRONT_FULL;
  const instant = Boolean(opts.instant);
  const showcaseCut = Boolean(opts.showcaseCut);

  state.cameraPreset = preset.id;

  if (preset.turntable) {
    state.showcaseCut = showcaseCut;
    state.turntableRunning = true;
    state.turntableDeterministic = false;
    state.turntableTime = 0.0;
    const pose = evaluateTurntablePose(0.0, showcaseCut);
    applyCameraPoseImmediate(pose.pos, pose.target, pose.fov);
    syncHudState();
    return preset.id;
  }

  state.turntableRunning = false;
  state.turntableDeterministic = false;
  state.showcaseCut = false;

  const targetPos = toVec3(preset.pos);
  const targetLook = toVec3(preset.target);

  if (instant) {
    applyCameraPoseImmediate(targetPos, targetLook, preset.fov);
    renderOneFrame();
  } else {
    camTween.active = true;
    camTween.elapsed = 0;
    camTween.duration = 0.52;
    camTween.startPos.copy(camera.position);
    camTween.endPos.copy(targetPos);
    camTween.startTarget.copy(controls.target);
    camTween.endTarget.copy(targetLook);
    camTween.startFov = camera.fov;
    camTween.endFov = preset.fov;
  }

  syncHudState();
  return preset.id;
}

function setTurntableTime(sec, opts = {}) {
  const t = Number(sec) || 0.0;
  const useShowcase = typeof opts.showcaseCut === 'boolean' ? opts.showcaseCut : state.showcaseCut;
  state.cameraPreset = 'TURNTABLE';
  state.showcaseCut = useShowcase;
  state.turntableRunning = false;
  state.turntableDeterministic = true;
  state.turntableTime = t;

  const pose = evaluateTurntablePose(t, useShowcase);
  applyCameraPoseImmediate(pose.pos, pose.target, pose.fov);

  if (activeTrackInstance && typeof activeTrackInstance.update === 'function') {
    activeTrackInstance.update(0.0, t, {
      lookdevMode: state.lookdevMode,
      cameraPreset: state.cameraPreset,
      deterministic: true,
    });
  }

  renderOneFrame();
  syncHudState();
}

// ============================================================================
// Lookdev Mode & FX Switching
// ============================================================================

function setLookdevMode(modeId) {
  const key = String(modeId || 'CREAM_STUDIO').toUpperCase();
  const valid = LOOKDEV_MODES.some((m) => m.id === key) ? key : 'CREAM_STUDIO';
  state.lookdevMode = valid;

  studio.setMode(valid, activeTrackGroup);
  post.setLookdevTuning(valid);

  if (activeTrackInstance && typeof activeTrackInstance.setLookdevMode === 'function') {
    try {
      activeTrackInstance.setLookdevMode(valid);
    } catch (err) {
      runtimeErrors.push(`setLookdevMode(${valid}): ${err?.message || err}`);
    }
  }

  renderOneFrame();
  syncHudState();
  return valid;
}

function setLookdevFx(enabled) {
  state.fxEnabled = Boolean(enabled);
  post.setFxEnabled(state.fxEnabled);
  if (state.fxEnabled) {
    post.setLookdevTuning(state.lookdevMode);
  }
  renderOneFrame();
  syncHudState();
  return state.fxEnabled;
}

function setHudVisible(visible) {
  state.hudVisible = Boolean(visible);
  hud.setVisible(state.hudVisible);
  return state.hudVisible;
}

// ============================================================================
// Dynamic 3-Track Loader (Zero Uncaught Errors, Graceful Standby, Clean Dispose)
// ============================================================================

function unmountActiveTrack() {
  studio.restoreCharacterOverrides();

  if (activeTrackInstance && typeof activeTrackInstance.dispose === 'function') {
    try {
      activeTrackInstance.dispose();
    } catch (err) {
      runtimeErrors.push(`track.dispose(): ${err?.message || err}`);
    }
  }
  activeTrackInstance = null;

  if (activeTrackGroup) {
    characterAnchor.remove(activeTrackGroup);
    disposeObjectTree(activeTrackGroup);
    activeTrackGroup = null;
  }

  state.geomStats = { triangles: 0, vertices: 0, meshes: 0, materials: 0 };
}

async function switchTrack(trackIdOrAlias, opts = {}) {
  const cfg = resolveTrackConfig(trackIdOrAlias);
  if (!cfg) {
    throw new Error(`Unknown track id: ${trackIdOrAlias}`);
  }

  const reqId = ++loadRequestCounter;
  const forceReload = Boolean(opts.forceReload);
  if (forceReload) {
    trackCacheVersions[cfg.id] = (trackCacheVersions[cfg.id] || 1) + 1;
  }

  state.activeTrack = cfg.id;
  state.trackStatus = 'loading';
  state.trackMeta = {
    id: cfg.id,
    name: cfg.name,
    shortLabel: cfg.shortLabel,
    paradigm: cfg.paradigm,
    model: cfg.model,
    technique: cfg.technique,
    notes: '',
  };
  state.standbyMessage = '';
  syncHudState();

  const loadTask = (async () => {
    const t0 = performance.now();
    unmountActiveTrack();

    const ver = trackCacheVersions[cfg.id] || 1;
    const modUrl = new URL(`${cfg.modulePath}?v=${ver}`, document.baseURI).href;
    const baseUrl = new URL(cfg.baseUrl, document.baseURI).href.replace(/\/$/, '');

    let mod;
    try {
      mod = await import(modUrl);
    } catch (_importErr) {
      if (reqId !== loadRequestCounter) return getStats();
      state.trackStatus = 'pending';
      state.loadTimeMs = Math.round(performance.now() - t0);
      state.standbyMessage = `${cfg.name} (${cfg.modulePath}) is not ready yet. Click Reload Track once its build finishes.`;
      studio.setStandbyVisible(true);
      syncHudState();
      renderOneFrame();
      return getStats();
    }

    if (reqId !== loadRequestCounter) return getStats();

    if (!mod || typeof mod.createTrack !== 'function') {
      state.trackStatus = 'error';
      state.standbyMessage = `${cfg.modulePath} did not export async function createTrack(ctx).`;
      runtimeErrors.push(state.standbyMessage);
      studio.setStandbyVisible(true);
      syncHudState();
      return getStats();
    }

    try {
      const ctx = {
        THREE,
        GLTFLoader,
        renderer,
        sharedShaders,
        baseUrl,
        scene,
        camera,
        maxAnisotropy: sharedShaders.maxAnisotropy,
      };

      const instance = await mod.createTrack(ctx);
      if (reqId !== loadRequestCounter) {
        instance?.dispose?.();
        return getStats();
      }

      if (!instance || !instance.group) {
        throw new Error(`Track ${cfg.id} createTrack() returned no Three.js group.`);
      }

      // Non-destructive anisotropy + shadow hygiene across track meshes
      instance.group.traverse((obj) => {
        if (!obj.isMesh) return;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        let isTransparentOverlay = false;
        for (let i = 0; i < mats.length; i++) {
          const m = mats[i];
          if (!m) continue;
          if (m.transparent && (m.alphaTest || 0) <= 0.0) isTransparentOverlay = true;
          for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
            const tex = m[key];
            if (tex && tex.isTexture) {
              tex.anisotropy = Math.max(tex.anisotropy || 1, sharedShaders.maxAnisotropy);
            }
          }
        }
        if (obj.userData?.noShadow !== true && !isTransparentOverlay) {
          obj.castShadow = true;
          obj.receiveShadow = true;
        }
      });

      activeTrackInstance = instance;
      activeTrackGroup = instance.group;
      characterAnchor.add(activeTrackGroup);
      studio.setStandbyVisible(false);

      // Apply current lookdev mode cleanly (handles CLAY / WIREFRAME / SSS_INSPECTOR / MIAMI_DUSK)
      studio.onCharacterMounted(activeTrackGroup);
      instance.setLookdevMode?.(state.lookdevMode);

      const meta = typeof instance.getMeta === 'function' ? instance.getMeta() : {};
      state.trackMeta = {
        ...state.trackMeta,
        ...meta,
      };
      state.geomStats = countSceneGeometry(activeTrackGroup);
      state.loadTimeMs = Math.round(performance.now() - t0);
      state.trackStatus = 'ready';
      state.standbyMessage = '';

      // Warm up shader compilation + render 2 clean frames so textures/AO settle
      renderOneFrame();
      syncHudState();
      return getStats();
    } catch (err) {
      if (reqId !== loadRequestCounter) return getStats();
      const msg = err?.message || String(err);
      runtimeErrors.push(`Track ${cfg.id}: ${msg}`);
      state.trackStatus = 'error';
      state.standbyMessage = `Failed to initialize ${cfg.name}: ${msg}`;
      studio.setStandbyVisible(true);
      syncHudState();
      return getStats();
    }
  })();

  currentLoadPromise = loadTask;
  return loadTask;
}

// ============================================================================
// HUD Setup & Keyboard Shortcuts
// ============================================================================

const hud = createArenaHud(hudRootEl, {
  onSelectTrack: (id, opts) => {
    switchTrack(id, opts);
  },
  onReloadTrack: () => {
    switchTrack(state.activeTrack, { forceReload: true });
  },
  onSelectLookdev: (mode) => {
    setLookdevMode(mode);
  },
  onSelectCamera: (presetId, showcaseCut) => {
    setCameraPreset(presetId, { instant: false, showcaseCut });
  },
  onToggleShowcaseCut: () => {
    if (state.showcaseCut) {
      state.showcaseCut = false;
      state.turntableRunning = false;
      syncHudState();
    } else {
      setCameraPreset('TURNTABLE', { showcaseCut: true });
    }
  },
  onToggleFx: () => {
    setLookdevFx(!state.fxEnabled);
  },
});

function syncHudState() {
  hud.updateState(state);
}

window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;

  if (e.key === 'Escape' && hud.isModalOpen()) {
    hud.closeModal();
    return;
  }

  const lower = e.key.toLowerCase();
  if (lower === '1') switchTrack('track1');
  else if (lower === '2') switchTrack('track2');
  else if (lower === '3') switchTrack('track3');
  else if (lower === 'q') setLookdevMode('CREAM_STUDIO');
  else if (lower === 'w') setLookdevMode('NEUTRAL_GREY');
  else if (lower === 'e') setLookdevMode('MIAMI_DUSK');
  else if (lower === 'r') setLookdevMode('CLAY');
  else if (lower === 't') setLookdevMode('WIREFRAME');
  else if (lower === 'y') setLookdevMode('SSS_INSPECTOR');
  else if (lower === 'x') setLookdevFx(!state.fxEnabled);
  else if (lower === 'h') hud.toggleChromeCollapsed();
  else if (e.code === 'Space') {
    e.preventDefault();
    if (state.turntableRunning) {
      state.turntableRunning = false;
      syncHudState();
    } else {
      setCameraPreset('TURNTABLE', { showcaseCut: state.showcaseCut });
    }
  }
});

// ============================================================================
// Render Loop, Telemetry & Resize Handling
// ============================================================================

let lastFrameMs = performance.now();
let elapsedSec = 0;
let fpsEma = 60.0;
let lastHudTickMs = 0;
let renderedFrameCount = 0;

function renderOneFrame() {
  post.composer.render();
  renderedFrameCount++;
}

function getStats() {
  return {
    fps: Math.round(fpsEma * 10) / 10,
    triangles: state.geomStats.triangles,
    vertices: state.geomStats.vertices,
    drawCalls: post.getSceneDrawCalls() || renderer.info.render.calls,
    meshes: state.geomStats.meshes,
    materials: state.geomStats.materials,
    loadTimeMs: state.loadTimeMs,
    activeTrack: state.activeTrack,
    trackStatus: state.trackStatus,
    trackMeta: state.trackMeta,
    lookdevMode: state.lookdevMode,
    cameraPreset: state.cameraPreset,
    fxEnabled: state.fxEnabled,
    hudVisible: state.hudVisible,
    errors: [...runtimeErrors],
  };
}

async function waitReady() {
  await currentLoadPromise;
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  return getStats();
}

function animate(nowMs) {
  requestAnimationFrame(animate);

  const rawDt = (nowMs - lastFrameMs) * 0.001;
  lastFrameMs = nowMs;
  const dt = Math.min(Math.max(rawDt, 0.0001), 0.1);
  elapsedSec += dt;

  // Exponential moving average FPS (smooth, locked-60 accurate)
  if (rawDt > 0.0005 && rawDt < 0.5) {
    const instFps = Math.min(240, 1.0 / rawDt);
    fpsEma = fpsEma * 0.9 + instFps * 0.1;
  }

  // Smooth interactive camera transition
  if (camTween.active) {
    camTween.elapsed += dt;
    const t = smoothstep(0.0, camTween.duration, camTween.elapsed);
    camera.position.lerpVectors(camTween.startPos, camTween.endPos, t);
    controls.target.lerpVectors(camTween.startTarget, camTween.endTarget, t);
    const nextFov = camTween.startFov + (camTween.endFov - camTween.startFov) * t;
    if (Math.abs(camera.fov - nextFov) > 1e-4) {
      camera.fov = nextFov;
      camera.updateProjectionMatrix();
    }
    if (camTween.elapsed >= camTween.duration) {
      camTween.active = false;
    }
  } else if (state.turntableRunning) {
    state.turntableTime += dt;
    const pose = evaluateTurntablePose(state.turntableTime, state.showcaseCut);
    camera.position.copy(pose.pos);
    controls.target.copy(pose.target);
    if (Math.abs(camera.fov - pose.fov) > 1e-4) {
      camera.fov = pose.fov;
      camera.updateProjectionMatrix();
    }
  }

  controls.update();

  // Live real-time character idle life (breathing, blinking, gaze, hair sway)
  if (!state.turntableDeterministic && activeTrackInstance && typeof activeTrackInstance.update === 'function') {
    try {
      activeTrackInstance.update(dt, elapsedSec, {
        lookdevMode: state.lookdevMode,
        cameraPreset: state.cameraPreset,
        deterministic: false,
      });
    } catch (err) {
      if (runtimeErrors.length < 20) {
        runtimeErrors.push(`track.update(): ${err?.message || err}`);
      }
    }
  }

  renderOneFrame();

  if (nowMs - lastHudTickMs > 180) {
    lastHudTickMs = nowMs;
    hud.updateTelemetry(getStats());
  }
}

window.addEventListener('resize', () => {
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h);
  post.resize(w, h);
});

// ============================================================================
// Expose Deterministic QA API: window.__LEONIDA_V3__
// ============================================================================

window.__LEONIDA_V3__ = Object.freeze({
  version: ARENA_VERSION,
  tracks: TRACKS,
  lookdevModes: LOOKDEV_MODES,
  cameraPresets: CAMERA_PRESETS,
  switchTrack,
  setLookdevMode,
  setCameraPreset,
  setCameraPose,
  setHudVisible,
  setLookdevFx,
  setTurntableTime,
  getStats,
  waitReady,
  // Helper for shader inspection / unit verification
  sharedShaders,
});

// ============================================================================
// Initial Query-Param Configuration & Startup
// ============================================================================

const params = new URLSearchParams(window.location.search);
const initMode = params.get('mode');
const initCam = params.get('cam');
const initFx = params.get('fx');
const initHud = params.get('hud');
const initTrack = params.get('track');

if (initFx === '0' || initFx === 'false') {
  setLookdevFx(false);
}
if (initHud === '0' || initHud === 'false') {
  setHudVisible(false);
}
if (initMode) {
  setLookdevMode(initMode);
} else {
  setLookdevMode('CREAM_STUDIO');
}
if (initCam) {
  setCameraPreset(initCam, { instant: true });
} else {
  setCameraPreset('FRONT_FULL', { instant: true });
}

if (initTrack && initTrack.toLowerCase() === 'none') {
  state.activeTrack = 'track1';
  state.trackStatus = 'standby';
  state.trackMeta = {
    id: 'standby',
    name: 'Leonida V3 Studio Arena',
    paradigm: 'Clean Studio Standby',
    model: 'Shared WebGL2 / AgX Engine',
    technique: 'Penner SSS · Hill RNM · Marschner Hair · Heitz GGX · Charlie Sheen · Multi-Bounce GTAO',
  };
  studio.setStandbyVisible(true);
  syncHudState();
} else {
  const firstTrack = initTrack && resolveTrackConfig(initTrack) ? initTrack : 'track1';
  switchTrack(firstTrack);
}

requestAnimationFrame(animate);
