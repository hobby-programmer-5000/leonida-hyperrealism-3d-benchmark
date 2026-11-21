import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

import { VIEW_MODES, CAMERA_PRESETS, SHOWCASE_DURATION_SEC } from './config.js';
import { createViceCityWorld } from './world/viceCityScene.js';
import { createCameraAndRecorder } from './cinema/cameraAndRecorder.js';
import { createGlbHeadLoader } from './cinema/glbHeadLoader.js';
import { createLuciaCharacter } from './character/luciaGeometry.js';

const runtimeErrors = [];

window.addEventListener('error', (event) => {
  const msg = event?.message || String(event?.error || 'Unknown error');
  runtimeErrors.push(msg);
});

window.addEventListener('unhandledrejection', (event) => {
  const reason = event?.reason;
  const msg = reason?.message || String(reason || 'Unhandled promise rejection');
  runtimeErrors.push(msg);
});

function formatCompactCount(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function formatRecTime(sec) {
  const s = Math.max(0, Math.min(SHOWCASE_DURATION_SEC, sec));
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  const secStr = rem < 10 ? `0${rem.toFixed(1)}` : rem.toFixed(1);
  return `${String(mins).padStart(2, '0')}:${secStr}`;
}

function measureObjectGeometry(object3D) {
  let triangles = 0;
  let vertices = 0;
  let meshes = 0;
  object3D.traverse((child) => {
    if (child.isMesh && child.geometry) {
      meshes += 1;
      const geo = child.geometry;
      const pos = geo.attributes?.position;
      if (pos) {
        vertices += pos.count;
        if (geo.index) {
          triangles += Math.floor(geo.index.count / 3);
        } else {
          triangles += Math.floor(pos.count / 3);
        }
      }
    }
  });
  return { triangles, vertices, meshes };
}

function initShowcase() {
  const container = document.getElementById('viewport');
  const width = container.clientWidth || window.innerWidth;
  const height = container.clientHeight || window.innerHeight;

  // ---- WebGLRenderer ----
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  container.appendChild(renderer.domElement);

  // ---- Scene & Camera ----
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, width / height, 0.05, 220);

  // ---- Post-Processing Pipeline (HalfFloat MSAA + Selective UnrealBloom + OutputPass) ----
  const msaaSamples = renderer.capabilities.isWebGL2 ? 4 : 0;
  const renderTarget = new THREE.WebGLRenderTarget(width, height, {
    type: THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    samples: msaaSamples,
  });

  const composer = new EffectComposer(renderer, renderTarget);
  composer.setPixelRatio(renderer.getPixelRatio());
  composer.setSize(width, height);

  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(width, height),
    0.26, // strength
    0.42, // radius
    1.08  // threshold: strictly HDR emissive neon signs/headlights/LEDs; never skin or tank top
  );
  composer.addPass(bloomPass);

  // OutputPass at the end applies ACES Filmic tone mapping & linear->sRGB color space conversion
  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  // ---- World & Character ----
  const world = createViceCityWorld(scene, renderer);
  const lucia = createLuciaCharacter();
  if (lucia && lucia.root) {
    scene.add(lucia.root);
  }

  // Dynamic geometry stats (updated immediately when custom .GLB head is mounted or restored)
  const charStats = { triangles: 0, vertices: 0, meshes: 0 };

  // ---- HUD DOM References ----
  const hudEl = document.getElementById('hud');
  const showHudPill = document.getElementById('show-hud-pill');
  const statFpsEl = document.getElementById('stat-fps');
  const statTrisEl = document.getElementById('stat-tris');
  const statVertsEl = document.getElementById('stat-verts');
  const activeModeTagEl = document.getElementById('active-mode-tag');
  const modeButtons = Array.from(document.querySelectorAll('#mode-buttons [data-mode]'));
  const cameraButtons = Array.from(document.querySelectorAll('#camera-buttons [data-preset]'));
  const btnAutoRotate = document.getElementById('btn-autorotate');
  const btnReset = document.getElementById('btn-reset');
  const btnHideHud = document.getElementById('btn-hide-hud');
  const btnRecord = document.getElementById('btn-record');
  const btnRecordLabel = document.getElementById('btn-record-label');
  const recBadge = document.getElementById('rec-badge');
  const recTimerText = document.getElementById('rec-timer-text');
  const recStatusNote = document.getElementById('rec-status-note');
  const scrubber = document.getElementById('cinematic-scrubber');
  const scrubberAct = document.getElementById('scrubber-act');
  const scrubberTime = document.getElementById('scrubber-time');

  // Collapsible .GLB Head Mesh Swapper HUD elements
  const btnGlbToggle = document.getElementById('btn-glb-toggle');
  const glbChevron = document.getElementById('glb-chevron');
  const glbDrawer = document.getElementById('glb-drawer');
  const glbActiveName = document.getElementById('glb-active-name');
  const glbFileInput = document.getElementById('glb-file-input');
  const btnGlbLoad = document.getElementById('btn-glb-load');
  const glbScaleInput = document.getElementById('glb-scale');
  const glbOffsetYInput = document.getElementById('glb-offset-y');
  const glbOffsetZInput = document.getElementById('glb-offset-z');
  const glbYawInput = document.getElementById('glb-yaw');
  const glbValScale = document.getElementById('glb-val-scale');
  const glbValY = document.getElementById('glb-val-y');
  const glbValZ = document.getElementById('glb-val-z');
  const glbValYaw = document.getElementById('glb-val-yaw');
  const glbHideHairInput = document.getElementById('glb-hide-hair');
  const btnGlbRestore = document.getElementById('btn-glb-restore');
  const glbStatusNote = document.getElementById('glb-status-note');
  const glbDropzone = document.getElementById('glb-dropzone');

  function refreshCharStats() {
    const reported = typeof lucia?.getStats === 'function' ? lucia.getStats() : null;
    const measured = !reported && lucia?.root ? measureObjectGeometry(lucia.root) : null;
    charStats.triangles = reported?.triangles ?? measured?.triangles ?? 0;
    charStats.vertices = reported?.vertices ?? measured?.vertices ?? 0;
    charStats.meshes = reported?.meshes ?? measured?.meshes ?? 0;
    statTrisEl.textContent = `${formatCompactCount(charStats.triangles)} TRIS`;
    statVertsEl.textContent = `${formatCompactCount(charStats.vertices)} VERTS`;
  }

  refreshCharStats();

  let currentViewMode = VIEW_MODES.VICE_NEON;
  let hudVisible = true;
  let currentFps = 60;
  let elapsedSec = 0;

  // ---- Camera Director & 60fps Video Recorder ----
  const director = createCameraAndRecorder({
    camera,
    renderer,
    onStateChange: syncHudFromDirector,
  });

  function syncHudFromDirector(state) {
    cameraButtons.forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.preset === state.preset);
    });
    btnAutoRotate.classList.toggle('active', state.autoRotate);

    if (state.recording) {
      btnRecord.classList.add('recording');
      btnRecordLabel.textContent = '■ Stop Recording';
      recBadge.classList.add('visible');
      recTimerText.textContent = `REC ${formatRecTime(state.cinematicTime)} / ${formatRecTime(SHOWCASE_DURATION_SEC)}`;
    } else {
      btnRecord.classList.remove('recording');
      btnRecordLabel.textContent = '● Record 26s Video (.webm)';
      recBadge.classList.remove('visible');
    }

    if (state.recordingError) {
      recStatusNote.textContent = state.recordingError;
      recStatusNote.classList.add('visible');
    } else {
      recStatusNote.textContent = '';
      recStatusNote.classList.remove('visible');
    }

    scrubber.value = state.cinematicTime.toFixed(2);
    scrubberAct.textContent = state.cinematicActLabel;
    scrubberTime.textContent = `${state.cinematicTime.toFixed(1)}s / ${SHOWCASE_DURATION_SEC.toFixed(1)}s`;
  }

  function renderSingleFrame(deltaSec = 0) {
    elapsedSec += deltaSec;
    director.update(deltaSec);
    world.update(elapsedSec, deltaSec);
    if (typeof lucia?.update === 'function') {
      lucia.update(elapsedSec, deltaSec, camera.position);
    }
    composer.render();
  }

  function setViewMode(mode) {
    if (!VIEW_MODES[mode]) return false;
    currentViewMode = mode;

    world.setViewMode(mode);
    if (typeof lucia?.setViewMode === 'function') {
      lucia.setViewMode(mode);
    }

    // Selective bloom tuning per backdrop so bright studio mode stays crisp
    if (mode === VIEW_MODES.VICE_NEON) {
      bloomPass.enabled = true;
      bloomPass.threshold = 1.08;
      bloomPass.strength = 0.26;
      bloomPass.radius = 0.42;
      renderer.toneMappingExposure = 1.06;
    } else if (mode === VIEW_MODES.CREAM_STUDIO) {
      bloomPass.enabled = false;
      renderer.toneMappingExposure = 0.94;
    } else if (mode === VIEW_MODES.CLAY) {
      bloomPass.enabled = false;
      renderer.toneMappingExposure = 1.04;
    } else if (mode === VIEW_MODES.WIREFRAME) {
      bloomPass.enabled = true;
      bloomPass.threshold = 0.90;
      bloomPass.strength = 0.20;
      bloomPass.radius = 0.35;
      renderer.toneMappingExposure = 1.05;
    } else if (mode === VIEW_MODES.SSS_INSPECTOR) {
      bloomPass.enabled = true;
      bloomPass.threshold = 1.02;
      bloomPass.strength = 0.20;
      bloomPass.radius = 0.38;
      renderer.toneMappingExposure = 1.06;
    }

    document.body.classList.toggle('theme-light', mode === VIEW_MODES.CREAM_STUDIO);
    activeModeTagEl.textContent = mode;
    modeButtons.forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.mode === mode);
    });

    renderSingleFrame(0);
    return true;
  }

  function setHudVisible(visible) {
    hudVisible = Boolean(visible);
    hudEl.classList.toggle('hud-hidden', !hudVisible);
    showHudPill.classList.toggle('visible', !hudVisible);
  }

  // ---- HUD Event Wiring ----
  modeButtons.forEach((btn) => {
    btn.addEventListener('click', () => setViewMode(btn.dataset.mode));
  });

  cameraButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      director.setCameraPreset(btn.dataset.preset, { instant: false });
    });
  });

  btnAutoRotate.addEventListener('click', () => {
    const state = director.getState();
    director.setAutoRotate(!state.autoRotate);
  });

  btnReset.addEventListener('click', () => {
    director.resetView();
  });

  btnHideHud.addEventListener('click', () => setHudVisible(false));
  showHudPill.addEventListener('click', () => setHudVisible(true));

  btnRecord.addEventListener('click', () => {
    const state = director.getState();
    if (state.recording) {
      director.stopRecording();
    } else {
      director.startRecording26s();
    }
  });

  scrubber.addEventListener('input', () => {
    const sec = parseFloat(scrubber.value);
    director.setCinematicTime(sec, { pause: true });
    renderSingleFrame(0);
  });

  // ---- Extension ②: Blender / MetaHuman .GLB Head Mesh Swapper ----
  let activeHeadFilename = 'Procedural Sculpt';

  function setGlbStatus(msg, isError = false) {
    if (!glbStatusNote) return;
    if (!msg) {
      glbStatusNote.textContent = '';
      glbStatusNote.classList.remove('visible');
      return;
    }
    glbStatusNote.textContent = msg;
    glbStatusNote.style.color = isError ? '#ff9ab8' : '';
    glbStatusNote.classList.add('visible');
  }

  function readGlbSliderTransform() {
    const scale = parseFloat(glbScaleInput?.value || '1');
    const offsetY = parseFloat(glbOffsetYInput?.value || '0');
    const offsetZ = parseFloat(glbOffsetZInput?.value || '0');
    const yawDeg = parseFloat(glbYawInput?.value || '0');
    const hideHair = glbHideHairInput ? Boolean(glbHideHairInput.checked) : true;
    return {
      scale,
      offsetY,
      offsetZ,
      rotY: (yawDeg * Math.PI) / 180,
      hideHair,
    };
  }

  function syncGlbControlsFromInfo(info) {
    if (!info) return;
    const isCustom = info.headMode === 'CUSTOM_GLB' && Boolean(info.hasCustomHead);
    const label = isCustom ? activeHeadFilename : 'Procedural Sculpt';
    if (glbActiveName) {
      glbActiveName.textContent = label;
      glbActiveName.title = label;
    }
    if (btnGlbRestore) {
      btnGlbRestore.disabled = !isCustom;
    }
    const tf = info.transform || {};
    if (typeof tf.scale === 'number' && glbScaleInput) {
      glbScaleInput.value = tf.scale.toFixed(2);
      glbValScale.textContent = tf.scale.toFixed(2);
    }
    if (typeof tf.offsetY === 'number' && glbOffsetYInput) {
      glbOffsetYInput.value = tf.offsetY.toFixed(3);
      glbValY.textContent = tf.offsetY.toFixed(3);
    }
    if (typeof tf.offsetZ === 'number' && glbOffsetZInput) {
      glbOffsetZInput.value = tf.offsetZ.toFixed(3);
      glbValZ.textContent = tf.offsetZ.toFixed(3);
    }
    if (typeof tf.rotY === 'number' && glbYawInput) {
      const deg = Math.round((tf.rotY * 180) / Math.PI);
      glbYawInput.value = String(deg);
      glbValYaw.textContent = `${deg}°`;
    }
    if (typeof info.hideHair === 'boolean' && glbHideHairInput) {
      glbHideHairInput.checked = info.hideHair;
    }
  }

  function mountLoadedHeadPayload(payload) {
    if (!lucia || typeof lucia.mountCustomHead !== 'function') {
      const errMsg = 'Character module does not expose mountCustomHead().';
      setGlbStatus(errMsg, true);
      throw new Error(errMsg);
    }
    const baseOpts = readGlbSliderTransform();
    const mergedOpts = {
      autoFit: true,
      ...baseOpts,
      ...(payload.options || {}),
    };
    activeHeadFilename = payload.filename || 'custom_head.glb';
    const result = lucia.mountCustomHead(payload.scene, mergedOpts);
    if (typeof lucia.setViewMode === 'function') {
      lucia.setViewMode(currentViewMode);
    }
    refreshCharStats();
    syncGlbControlsFromInfo(typeof lucia.getHeadInfo === 'function' ? lucia.getHeadInfo() : null);
    setGlbStatus(`Mounted ${activeHeadFilename} (${formatCompactCount(result?.triangles ?? 0)} tris)`, false);
    renderSingleFrame(0);
    return result;
  }

  const glbLoader = createGlbHeadLoader({
    onError(msg) {
      setGlbStatus(msg, true);
    },
  });

  if (btnGlbToggle && glbDrawer) {
    btnGlbToggle.addEventListener('click', () => {
      const willOpen = glbDrawer.hidden;
      glbDrawer.hidden = !willOpen;
      btnGlbToggle.setAttribute('aria-expanded', String(willOpen));
      if (glbChevron) {
        glbChevron.textContent = willOpen ? '▾' : '▸';
      }
    });
  }

  if (btnGlbLoad && glbFileInput) {
    btnGlbLoad.addEventListener('click', () => glbFileInput.click());
  }

  // Load & mount helper for UI file-input and drag-and-drop paths
  const handleFileOrDrop = async (file) => {
    const payload = await glbLoader.loadFromFile(file, readGlbSliderTransform());
    if (payload) {
      mountLoadedHeadPayload(payload);
    }
  };

  if (glbFileInput) {
    glbFileInput.addEventListener('change', async () => {
      const file = glbFileInput.files && glbFileInput.files[0];
      if (!file) return;
      try {
        await handleFileOrDrop(file);
      } catch {
        // Error surfaced in HUD status
      } finally {
        glbFileInput.value = '';
      }
    });
  }

  // Drag-and-drop .GLB anywhere onto window / viewport
  let dropDepth = 0;
  const hasDraggedFiles = (ev) => Boolean(ev.dataTransfer?.types && Array.from(ev.dataTransfer.types).includes('Files'));
  window.addEventListener('dragenter', (ev) => {
    if (!hasDraggedFiles(ev)) return;
    ev.preventDefault();
    dropDepth += 1;
    glbDropzone?.classList.add('visible');
  });
  window.addEventListener('dragover', (ev) => {
    if (!hasDraggedFiles(ev)) return;
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = 'copy';
    glbDropzone?.classList.add('visible');
  });
  window.addEventListener('dragleave', (ev) => {
    if (!hasDraggedFiles(ev)) return;
    ev.preventDefault();
    dropDepth = Math.max(0, dropDepth - 1);
    if (dropDepth === 0) glbDropzone?.classList.remove('visible');
  });
  window.addEventListener('drop', async (ev) => {
    if (!hasDraggedFiles(ev)) return;
    ev.preventDefault();
    dropDepth = 0;
    glbDropzone?.classList.remove('visible');
    const files = ev.dataTransfer?.files;
    if (!files || files.length === 0) return;
    const match = Array.from(files).find((f) => /\.(glb|gltf)$/i.test(f.name)) || files[0];
    try {
      await handleFileOrDrop(match);
    } catch {
      // Error surfaced in HUD status
    }
  });

  function applyLiveGlbTransform(opts) {
    if (!lucia || typeof lucia.updateCustomHeadTransform !== 'function') return null;
    const res = lucia.updateCustomHeadTransform(opts);
    syncGlbControlsFromInfo(typeof lucia.getHeadInfo === 'function' ? lucia.getHeadInfo() : null);
    renderSingleFrame(0);
    return res;
  }

  function onGlbControlInput() {
    const tf = readGlbSliderTransform();
    if (glbValScale) glbValScale.textContent = tf.scale.toFixed(2);
    if (glbValY) glbValY.textContent = tf.offsetY.toFixed(3);
    if (glbValZ) glbValZ.textContent = tf.offsetZ.toFixed(3);
    if (glbValYaw) glbValYaw.textContent = `${Math.round((tf.rotY * 180) / Math.PI)}°`;
    applyLiveGlbTransform(tf);
  }

  [glbScaleInput, glbOffsetYInput, glbOffsetZInput, glbYawInput].forEach((el) => {
    el?.addEventListener('input', onGlbControlInput);
  });
  glbHideHairInput?.addEventListener('change', onGlbControlInput);

  function restoreProceduralHeadUI() {
    if (!lucia || typeof lucia.restoreProceduralHead !== 'function') return null;
    const res = lucia.restoreProceduralHead();
    activeHeadFilename = 'Procedural Sculpt';
    if (typeof lucia.setViewMode === 'function') {
      lucia.setViewMode(currentViewMode);
    }
    refreshCharStats();
    syncGlbControlsFromInfo(typeof lucia.getHeadInfo === 'function' ? lucia.getHeadInfo() : null);
    setGlbStatus('', false);
    renderSingleFrame(0);
    return res;
  }

  btnGlbRestore?.addEventListener('click', restoreProceduralHeadUI);
  syncGlbControlsFromInfo(typeof lucia?.getHeadInfo === 'function' ? lucia.getHeadInfo() : null);

  // Keyboard shortcuts
  const presetOrder = Object.keys(CAMERA_PRESETS);
  window.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key === 'h' || e.key === 'H') {
      setHudVisible(!hudVisible);
    } else if (e.key === 'r' || e.key === 'R') {
      director.resetView();
    } else if (e.key >= '1' && e.key <= '6') {
      const idx = Number(e.key) - 1;
      if (presetOrder[idx]) {
        director.setCameraPreset(presetOrder[idx], { instant: false });
      }
    }
  });

  // ---- Resize Handling ----
  function handleResize() {
    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    composer.setPixelRatio(renderer.getPixelRatio());
    composer.setSize(w, h);
    bloomPass.resolution.set(w, h);
  }
  window.addEventListener('resize', handleResize);

  // ---- Deterministic Verification API (window.__GTA6_SHOWCASE__) ----
  const api = {
    ready: false,
    setViewMode(mode) {
      return setViewMode(mode);
    },
    setCameraPreset(presetId, options = {}) {
      const ok = director.setCameraPreset(presetId, options);
      if (ok && options?.instant) {
        renderSingleFrame(0);
      }
      return ok;
    },
    setCinematicTime(sec) {
      const clamped = director.setCinematicTime(sec, { pause: true });
      renderSingleFrame(0);
      return clamped;
    },
    setHudVisible(bool) {
      setHudVisible(bool);
      return hudVisible;
    },
    startRecording26s() {
      return director.startRecording26s();
    },
    stopRecording() {
      return director.stopRecording();
    },
    async loadCustomHeadFromUrl(url, opts = {}) {
      const payload = await glbLoader.loadFromUrl(url, opts);
      return mountLoadedHeadPayload(payload);
    },
    async loadCustomHeadFromBuffer(buf, name = 'custom_head.glb', opts = {}) {
      const payload = await glbLoader.loadFromArrayBuffer(buf, name, opts);
      return mountLoadedHeadPayload(payload);
    },
    updateCustomHeadTransform(opts = {}) {
      return applyLiveGlbTransform(opts);
    },
    restoreProceduralHead() {
      return restoreProceduralHeadUI();
    },
    getHeadInfo() {
      if (typeof lucia?.getHeadInfo === 'function') {
        return {
          ...lucia.getHeadInfo(),
          filename: activeHeadFilename,
        };
      }
      return {
        headMode: 'PROCEDURAL',
        hasCustomHead: false,
        hideHair: false,
        filename: 'Procedural Sculpt',
        transform: { scale: 1, offsetY: 0, offsetZ: 0, rotY: 0 },
      };
    },
    getStats() {
      const dirState = director.getState();
      return {
        fps: Math.round(currentFps),
        triangles: charStats.triangles,
        vertices: charStats.vertices,
        meshes: charStats.meshes,
        viewMode: currentViewMode,
        preset: dirState.preset,
        recording: dirState.recording,
        errors: [...runtimeErrors],
      };
    },
  };
  window.__GTA6_SHOWCASE__ = api;

  // Apply initial view mode & render first crisp frame immediately
  setViewMode(VIEW_MODES.VICE_NEON);
  syncHudFromDirector(director.getState());
  renderSingleFrame(0);
  api.ready = true;

  // ---- 60fps Main Animation Loop ----
  let lastNow = performance.now();
  let fpsFrameCount = 0;
  let fpsAccumMs = 0;

  function animate(now) {
    requestAnimationFrame(animate);

    const deltaMs = Math.min(now - lastNow, 100);
    lastNow = now;
    const deltaSec = deltaMs / 1000;

    renderSingleFrame(deltaSec);

    // Update live HUD telemetry & timeline scrubber
    fpsFrameCount += 1;
    fpsAccumMs += deltaMs;
    if (fpsAccumMs >= 350) {
      currentFps = (fpsFrameCount * 1000) / fpsAccumMs;
      statFpsEl.textContent = `${Math.round(currentFps)} FPS`;
      fpsFrameCount = 0;
      fpsAccumMs = 0;
    }

    const dirState = director.getState();
    if (dirState.cinematicPlaying || dirState.recording) {
      scrubber.value = dirState.cinematicTime.toFixed(2);
      scrubberAct.textContent = dirState.cinematicActLabel;
      scrubberTime.textContent = `${dirState.cinematicTime.toFixed(1)}s / ${SHOWCASE_DURATION_SEC.toFixed(1)}s`;
      if (dirState.recording) {
        recTimerText.textContent = `REC ${formatRecTime(dirState.cinematicTime)} / ${formatRecTime(SHOWCASE_DURATION_SEC)}`;
      }
    }
  }

  requestAnimationFrame(animate);
}

try {
  initShowcase();
} catch (err) {
  runtimeErrors.push(err?.message || String(err));
  console.error('[GTA6 Showcase Init Error]', err);
}
