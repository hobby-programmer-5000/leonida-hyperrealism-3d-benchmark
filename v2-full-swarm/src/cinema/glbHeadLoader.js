/**
 * Leonida v2 — Local GLTFLoader + DRACOLoader Pipeline & Custom Head Mesh (.GLB) Swapper
 * 100% local asset loading (zero CDN dependency).
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

export const LOCAL_DRACO_PATH = './node_modules/three/examples/jsm/libs/draco/gltf/';

export const DEFAULT_HEAD_TRANSFORM = Object.freeze({
  scale: 1.0,
  offsetX: 0.0,
  offsetY: 0.0,
  offsetZ: 0.0,
  rotY: 0.0,
  skinMatch: false,
});

/**
 * Creates a single shared GLTFLoader pre-configured with local Three.js Draco decoder.
 */
export function createSharedGltfLoader() {
  const dracoLoader = new DRACOLoader();
  dracoLoader.setDecoderPath(LOCAL_DRACO_PATH);
  dracoLoader.preload();

  const gltfLoader = new GLTFLoader();
  gltfLoader.setDRACOLoader(dracoLoader);

  return {
    gltfLoader,
    dracoLoader,
    dispose() {
      dracoLoader.dispose();
    },
  };
}

function toExactArrayBuffer(input) {
  if (input instanceof ArrayBuffer) {
    return input;
  }
  if (ArrayBuffer.isView(input)) {
    return input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength);
  }
  if (typeof input === 'string') {
    // Support raw JSON .gltf text if passed directly
    return input;
  }
  throw new Error('Expected an ArrayBuffer, TypedArray, or glTF JSON string.');
}

function measureSceneStats(root) {
  let meshes = 0;
  let vertices = 0;
  let triangles = 0;

  root.updateMatrixWorld(true);
  const box = new THREE.Box3();

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    meshes += 1;
    const geom = obj.geometry;
    const pos = geom.attributes?.position;
    if (pos) {
      vertices += pos.count;
      if (geom.index) {
        triangles += Math.floor(geom.index.count / 3);
      } else {
        triangles += Math.floor(pos.count / 3);
      }
    }
    obj.castShadow = true;
    obj.receiveShadow = true;
    box.expandByObject(obj);
  });

  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  if (!box.isEmpty()) {
    box.getSize(size);
    box.getCenter(center);
  }

  return {
    meshes,
    vertices,
    triangles,
    bounds: {
      size: [size.x, size.y, size.z],
      center: [center.x, center.y, center.z],
    },
  };
}

/**
 * Parses a local .glb / .gltf buffer into a validated Three.js scene ready for head mounting.
 */
export function parseCustomHeadBuffer(gltfLoader, rawBuffer, filename = 'custom_head.glb') {
  const data = toExactArrayBuffer(rawBuffer);

  return new Promise((resolve, reject) => {
    try {
      gltfLoader.parse(
        data,
        '',
        (gltf) => {
          const root = gltf.scene || (gltf.scenes && gltf.scenes[0]);
          if (!root) {
            reject(new Error(`No scene found inside "${filename}".`));
            return;
          }
          const stats = measureSceneStats(root);
          if (stats.meshes === 0) {
            reject(new Error(`"${filename}" contains 0 renderable meshes.`));
            return;
          }
          root.name = `CustomHead_${filename.replace(/[^a-zA-Z0-9_.-]/g, '_')}`;
          resolve({
            scene: root,
            animations: gltf.animations || [],
            asset: gltf.asset || {},
            filename,
            stats,
          });
        },
        (err) => {
          reject(err instanceof Error ? err : new Error(String(err || `Failed to parse ${filename}`)));
        },
      );
    } catch (syncErr) {
      reject(syncErr instanceof Error ? syncErr : new Error(String(syncErr)));
    }
  });
}

export async function parseCustomHeadFile(gltfLoader, file) {
  if (!file) {
    throw new Error('No file provided.');
  }
  const lower = (file.name || '').toLowerCase();
  if (!lower.endsWith('.glb') && !lower.endsWith('.gltf')) {
    throw new Error(`Unsupported file "${file.name}". Please drop a .glb or .gltf mesh.`);
  }
  const buffer = await file.arrayBuffer();
  return parseCustomHeadBuffer(gltfLoader, buffer, file.name);
}

/**
 * Wires the collapsible HEAD MESH (.GLB) drawer, file picker, drag-and-drop viewport
 * overlay, and real-time transform sliders to the character head mount callbacks.
 */
export function bindHeadSwapperUI({
  drawerEl,
  toggleBtnEl,
  fileInputEl,
  chooseBtnEl,
  restoreBtnEl,
  resetBtnEl,
  statusEl,
  metaEl,
  sliders,
  dropZoneEl,
  viewportEl,
  onLoadBuffer,
  onUpdateTransform,
  onRestore,
  getHeadInfo,
}) {
  const currentTransform = { ...DEFAULT_HEAD_TRANSFORM };

  function setDrawerOpen(open) {
    if (!drawerEl || !toggleBtnEl) return;
    drawerEl.classList.toggle('is-open', open);
    toggleBtnEl.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function syncSlidersFromState(opts = currentTransform) {
    if (opts.scale !== undefined) currentTransform.scale = Number(opts.scale);
    if (opts.offsetX !== undefined) currentTransform.offsetX = Number(opts.offsetX);
    if (opts.offsetY !== undefined) currentTransform.offsetY = Number(opts.offsetY);
    if (opts.offsetZ !== undefined) currentTransform.offsetZ = Number(opts.offsetZ);
    if (opts.rotY !== undefined) currentTransform.rotY = Number(opts.rotY);
    else if (opts.rotationY !== undefined) currentTransform.rotY = Number(opts.rotationY);
    if (opts.skinMatch !== undefined) currentTransform.skinMatch = Boolean(opts.skinMatch);

    if (sliders.scale) {
      sliders.scale.value = String(currentTransform.scale);
      if (sliders.scaleVal) sliders.scaleVal.textContent = `${currentTransform.scale.toFixed(2)}×`;
    }
    if (sliders.offsetY) {
      sliders.offsetY.value = String(currentTransform.offsetY);
      if (sliders.offsetYVal) sliders.offsetYVal.textContent = `${(currentTransform.offsetY * 100).toFixed(1)}cm`;
    }
    if (sliders.offsetZ) {
      sliders.offsetZ.value = String(currentTransform.offsetZ);
      if (sliders.offsetZVal) sliders.offsetZVal.textContent = `${(currentTransform.offsetZ * 100).toFixed(1)}cm`;
    }
    if (sliders.rotY) {
      const deg = THREE.MathUtils.radToDeg(currentTransform.rotY);
      sliders.rotY.value = String(Math.round(deg));
      if (sliders.rotYVal) sliders.rotYVal.textContent = `${Math.round(deg)}°`;
    }
    if (sliders.skinMatch) {
      sliders.skinMatch.checked = currentTransform.skinMatch;
    }
  }

  function refreshStatus() {
    const info = typeof getHeadInfo === 'function' ? getHeadInfo() : null;
    const isCustom = Boolean(info && (info.mode === 'custom' || info.isCustom));
    if (statusEl) {
      statusEl.textContent = isCustom
        ? `Custom · ${info.name || info.filename || 'head.glb'}`
        : 'Leonida Sculpt (Default)';
      statusEl.classList.toggle('is-custom', isCustom);
    }
    if (metaEl) {
      if (isCustom && info?.triangles) {
        metaEl.textContent = `${info.triangles.toLocaleString()} tris · ${info.meshes || 1} mesh`;
      } else {
        metaEl.textContent = 'Drop .glb anywhere or browse local file';
      }
    }
    if (restoreBtnEl) {
      restoreBtnEl.disabled = !isCustom;
    }
    if (resetBtnEl) {
      resetBtnEl.disabled = !isCustom;
    }
    if (drawerEl) {
      drawerEl.classList.toggle('has-custom-head', isCustom);
    }
  }

  function emitTransform() {
    syncSlidersFromState(currentTransform);
    onUpdateTransform({
      ...currentTransform,
      rotationY: currentTransform.rotY,
    });
  }

  // Collapsed by default
  setDrawerOpen(false);
  syncSlidersFromState(DEFAULT_HEAD_TRANSFORM);
  refreshStatus();

  if (toggleBtnEl) {
    toggleBtnEl.addEventListener('click', () => {
      const next = !drawerEl.classList.contains('is-open');
      setDrawerOpen(next);
    });
  }

  if (chooseBtnEl && fileInputEl) {
    chooseBtnEl.addEventListener('click', () => fileInputEl.click());
    fileInputEl.addEventListener('change', async (ev) => {
      const file = ev.target.files?.[0];
      ev.target.value = '';
      if (!file) return;
      try {
        if (metaEl) metaEl.textContent = `Loading ${file.name}…`;
        const buf = await file.arrayBuffer();
        await onLoadBuffer(buf, file.name, { ...currentTransform });
        refreshStatus();
      } catch (err) {
        if (metaEl) metaEl.textContent = err.message || 'Failed to mount GLB head.';
      }
    });
  }

  if (sliders.scale) {
    sliders.scale.addEventListener('input', () => {
      currentTransform.scale = parseFloat(sliders.scale.value);
      emitTransform();
    });
  }
  if (sliders.offsetY) {
    sliders.offsetY.addEventListener('input', () => {
      currentTransform.offsetY = parseFloat(sliders.offsetY.value);
      emitTransform();
    });
  }
  if (sliders.offsetZ) {
    sliders.offsetZ.addEventListener('input', () => {
      currentTransform.offsetZ = parseFloat(sliders.offsetZ.value);
      emitTransform();
    });
  }
  if (sliders.rotY) {
    sliders.rotY.addEventListener('input', () => {
      currentTransform.rotY = THREE.MathUtils.degToRad(parseFloat(sliders.rotY.value));
      emitTransform();
    });
  }
  if (sliders.skinMatch) {
    sliders.skinMatch.addEventListener('change', () => {
      currentTransform.skinMatch = sliders.skinMatch.checked;
      emitTransform();
    });
  }

  if (resetBtnEl) {
    resetBtnEl.addEventListener('click', () => {
      Object.assign(currentTransform, DEFAULT_HEAD_TRANSFORM);
      emitTransform();
    });
  }

  if (restoreBtnEl) {
    restoreBtnEl.addEventListener('click', () => {
      onRestore();
      Object.assign(currentTransform, DEFAULT_HEAD_TRANSFORM);
      syncSlidersFromState(DEFAULT_HEAD_TRANSFORM);
      refreshStatus();
    });
  }

  // Viewport drag-and-drop support for .glb / .gltf head meshes
  let dragDepth = 0;
  const target = viewportEl || window;

  const hasFiles = (ev) => Boolean(ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes('Files'));

  target.addEventListener('dragenter', (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    dragDepth += 1;
    if (dropZoneEl) dropZoneEl.classList.add('is-active');
  });

  target.addEventListener('dragover', (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    ev.dataTransfer.dropEffect = 'copy';
  });

  target.addEventListener('dragleave', (ev) => {
    if (!hasFiles(ev)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0 && dropZoneEl) {
      dropZoneEl.classList.remove('is-active');
    }
  });

  target.addEventListener('drop', async (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    dragDepth = 0;
    if (dropZoneEl) dropZoneEl.classList.remove('is-active');

    const file = ev.dataTransfer?.files?.[0];
    if (!file) return;
    setDrawerOpen(true);
    try {
      if (metaEl) metaEl.textContent = `Loading ${file.name}…`;
      const buf = await file.arrayBuffer();
      await onLoadBuffer(buf, file.name, { ...currentTransform });
      refreshStatus();
    } catch (err) {
      if (metaEl) metaEl.textContent = err.message || 'Invalid .glb / .gltf file.';
    }
  });

  return {
    refreshStatus,
    syncSlidersFromState,
    setDrawerOpen,
  };
}
