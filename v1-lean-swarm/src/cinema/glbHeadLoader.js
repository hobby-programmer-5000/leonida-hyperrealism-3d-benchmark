import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

const LOCAL_DRACO_PATH = './node_modules/three/examples/jsm/libs/draco/gltf/';

function extractFileName(pathOrUrl, fallback = 'custom_head.glb') {
  if (!pathOrUrl || typeof pathOrUrl !== 'string') return fallback;
  const cleaned = pathOrUrl.split('?')[0].split('#')[0];
  const parts = cleaned.split(/[\\/]/);
  const last = parts[parts.length - 1];
  return last || fallback;
}

function isSupportedGlbName(name) {
  return /\.(glb|gltf)$/i.test(String(name || '').trim());
}

/**
 * Local-only GLB/GLTF + Draco head mesh loader (zero external CDN dependencies).
 * Supports ArrayBuffer, URL, File input, and viewport Drag-and-Drop.
 */
export function createGlbHeadLoader({ onLoaded, onError } = {}) {
  const dracoLoader = new DRACOLoader();
  dracoLoader.setDecoderPath(LOCAL_DRACO_PATH);
  dracoLoader.preload();

  const gltfLoader = new GLTFLoader();
  gltfLoader.setDRACOLoader(dracoLoader);

  let dragDepth = 0;

  function reportError(err) {
    const msg = err?.message || String(err || 'Failed to load .GLB head mesh');
    if (typeof onError === 'function') {
      onError(msg, err);
    }
    return msg;
  }

  function loadFromArrayBuffer(buffer, filename = 'custom_head.glb', options = {}) {
    return new Promise((resolve, reject) => {
      if (!buffer) {
        const err = new Error('Empty ArrayBuffer provided to GLB head loader.');
        reportError(err);
        reject(err);
        return;
      }

      const arrayBuf =
        buffer instanceof ArrayBuffer
          ? buffer
          : ArrayBuffer.isView(buffer)
          ? buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength)
          : null;

      if (!arrayBuf) {
        const err = new Error('Expected ArrayBuffer or TypedArray for GLB head loading.');
        reportError(err);
        reject(err);
        return;
      }

      gltfLoader.parse(
        arrayBuf,
        '',
        (gltf) => {
          const payload = {
            scene: gltf.scene || (gltf.scenes && gltf.scenes[0]) || null,
            filename,
            gltf,
            options,
          };
          if (!payload.scene) {
            const err = new Error(`Loaded "${filename}" contains no valid scene root.`);
            reportError(err);
            reject(err);
            return;
          }
          if (typeof onLoaded === 'function') {
            onLoaded(payload);
          }
          resolve(payload);
        },
        (err) => {
          reportError(err);
          reject(err);
        }
      );
    });
  }

  async function loadFromUrl(url, options = {}) {
    const filename = options.filename || extractFileName(url, 'custom_head.glb');
    try {
      const gltf = await gltfLoader.loadAsync(url);
      const payload = {
        scene: gltf.scene || (gltf.scenes && gltf.scenes[0]) || null,
        filename,
        gltf,
        options,
      };
      if (!payload.scene) {
        throw new Error(`Loaded "${filename}" contains no valid scene root.`);
      }
      if (typeof onLoaded === 'function') {
        onLoaded(payload);
      }
      return payload;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function loadFromFile(file, options = {}) {
    if (!file) return null;
    if (!isSupportedGlbName(file.name)) {
      const err = new Error(`Unsupported file "${file.name}". Please drop a .glb or .gltf head mesh.`);
      reportError(err);
      throw err;
    }
    const buffer = await file.arrayBuffer();
    return loadFromArrayBuffer(buffer, file.name, options);
  }

  function bindFileInput(inputEl, getOptions) {
    if (!inputEl) return () => {};
    const onChange = async () => {
      const file = inputEl.files && inputEl.files[0];
      if (!file) return;
      try {
        const opts = typeof getOptions === 'function' ? getOptions() : {};
        await loadFromFile(file, opts);
      } catch {
        // Error already reported via onError callback
      } finally {
        inputEl.value = '';
      }
    };
    inputEl.addEventListener('change', onChange);
    return () => inputEl.removeEventListener('change', onChange);
  }

  function bindDragAndDrop(targetEl, overlayEl, getOptions) {
    if (!targetEl) return () => {};

    const showOverlay = (visible) => {
      if (overlayEl) {
        overlayEl.classList.toggle('visible', visible);
      }
    };

    const hasFiles = (ev) => {
      const types = ev.dataTransfer?.types;
      return Boolean(types && Array.from(types).includes('Files'));
    };

    const onDragEnter = (ev) => {
      if (!hasFiles(ev)) return;
      ev.preventDefault();
      dragDepth += 1;
      showOverlay(true);
    };

    const onDragOver = (ev) => {
      if (!hasFiles(ev)) return;
      ev.preventDefault();
      if (ev.dataTransfer) {
        ev.dataTransfer.dropEffect = 'copy';
      }
      showOverlay(true);
    };

    const onDragLeave = (ev) => {
      if (!hasFiles(ev)) return;
      ev.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        showOverlay(false);
      }
    };

    const onDrop = async (ev) => {
      ev.preventDefault();
      dragDepth = 0;
      showOverlay(false);
      const files = ev.dataTransfer?.files;
      if (!files || files.length === 0) return;

      const match = Array.from(files).find((f) => isSupportedGlbName(f.name)) || files[0];
      try {
        const opts = typeof getOptions === 'function' ? getOptions() : {};
        await loadFromFile(match, opts);
      } catch {
        // Error already reported via onError callback
      }
    };

    targetEl.addEventListener('dragenter', onDragEnter);
    targetEl.addEventListener('dragover', onDragOver);
    targetEl.addEventListener('dragleave', onDragLeave);
    targetEl.addEventListener('drop', onDrop);

    return () => {
      targetEl.removeEventListener('dragenter', onDragEnter);
      targetEl.removeEventListener('dragover', onDragOver);
      targetEl.removeEventListener('dragleave', onDragLeave);
      targetEl.removeEventListener('drop', onDrop);
    };
  }

  function dispose() {
    dracoLoader.dispose();
  }

  return {
    loadFromArrayBuffer,
    loadFromUrl,
    loadFromFile,
    bindFileInput,
    bindDragAndDrop,
    dispose,
  };
}
