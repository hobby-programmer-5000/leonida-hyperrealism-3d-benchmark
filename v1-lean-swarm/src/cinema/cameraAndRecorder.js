import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CAMERA_PRESETS, SHOWCASE_DURATION_SEC } from '../config.js';

function smoothstep(edge0, edge1, x) {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function smootherstep(t) {
  const x = THREE.MathUtils.clamp(t, 0, 1);
  return x * x * x * (x * (x * 6 - 15) + 10);
}

function pickSupportedMimeType() {
  if (typeof MediaRecorder === 'undefined') return '';
  const candidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
  ];
  for (const mime of candidates) {
    if (typeof MediaRecorder.isTypeSupported === 'function' && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return '';
}

/**
 * Evaluates the 26.0-second GTA VI Trailer Cut camera choreography at exact timestamp `tSec`.
 * Outputs `{ position: Vector3, target: Vector3, fov: number, actLabel: string }`.
 */
export function evaluateCinematic26s(tSec, outPos, outTarget) {
  const t = THREE.MathUtils.clamp(tSec, 0, SHOWCASE_DURATION_SEC);
  let fov = 38;
  let actLabel = 'ACT I // VICE CITY ARRIVAL';

  if (t <= 6.0) {
    // 0.0s – 6.0s: Dramatic slow dolly-in & sweeping arc from neon facade & muscle car into Lucia's stance
    const u = smootherstep(t / 6.0);
    const angle = THREE.MathUtils.lerp(0.56, -0.16, u);
    const radius = THREE.MathUtils.lerp(3.75, 2.52, u);
    const height = THREE.MathUtils.lerp(1.16, 1.02, u) + Math.sin(u * Math.PI) * 0.06;

    outPos.set(Math.sin(angle) * radius, height, Math.cos(angle) * radius);
    outTarget.set(
      THREE.MathUtils.lerp(0.14, 0.0, u),
      THREE.MathUtils.lerp(0.98, 0.94, u),
      THREE.MathUtils.lerp(-0.18, 0.0, u)
    );
    fov = THREE.MathUtils.lerp(40, 37, u);
    actLabel = 'ACT I // OCEAN DRIVE REVEAL';
  } else if (t <= 12.0) {
    // 6.0s – 12.0s: Smooth close-up portrait glide across face, eyes, gold hoops, braid & SSS highlights
    const localT = (t - 6.0) / 6.0;
    const easeIn = smoothstep(0.0, 0.24, localT);
    const glide = smootherstep(THREE.MathUtils.clamp((localT - 0.14) / 0.86, 0, 1));

    // Start from end of Act 1 (-0.40, 1.02, 2.49) and glide smoothly into intimate portrait arc
    const startPos = new THREE.Vector3(-0.40, 1.02, 2.49);
    const arcAngle = THREE.MathUtils.lerp(-0.44, 0.48, glide);
    const arcRadius = THREE.MathUtils.lerp(0.84, 0.78, Math.sin(glide * Math.PI));
    const portraitPos = new THREE.Vector3(
      Math.sin(arcAngle) * arcRadius,
      1.545 + Math.sin(glide * Math.PI) * 0.025,
      Math.cos(arcAngle) * arcRadius + 0.02
    );

    outPos.lerpVectors(startPos, portraitPos, easeIn);
    outTarget.set(
      THREE.MathUtils.lerp(0.0, 0.0, easeIn),
      THREE.MathUtils.lerp(0.94, 1.535, easeIn),
      THREE.MathUtils.lerp(0.0, 0.02, easeIn)
    );
    fov = THREE.MathUtils.lerp(37, 32, easeIn);
    actLabel = 'ACT II // PORTRAIT & DERMAL SSS';
  } else if (t <= 19.0) {
    // 12.0s – 19.0s: Low-angle GTA VI hero sweep rising from wet puddle reflections & ankle monitor up past headlights & palms
    const localT = (t - 12.0) / 7.0;
    const dropIn = smoothstep(0.0, 0.18, localT);
    const sweep = smootherstep(THREE.MathUtils.clamp((localT - 0.12) / 0.88, 0, 1));

    const prevEnd = new THREE.Vector3(Math.sin(0.48) * 0.84, 1.545, Math.cos(0.48) * 0.84 + 0.02);

    // Sweeping from low ankle-level left-front upward to heroic Vice City low-angle vista
    const az = THREE.MathUtils.lerp(-0.52, 0.42, sweep);
    const rad = THREE.MathUtils.lerp(1.92, 2.52, sweep);
    const camY = THREE.MathUtils.lerp(0.28, 0.78, Math.pow(sweep, 0.85));
    const heroPos = new THREE.Vector3(Math.sin(az) * rad, camY, Math.cos(az) * rad);
    const heroTarget = new THREE.Vector3(
      THREE.MathUtils.lerp(-0.04, 0.04, sweep),
      THREE.MathUtils.lerp(0.36, 1.04, sweep),
      0.0
    );

    outPos.lerpVectors(prevEnd, heroPos, dropIn);
    outTarget.lerpVectors(new THREE.Vector3(0, 1.535, 0.02), heroTarget, dropIn);
    fov = THREE.MathUtils.lerp(32, 42, dropIn) - sweep * 2.0;
    actLabel = 'ACT III // VICE CITY HERO RISE';
  } else {
    // 19.0s – 26.0s: Smooth 360° hero orbit pulling back to full Vice City Ocean Drive vista
    const localT = (t - 19.0) / 7.0;
    const u = smootherstep(localT);
    const startAngle = 0.42;
    const angle = startAngle + u * (Math.PI * 2.0 - 0.28); // full sweeping 360 hero turnaround ending front-right
    const radius = THREE.MathUtils.lerp(2.52, 3.28, u);
    const camY = THREE.MathUtils.lerp(0.78, 1.08, u) + Math.sin(u * Math.PI) * 0.14;

    outPos.set(Math.sin(angle) * radius, camY, Math.cos(angle) * radius);
    outTarget.set(0.0, THREE.MathUtils.lerp(1.04, 0.94, u), 0.0);
    fov = THREE.MathUtils.lerp(40, 38, u);
    actLabel = 'ACT IV // 360° LEONIDA FINALE';
  }

  return { position: outPos, target: outTarget, fov, actLabel };
}

export function createCameraAndRecorder({ camera, renderer, onStateChange }) {
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.minDistance = 0.48;
  controls.maxDistance = 8.5;
  controls.minPolarAngle = 0.14;
  controls.maxPolarAngle = Math.PI * 0.495; // stay above wet asphalt street
  controls.target.set(0, 0.90, 0);

  let activePresetId = 'FULL_BODY';
  let autoRotate = false;
  let cinematicPlaying = false;
  let cinematicTime = 0.0;
  let cinematicActLabel = 'ACT I // OCEAN DRIVE REVEAL';
  let turntableAngle = 0.0;

  // Smooth transition state
  const transition = {
    active: false,
    progress: 1,
    duration: 0.95,
    fromPos: new THREE.Vector3(),
    toPos: new THREE.Vector3(),
    fromTarget: new THREE.Vector3(),
    toTarget: new THREE.Vector3(),
    fromFov: camera.fov,
    toFov: camera.fov,
  };

  // Reusable scratch vectors
  const tmpPos = new THREE.Vector3();
  const tmpTarget = new THREE.Vector3();

  // MediaRecorder state
  let mediaRecorder = null;
  let recordedChunks = [];
  let isRecording = false;
  let recordingMime = '';
  let recordingError = null;
  let recordingStartedAt = 0;

  // Yield transition/cinematic auto-drive if user grabs orbit controls manually
  controls.addEventListener('start', () => {
    if (!isRecording) {
      transition.active = false;
      if (activePresetId === 'CINEMATIC_26S') {
        cinematicPlaying = false;
      }
      if (activePresetId === 'TURNTABLE') {
        autoRotate = false;
      }
      notify();
    }
  });

  function notify() {
    if (typeof onStateChange === 'function') {
      onStateChange(getState());
    }
  }

  function applyInstant(posArr, targetArr, fov) {
    camera.position.set(posArr[0], posArr[1], posArr[2]);
    controls.target.set(targetArr[0], targetArr[1], targetArr[2]);
    if (camera.fov !== fov) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
    controls.update();
  }

  function setCameraPreset(presetId, { instant = false } = {}) {
    const preset = CAMERA_PRESETS[presetId];
    if (!preset) return false;

    activePresetId = preset.id;
    cinematicPlaying = preset.id === 'CINEMATIC_26S';

    if (preset.id === 'TURNTABLE') {
      autoRotate = true;
      turntableAngle = Math.atan2(camera.position.x, camera.position.z);
    } else if (preset.id === 'CINEMATIC_26S') {
      autoRotate = false;
      cinematicTime = 0.0;
      const eval0 = evaluateCinematic26s(0.0, tmpPos, tmpTarget);
      cinematicActLabel = eval0.actLabel;
      if (instant) {
        transition.active = false;
        applyInstant(
          [eval0.position.x, eval0.position.y, eval0.position.z],
          [eval0.target.x, eval0.target.y, eval0.target.z],
          eval0.fov
        );
      } else {
        transition.active = true;
        transition.progress = 0;
        transition.duration = 0.65;
        transition.fromPos.copy(camera.position);
        transition.toPos.copy(eval0.position);
        transition.fromTarget.copy(controls.target);
        transition.toTarget.copy(eval0.target);
        transition.fromFov = camera.fov;
        transition.toFov = eval0.fov;
      }
      notify();
      return true;
    } else {
      autoRotate = false;
    }

    if (instant) {
      transition.active = false;
      applyInstant(preset.position, preset.target, preset.fov);
    } else {
      transition.active = true;
      transition.progress = 0;
      transition.duration = 0.9;
      transition.fromPos.copy(camera.position);
      transition.toPos.set(...preset.position);
      transition.fromTarget.copy(controls.target);
      transition.toTarget.set(...preset.target);
      transition.fromFov = camera.fov;
      transition.toFov = preset.fov;
    }

    notify();
    return true;
  }

  function setCinematicTime(sec, { pause = true } = {}) {
    const clamped = THREE.MathUtils.clamp(Number(sec) || 0, 0, SHOWCASE_DURATION_SEC);
    activePresetId = 'CINEMATIC_26S';
    autoRotate = false;
    transition.active = false;
    cinematicTime = clamped;
    cinematicPlaying = !pause;

    const frame = evaluateCinematic26s(clamped, tmpPos, tmpTarget);
    cinematicActLabel = frame.actLabel;
    applyInstant(
      [frame.position.x, frame.position.y, frame.position.z],
      [frame.target.x, frame.target.y, frame.target.z],
      frame.fov
    );
    notify();
    return clamped;
  }

  function setAutoRotate(enabled) {
    autoRotate = Boolean(enabled);
    if (autoRotate) {
      cinematicPlaying = false;
      transition.active = false;
    }
    notify();
  }

  function resetView() {
    setCameraPreset('FULL_BODY', { instant: false });
  }

  function triggerWebmDownload(blob) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'lucia_gta6_showcase.webm';
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }, 1500);
  }

  function startRecording26s() {
    if (isRecording) return true;
    recordingError = null;

    const canvas = renderer.domElement;
    if (typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      recordingError = 'MediaRecorder or canvas.captureStream is not supported in this browser.';
      notify();
      return false;
    }

    const mimeType = pickSupportedMimeType();
    recordingMime = mimeType || 'video/webm';

    try {
      const stream = canvas.captureStream(60);
      const options = { videoBitsPerSecond: 12_000_000 };
      if (mimeType) {
        options.mimeType = mimeType;
      }

      recordedChunks = [];
      mediaRecorder = new MediaRecorder(stream, options);

      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          recordedChunks.push(ev.data);
        }
      };

      mediaRecorder.onstop = () => {
        const blob = new Blob(recordedChunks, { type: recordingMime });
        if (blob.size > 0) {
          triggerWebmDownload(blob);
        }
        isRecording = false;
        cinematicPlaying = false;
        mediaRecorder = null;
        notify();
      };

      mediaRecorder.onerror = (ev) => {
        recordingError = ev?.error?.message || 'MediaRecorder encountered an error.';
        isRecording = false;
        cinematicPlaying = false;
        notify();
      };

      // Snap immediately to t = 0.0 of the 26s cinematic sequence before recording starts
      setCinematicTime(0.0, { pause: false });
      isRecording = true;
      recordingStartedAt = performance.now();
      mediaRecorder.start(250);
      notify();
      return true;
    } catch (err) {
      recordingError = err?.message || String(err);
      isRecording = false;
      mediaRecorder = null;
      notify();
      return false;
    }
  }

  function stopRecording() {
    if (!isRecording || !mediaRecorder) return false;
    if (mediaRecorder.state !== 'inactive') {
      mediaRecorder.stop();
    }
    return true;
  }

  function update(deltaSec) {
    const dt = Math.min(deltaSec, 0.1);

    if (transition.active) {
      transition.progress = Math.min(1, transition.progress + dt / transition.duration);
      const e = smootherstep(transition.progress);

      camera.position.lerpVectors(transition.fromPos, transition.toPos, e);
      controls.target.lerpVectors(transition.fromTarget, transition.toTarget, e);
      const nextFov = THREE.MathUtils.lerp(transition.fromFov, transition.toFov, e);
      if (Math.abs(camera.fov - nextFov) > 0.005) {
        camera.fov = nextFov;
        camera.updateProjectionMatrix();
      }
      if (transition.progress >= 1) {
        transition.active = false;
      }
    } else if (activePresetId === 'CINEMATIC_26S' && cinematicPlaying) {
      cinematicTime += dt;
      if (cinematicTime >= SHOWCASE_DURATION_SEC) {
        cinematicTime = SHOWCASE_DURATION_SEC;
        const finalFrame = evaluateCinematic26s(SHOWCASE_DURATION_SEC, tmpPos, tmpTarget);
        cinematicActLabel = finalFrame.actLabel;
        applyInstant(
          [finalFrame.position.x, finalFrame.position.y, finalFrame.position.z],
          [finalFrame.target.x, finalFrame.target.y, finalFrame.target.z],
          finalFrame.fov
        );
        if (isRecording) {
          stopRecording();
        } else {
          // Loop gracefully during normal preview playback
          cinematicTime = 0.0;
        }
      } else {
        const frame = evaluateCinematic26s(cinematicTime, tmpPos, tmpTarget);
        cinematicActLabel = frame.actLabel;
        camera.position.copy(frame.position);
        controls.target.copy(frame.target);
        if (Math.abs(camera.fov - frame.fov) > 0.005) {
          camera.fov = frame.fov;
          camera.updateProjectionMatrix();
        }
      }
    } else if (activePresetId === 'TURNTABLE' && autoRotate) {
      turntableAngle += dt * 0.42;
      const r = 3.08;
      camera.position.set(Math.sin(turntableAngle) * r, 1.00, Math.cos(turntableAngle) * r);
      controls.target.set(0.0, 0.80, 0.0);
    }

    controls.autoRotate = autoRotate && activePresetId !== 'TURNTABLE' && activePresetId !== 'CINEMATIC_26S';
    controls.autoRotateSpeed = 1.65;
    controls.update();
  }

  function getState() {
    return {
      preset: activePresetId,
      autoRotate,
      cinematicPlaying,
      cinematicTime,
      cinematicDuration: SHOWCASE_DURATION_SEC,
      cinematicActLabel,
      recording: isRecording,
      recordingMime,
      recordingError,
      recordingElapsedSec: isRecording
        ? Math.min(SHOWCASE_DURATION_SEC, (performance.now() - recordingStartedAt) / 1000)
        : 0,
    };
  }

  // Initialize camera directly to FULL_BODY preset
  setCameraPreset('FULL_BODY', { instant: true });

  return {
    controls,
    setCameraPreset,
    setCinematicTime,
    setAutoRotate,
    resetView,
    startRecording26s,
    stopRecording,
    update,
    getState,
  };
}
