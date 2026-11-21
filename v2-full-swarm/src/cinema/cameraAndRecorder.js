/**
 * Leonida v2 — Cinematography Controller, 26s Trailer Director & 60fps WebM Recorder
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CAMERA_PRESETS, SHOWCASE_DURATION_SEC } from '../config.js';

const _tmpPosA = new THREE.Vector3();
const _tmpPosB = new THREE.Vector3();
const _tmpTgtA = new THREE.Vector3();
const _tmpTgtB = new THREE.Vector3();

function smoothstep01(t) {
  const x = THREE.MathUtils.clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

function smootherstep01(t) {
  const x = THREE.MathUtils.clamp(t, 0, 1);
  return x * x * x * (x * (x * 6 - 15) + 10);
}

/**
 * 26.0-second AAA character reveal choreography covering:
 *  - Shot 1 (0.0–5.5s):  Ocean Drive low-angle wet-asphalt push-up to hero cover framing
 *  - Shot 2 (5.5–11.0s): Smooth crane dolly into intimate front portrait
 *  - Shot 3 (11.0–16.0s): Sculptural 3/4 portrait arc showcasing SSS, eyes, braids & hoops
 *  - Shot 4 (16.0–21.5s): Full-silhouette turnaround sweep showing streetwear, boots & skyline
 *  - Shot 5 (21.5–26.0s): Signature Ocean Drive cover pull-back & hero hold
 */
const CINEMATIC_SHOTS = [
  {
    name: '01 · Ocean Drive Reveal',
    start: 0.0,
    end: 5.5,
    curvePos: [
      new THREE.Vector3(-0.92, 0.54, 2.96),
      new THREE.Vector3(-0.56, 0.68, 3.04),
      new THREE.Vector3(-0.16, 0.86, 3.10),
      new THREE.Vector3(0.14, 0.96, 3.05),
    ],
    curveTgt: [
      new THREE.Vector3(0.16, 0.92, -0.20),
      new THREE.Vector3(0.08, 0.90, -0.10),
      new THREE.Vector3(0.02, 0.88, -0.02),
      new THREE.Vector3(0.0, 0.87, 0.0),
    ],
    fovStart: 40.5,
    fovEnd: 36.0,
    handheldAmp: 0.0045,
  },
  {
    name: '02 · Portrait Push-In',
    start: 5.5,
    end: 11.0,
    curvePos: [
      new THREE.Vector3(0.28, 1.32, 1.48),
      new THREE.Vector3(0.16, 1.48, 1.05),
      new THREE.Vector3(0.05, 1.555, 0.78),
      new THREE.Vector3(0.0, 1.562, 0.68),
    ],
    curveTgt: [
      new THREE.Vector3(0.0, 1.38, 0.0),
      new THREE.Vector3(0.0, 1.49, 0.005),
      new THREE.Vector3(0.0, 1.54, 0.01),
      new THREE.Vector3(0.0, 1.545, 0.01),
    ],
    fovStart: 33.0,
    fovEnd: 30.0,
    handheldAmp: 0.0018,
  },
  {
    name: '03 · 3/4 Facial Lookdev',
    start: 11.0,
    end: 16.0,
    curvePos: [
      new THREE.Vector3(0.0, 1.562, 0.68),
      new THREE.Vector3(0.28, 1.565, 0.63),
      new THREE.Vector3(0.45, 1.56, 0.54),
      new THREE.Vector3(-0.34, 1.555, 0.62),
    ],
    curveTgt: [
      new THREE.Vector3(0.0, 1.545, 0.01),
      new THREE.Vector3(0.0, 1.548, 0.01),
      new THREE.Vector3(0.0, 1.545, 0.01),
      new THREE.Vector3(0.0, 1.542, 0.01),
    ],
    fovStart: 30.0,
    fovEnd: 30.5,
    handheldAmp: 0.0015,
  },
  {
    name: '04 · Streetwear Turnaround',
    start: 16.0,
    end: 21.5,
    curvePos: [
      new THREE.Vector3(-1.35, 1.06, 2.58),
      new THREE.Vector3(0.45, 1.04, 2.86),
      new THREE.Vector3(2.25, 1.04, 1.30),
      new THREE.Vector3(2.08, 1.04, -1.92),
    ],
    curveTgt: [
      new THREE.Vector3(0.0, 0.89, 0.0),
      new THREE.Vector3(0.0, 0.88, 0.0),
      new THREE.Vector3(0.0, 0.88, 0.0),
      new THREE.Vector3(0.0, 0.88, 0.0),
    ],
    fovStart: 36.0,
    fovEnd: 36.0,
    handheldAmp: 0.003,
  },
  {
    name: '05 · Ocean Drive Hero Cut',
    start: 21.5,
    end: SHOWCASE_DURATION_SEC,
    curvePos: [
      new THREE.Vector3(1.55, 0.96, 2.55),
      new THREE.Vector3(0.75, 0.95, 2.95),
      new THREE.Vector3(0.24, 0.96, 3.06),
      new THREE.Vector3(0.14, 0.96, 3.05),
    ],
    curveTgt: [
      new THREE.Vector3(0.0, 0.88, 0.0),
      new THREE.Vector3(0.0, 0.87, 0.0),
      new THREE.Vector3(0.0, 0.86, 0.0),
      new THREE.Vector3(0.0, 0.86, 0.0),
    ],
    fovStart: 36.5,
    fovEnd: 36.0,
    handheldAmp: 0.0022,
  },
].map((shot) => ({
  ...shot,
  posSpline: new THREE.CatmullRomCurve3(shot.curvePos, false, 'catmullrom', 0.45),
  tgtSpline: new THREE.CatmullRomCurve3(shot.curveTgt, false, 'catmullrom', 0.45),
}));

export function evaluateCinematicShot(timeSec, outPos, outTarget) {
  const clamped = THREE.MathUtils.clamp(timeSec, 0, SHOWCASE_DURATION_SEC);
  let shot = CINEMATIC_SHOTS[CINEMATIC_SHOTS.length - 1];
  for (let i = 0; i < CINEMATIC_SHOTS.length; i += 1) {
    if (clamped <= CINEMATIC_SHOTS[i].end || i === CINEMATIC_SHOTS.length - 1) {
      shot = CINEMATIC_SHOTS[i];
      break;
    }
  }
  const span = Math.max(0.0001, shot.end - shot.start);
  const rawU = THREE.MathUtils.clamp((clamped - shot.start) / span, 0, 1);
  // Hold the final 1.0s smoothly on the hero cover pose
  const u = shot === CINEMATIC_SHOTS[CINEMATIC_SHOTS.length - 1]
    ? smootherstep01(THREE.MathUtils.clamp(rawU / 0.78, 0, 1))
    : smoothstep01(rawU);

  shot.posSpline.getPoint(u, outPos);
  shot.tgtSpline.getPoint(u, outTarget);

  // Subtle deterministic cinema lens drift (zero jitter, continuous with timeSec)
  const amp = shot.handheldAmp * Math.sin(rawU * Math.PI);
  outPos.x += Math.sin(clamped * 0.95) * amp;
  outPos.y += Math.cos(clamped * 1.25) * amp * 0.65;

  const fov = THREE.MathUtils.lerp(shot.fovStart, shot.fovEnd, u);
  return { fov, shotName: shot.name, progress: clamped / SHOWCASE_DURATION_SEC };
}

export class CameraAndRecorderController {
  constructor({ camera, domElement, canvas, onPresetChange, onCinematicUpdate, onRecordStateChange }) {
    this.camera = camera;
    this.domElement = domElement;
    this.canvas = canvas;
    this.onPresetChange = onPresetChange || (() => {});
    this.onCinematicUpdate = onCinematicUpdate || (() => {});
    this.onRecordStateChange = onRecordStateChange || (() => {});

    this.controls = new OrbitControls(camera, domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.enablePan = true;
    this.controls.minDistance = 0.36;
    this.controls.maxDistance = 8.5;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minPolarAngle = 0.14;
    this.controls.rotateSpeed = 0.75;
    this.controls.zoomSpeed = 0.85;
    this.controls.panSpeed = 0.65;

    this.activePreset = 'FULL_BODY';
    this.turntableAngle = 0;
    this.turntablePausedByUser = false;

    this.cinematicTime = 0;
    this.cinematicPlaying = false;
    this.cinematicShotName = CINEMATIC_SHOTS[0].name;

    this.transition = {
      active: false,
      elapsed: 0,
      duration: 0.95,
      fromPos: new THREE.Vector3(),
      toPos: new THREE.Vector3(),
      fromTgt: new THREE.Vector3(),
      toTgt: new THREE.Vector3(),
      fromFov: camera.fov,
      toFov: camera.fov,
    };

    // MediaRecorder state
    this.mediaRecorder = null;
    this.recordedChunks = [];
    this.recording = false;
    this.recordingStartedAt = 0;
    this.recordingStopOnEnd = false;
    this.recordingStream = null;
    this._recordResolve = null;

    this.controls.addEventListener('start', () => {
      // User took manual orbit control — gracefully pause automated camera transitions
      this.transition.active = false;
      if (this.activePreset === 'TURNTABLE') {
        this.turntablePausedByUser = true;
      }
      if (this.activePreset === 'CINEMATIC_26S' && !this.recording) {
        this.cinematicPlaying = false;
        this._emitCinematicState();
      }
    });

    this.setPreset('FULL_BODY', { instant: true });
  }

  setPreset(presetId, { instant = false } = {}) {
    const preset = CAMERA_PRESETS[presetId];
    if (!preset) {
      throw new Error(`Unknown camera preset: ${presetId}`);
    }

    this.activePreset = presetId;
    this.turntablePausedByUser = false;

    if (presetId === 'CINEMATIC_26S') {
      this.transition.active = false;
      this.cinematicPlaying = !instant;
      if (!instant && this.cinematicTime >= SHOWCASE_DURATION_SEC - 0.05) {
        this.cinematicTime = 0;
      }
      this._applyCinematicAt(this.cinematicTime);
      this.onPresetChange(this.activePreset);
      this._emitCinematicState();
      return;
    }

    this.cinematicPlaying = false;

    if (presetId === 'TURNTABLE') {
      const dx = this.camera.position.x - preset.target[0];
      const dz = this.camera.position.z - preset.target[2];
      this.turntableAngle = instant ? 0 : Math.atan2(dx, dz);
    }

    _tmpPosB.set(preset.position[0], preset.position[1], preset.position[2]);
    _tmpTgtB.set(preset.target[0], preset.target[1], preset.target[2]);

    if (instant) {
      this.transition.active = false;
      this.camera.position.copy(_tmpPosB);
      this.controls.target.copy(_tmpTgtB);
      this.camera.fov = preset.fov;
      this.camera.updateProjectionMatrix();
      this.controls.update();
    } else {
      this.transition.active = true;
      this.transition.elapsed = 0;
      this.transition.duration = 0.85;
      this.transition.fromPos.copy(this.camera.position);
      this.transition.toPos.copy(_tmpPosB);
      this.transition.fromTgt.copy(this.controls.target);
      this.transition.toTgt.copy(_tmpTgtB);
      this.transition.fromFov = this.camera.fov;
      this.transition.toFov = preset.fov;
    }

    this.onPresetChange(this.activePreset);
    this._emitCinematicState();
  }

  setCinematicTime(sec, { pause = true } = {}) {
    const clamped = THREE.MathUtils.clamp(Number(sec) || 0, 0, SHOWCASE_DURATION_SEC);
    const presetChanged = this.activePreset !== 'CINEMATIC_26S';
    this.activePreset = 'CINEMATIC_26S';
    this.transition.active = false;
    this.cinematicTime = clamped;
    if (pause) {
      this.cinematicPlaying = false;
    }
    this._applyCinematicAt(clamped);
    if (presetChanged) {
      this.onPresetChange(this.activePreset);
    }
    this._emitCinematicState();
  }

  toggleCinematicPlayback() {
    if (this.activePreset !== 'CINEMATIC_26S') {
      this.cinematicTime = 0;
      this.setPreset('CINEMATIC_26S', { instant: false });
      this.cinematicPlaying = true;
      this._emitCinematicState();
      return true;
    }
    if (!this.cinematicPlaying && this.cinematicTime >= SHOWCASE_DURATION_SEC - 0.05) {
      this.cinematicTime = 0;
    }
    this.cinematicPlaying = !this.cinematicPlaying;
    this._emitCinematicState();
    return this.cinematicPlaying;
  }

  _applyCinematicAt(timeSec) {
    const { fov, shotName } = evaluateCinematicShot(timeSec, _tmpPosA, _tmpTgtA);
    this.cinematicShotName = shotName;
    this.camera.position.copy(_tmpPosA);
    this.controls.target.copy(_tmpTgtA);
    if (Math.abs(this.camera.fov - fov) > 0.001) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
    this.camera.lookAt(_tmpTgtA);
    this.controls.update();
  }

  _emitCinematicState() {
    this.onCinematicUpdate({
      time: this.cinematicTime,
      duration: SHOWCASE_DURATION_SEC,
      playing: this.cinematicPlaying,
      shotName: this.cinematicShotName,
      active: this.activePreset === 'CINEMATIC_26S',
    });
  }

  update(deltaSec) {
    const dt = Math.min(Math.max(deltaSec, 0), 0.1);

    if (this.activePreset === 'CINEMATIC_26S') {
      if (this.cinematicPlaying) {
        this.cinematicTime += dt;
        if (this.cinematicTime >= SHOWCASE_DURATION_SEC) {
          if (this.recording && this.recordingStopOnEnd) {
            this.cinematicTime = SHOWCASE_DURATION_SEC;
            this._applyCinematicAt(this.cinematicTime);
            this._emitCinematicState();
            this.stopRecording();
            return;
          }
          this.cinematicTime %= SHOWCASE_DURATION_SEC;
        }
        this._applyCinematicAt(this.cinematicTime);
        this._emitCinematicState();
      } else {
        this.controls.update();
      }
      return;
    }

    if (this.transition.active) {
      this.transition.elapsed += dt;
      const u = smootherstep01(this.transition.elapsed / this.transition.duration);
      this.camera.position.lerpVectors(this.transition.fromPos, this.transition.toPos, u);
      this.controls.target.lerpVectors(this.transition.fromTgt, this.transition.toTgt, u);
      const nextFov = THREE.MathUtils.lerp(this.transition.fromFov, this.transition.toFov, u);
      if (Math.abs(this.camera.fov - nextFov) > 0.001) {
        this.camera.fov = nextFov;
        this.camera.updateProjectionMatrix();
      }
      if (this.transition.elapsed >= this.transition.duration) {
        this.transition.active = false;
      }
      this.controls.update();
      return;
    }

    if (this.activePreset === 'TURNTABLE' && !this.turntablePausedByUser) {
      const preset = CAMERA_PRESETS.TURNTABLE;
      const radius = Math.hypot(
        preset.position[0] - preset.target[0],
        preset.position[2] - preset.target[2],
      );
      // Full 360-degree studio turnaround every ~22 seconds
      this.turntableAngle += dt * ((Math.PI * 2) / 22.0);
      this.camera.position.set(
        preset.target[0] + Math.sin(this.turntableAngle) * radius,
        preset.position[1],
        preset.target[2] + Math.cos(this.turntableAngle) * radius,
      );
      this.controls.target.set(preset.target[0], preset.target[1], preset.target[2]);
    }

    this.controls.update();
  }

  _pickSupportedMimeType() {
    if (typeof MediaRecorder === 'undefined') return '';
    const candidates = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm;codecs=h264',
      'video/webm',
    ];
    for (const mime of candidates) {
      if (MediaRecorder.isTypeSupported(mime)) return mime;
    }
    return '';
  }

  startRecording26s({ autoDownload = true } = {}) {
    if (this.recording) {
      return Promise.resolve({ started: false, reason: 'already_recording' });
    }
    if (!this.canvas || typeof this.canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      const err = new Error('MediaRecorder or canvas.captureStream(60) is unavailable in this browser.');
      this.onRecordStateChange({ recording: false, error: err.message });
      return Promise.reject(err);
    }

    const mimeType = this._pickSupportedMimeType();
    const stream = this.canvas.captureStream(60);
    const options = {
      videoBitsPerSecond: 14_000_000,
    };
    if (mimeType) {
      options.mimeType = mimeType;
    }

    this.recordedChunks = [];
    this.recordingStream = stream;
    this.recordingStopOnEnd = true;
    this.recordingStartedAt = performance.now();

    const recorder = new MediaRecorder(stream, options);
    this.mediaRecorder = recorder;

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.recordedChunks.push(ev.data);
      }
    };

    const donePromise = new Promise((resolve) => {
      this._recordResolve = resolve;
    });

    recorder.onstop = () => {
      const blob = new Blob(this.recordedChunks, { type: mimeType || 'video/webm' });
      if (this.recordingStream) {
        this.recordingStream.getTracks().forEach((t) => t.stop());
        this.recordingStream = null;
      }
      this.recording = false;
      this.recordingStopOnEnd = false;
      this.mediaRecorder = null;

      if (autoDownload && blob.size > 0) {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'leonida_v2_showcase.webm';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 5000);
      }

      const result = {
        recording: false,
        filename: 'leonida_v2_showcase.webm',
        bytes: blob.size,
        mimeType: mimeType || 'video/webm',
        durationSec: (performance.now() - this.recordingStartedAt) / 1000,
      };
      this.onRecordStateChange(result);
      if (this._recordResolve) {
        this._recordResolve(result);
        this._recordResolve = null;
      }
    };

    // Jump to start of 26s trailer cut and play deterministically
    this.cinematicTime = 0;
    this.activePreset = 'CINEMATIC_26S';
    this.transition.active = false;
    this.cinematicPlaying = true;
    this._applyCinematicAt(0);
    this.onPresetChange(this.activePreset);
    this._emitCinematicState();

    this.recording = true;
    recorder.start(250);
    this.onRecordStateChange({
      recording: true,
      filename: 'leonida_v2_showcase.webm',
      mimeType: mimeType || 'video/webm',
    });

    return donePromise;
  }

  stopRecording() {
    if (!this.recording || !this.mediaRecorder) return false;
    this.cinematicPlaying = false;
    this._emitCinematicState();
    if (this.mediaRecorder.state !== 'inactive') {
      this.mediaRecorder.stop();
    }
    return true;
  }

  getState() {
    return {
      preset: this.activePreset,
      cinematicTime: this.cinematicTime,
      cinematicPlaying: this.cinematicPlaying,
      shotName: this.cinematicShotName,
      recording: this.recording,
    };
  }

  dispose() {
    this.stopRecording();
    this.controls.dispose();
  }
}
