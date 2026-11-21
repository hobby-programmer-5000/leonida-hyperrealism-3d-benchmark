import * as THREE from 'three';
import { ANATOMY_CONFIG, VIEW_MODES } from '../config.js';
import { createLuciaMaterials } from '../shaders/sssAndMaterials.js';
import { buildLuciaRigAndBody } from './bodySculpt.js';
import { buildLuciaHead } from './headSculpt.js';
import { buildLuciaHair } from './hairSculpt.js';

const WORLD_UP = new THREE.Vector3(0, 1, 0);

/**
 * Orient an ankle joint so the combat boot sole lies strictly flat/horizontal in world space
 * with the specified world yaw angle (radians around +Y).
 */
function levelAnkleHorizontal(ankleJoint, worldYaw) {
  ankleJoint.parent.updateWorldMatrix(true, false);
  const parentWorldQuat = new THREE.Quaternion();
  ankleJoint.parent.getWorldQuaternion(parentWorldQuat);

  const desiredWorldQuat = new THREE.Quaternion().setFromAxisAngle(WORLD_UP, worldYaw);
  ankleJoint.quaternion.copy(parentWorldQuat).invert().multiply(desiredWorldQuat);
  ankleJoint.updateMatrixWorld(true);
}

/**
 * Compute exact lowest world-space Y coordinate of the combat boot attached to an ankle joint.
 */
function getBootWorldMinY(root, ankleJoint) {
  root.updateMatrixWorld(true);
  const bootObj = ankleJoint.children.find((c) => c.name.includes('CombatBoot')) || ankleJoint;
  const box = new THREE.Box3().setFromObject(bootObj);
  return box.min.y;
}

/**
 * Create the complete hyper-realistic 1.68m GTA VI Lucia Caminos character assembly,
 * contrapposto pose, GLSL SSS + Kajiya-Kay shaders, alive idle animation, and view-mode switcher.
 */
export function createLuciaCharacter(config = ANATOMY_CONFIG) {
  const materials = createLuciaMaterials();
  const { root, joints, lights } = buildLuciaRigAndBody(config, materials);

  // Build hero sculpted head, multi-layer eyes, articulated lids, eyebrows, ears & gold hoops
  const headRig = buildLuciaHead(joints.head, materials);
  const proceduralHeadGroup = headRig.proceduralHeadGroup;
  joints.leftEye = headRig.leftEye;
  joints.rightEye = headRig.rightEye;
  joints.leftUpperLid = headRig.leftUpperLid;
  joints.rightUpperLid = headRig.rightUpperLid;
  joints.leftEarring = headRig.leftEarring;
  joints.rightEarring = headRig.rightEarring;

  // Custom .glb Head Swapper mount group (inherits joints.head gaze tracking, breathing & contrapposto!)
  const customHeadMount = new THREE.Group();
  customHeadMount.name = 'LuciaCustomHeadMount';
  joints.head.add(customHeadMount);

  // Build signature braided & layered wavy dark-espresso hair
  const { animatedStrands } = buildLuciaHair(joints.hairRoot, materials);

  // --- CONTRAPPOSTO POSE (Authentic GTA VI Streetwear Stance) ---
  // +X = Lucia's Left, -X = Lucia's Right, +Z = Forward facing camera
  const basePose = {
    pelvisPos: new THREE.Vector3(0.014, config.pelvisY, 0.0),
    pelvisRot: new THREE.Euler(0.016, -0.075, 0.074), // Weight shifted over left hip (+X slightly raised)
    spine1Rot: new THREE.Euler(-0.018, 0.036, -0.038),
    spine2Rot: new THREE.Euler(-0.012, 0.048, -0.044),
    spine3Rot: new THREE.Euler(0.020, 0.055, -0.028), // Counter-tilted shoulders centering head over X ~ 0.0
    neckRot: new THREE.Euler(0.022, 0.038, 0.018),
    headRot: new THREE.Euler(0.026, 0.135, -0.022), // Confident ~10-12 deg gaze angle

    // Left Arm (+X): Confident hand resting cleanly on outside of left hip / denim belt crest (zero hip clip!)
    leftClavicleRot: new THREE.Euler(0.0, -0.03, 0.04),
    leftShoulderRot: new THREE.Euler(0.14, 0.12, 0.48),
    leftElbowRot: new THREE.Euler(-0.56, 0.14, -0.82),
    leftWristRot: new THREE.Euler(0.14, -0.28, -0.34),

    // Right Arm (-X): Relaxed bent forearm cradling glowing Vice City smartphone cleanly within bounds
    rightClavicleRot: new THREE.Euler(0.0, 0.04, -0.02),
    rightShoulderRot: new THREE.Euler(-0.12, -0.08, -0.18),
    rightElbowRot: new THREE.Euler(-1.26, 0.26, 0.16),
    rightWristRot: new THREE.Euler(-0.18, 0.40, 0.10),

    // Weight-bearing straight left leg (+X)
    leftHipRot: new THREE.Euler(0.022, 0.06, -0.084),
    leftKneeRot: new THREE.Euler(0.040, 0.0, 0.0),
    leftFootYaw: 0.10,

    // Relaxed forward/outward bent right leg (-X)
    rightHipRot: new THREE.Euler(-0.24, -0.20, -0.095),
    rightKneeRot: new THREE.Euler(0.36, 0.0, 0.0),
    rightFootYaw: -0.26,
  };

  function applyBasePoseAndGroundBoots() {
    joints.pelvis.position.copy(basePose.pelvisPos);
    joints.pelvis.rotation.copy(basePose.pelvisRot);
    joints.spine1.rotation.copy(basePose.spine1Rot);
    joints.spine2.rotation.copy(basePose.spine2Rot);
    joints.spine3.rotation.copy(basePose.spine3Rot);
    joints.neck.rotation.copy(basePose.neckRot);
    joints.head.rotation.copy(basePose.headRot);

    joints.leftClavicle.rotation.copy(basePose.leftClavicleRot);
    joints.leftShoulder.rotation.copy(basePose.leftShoulderRot);
    joints.leftElbow.rotation.copy(basePose.leftElbowRot);
    joints.leftWrist.rotation.copy(basePose.leftWristRot);

    joints.rightClavicle.rotation.copy(basePose.rightClavicleRot);
    joints.rightShoulder.rotation.copy(basePose.rightShoulderRot);
    joints.rightElbow.rotation.copy(basePose.rightElbowRot);
    joints.rightWrist.rotation.copy(basePose.rightWristRot);

    joints.leftHip.rotation.copy(basePose.leftHipRot);
    joints.leftKnee.rotation.copy(basePose.leftKneeRot);
    joints.rightHip.rotation.copy(basePose.rightHipRot);
    joints.rightKnee.rotation.copy(basePose.rightKneeRot);

    // 1. Level left combat boot flat and plant exact sole bottom at groundY = 0.000
    levelAnkleHorizontal(joints.leftAnkle, basePose.leftFootYaw);
    const leftMinY = getBootWorldMinY(root, joints.leftAnkle);
    joints.pelvis.position.y += (config.groundY - leftMinY);
    basePose.pelvisPos.y = joints.pelvis.position.y;

    // 2. Binary-solve relaxed right knee flex so right combat boot sole ALSO touches exact Y = 0.000 flat!
    let lowK = 0.05;
    let highK = 0.72;
    for (let iter = 0; iter < 18; iter++) {
      const midK = (lowK + highK) * 0.5;
      // Gently coordinate hip pitch with knee flex to maintain natural forward contrapposto knee bend
      joints.rightKnee.rotation.x = midK;
      joints.rightHip.rotation.x = -0.06 - midK * 0.56;
      levelAnkleHorizontal(joints.rightAnkle, basePose.rightFootYaw);
      const rMinY = getBootWorldMinY(root, joints.rightAnkle);
      if (rMinY < config.groundY) {
        // Right boot dipped below ground -> bend knee slightly more to lift foot
        lowK = midK;
      } else {
        // Right boot floating above ground -> straighten knee slightly to lower foot
        highK = midK;
      }
    }
    basePose.rightKneeRot.copy(joints.rightKnee.rotation);
    basePose.rightHipRot.copy(joints.rightHip.rotation);
    levelAnkleHorizontal(joints.leftAnkle, basePose.leftFootYaw);
    levelAnkleHorizontal(joints.rightAnkle, basePose.rightFootYaw);
  }

  applyBasePoseAndGroundBoots();

  // --- MATERIAL REGISTRY & CUSTOM .GLB HEAD SWAPPER STATE ---
  const proceduralRecords = [];
  const customHeadRecords = [];
  const wireOverlays = [];
  let currentViewMode = VIEW_MODES.VICE_NEON;

  const customHeadState = {
    headMode: 'PROCEDURAL',
    hasCustomHead: false,
    hideHair: false,
    autoScale: 1.0,
    transform: {
      scale: 1.0,
      offsetY: 0.0,
      offsetZ: 0.0,
      rotY: 0.0,
    },
    mountedWrapper: null,
  };

  function isSkinMaterial(mat) {
    return (
      mat === materials.skin ||
      mat === materials.bodySkin ||
      mat === materials.eyelidSkin ||
      mat === materials.lips
    );
  }

  root.traverse((obj) => {
    if (obj.isMesh && !obj.userData.isWireOverlay) {
      proceduralRecords.push({
        mesh: obj,
        originalMaterial: obj.material,
        originalVisible: obj.visible,
        isSkinOrLip: isSkinMaterial(obj.material),
        isCornea: Boolean(obj.userData.isCornea),
      });
    }
  });

  function clearWireframeOverlays() {
    for (const overlay of wireOverlays) {
      if (overlay.parent) overlay.parent.remove(overlay);
    }
    wireOverlays.length = 0;
  }

  function applyViewModeToRecords(records, mode) {
    for (const rec of records) {
      if (mode === VIEW_MODES.VICE_NEON || mode === VIEW_MODES.CREAM_STUDIO) {
        rec.mesh.material = rec.originalMaterial;
        rec.mesh.visible = rec.originalVisible;
      } else if (mode === VIEW_MODES.CLAY) {
        if (rec.isCornea) {
          rec.mesh.visible = false;
        } else {
          rec.mesh.visible = rec.originalVisible;
          rec.mesh.material = materials.clayMaterial;
        }
      } else if (mode === VIEW_MODES.WIREFRAME) {
        if (rec.isCornea) {
          rec.mesh.visible = false;
          continue;
        }
        rec.mesh.visible = rec.originalVisible;
        rec.mesh.material = materials.wireframeBaseMaterial;

        const wire = new THREE.Mesh(rec.mesh.geometry, materials.wireframeMaterial);
        wire.name = `${rec.mesh.name || 'Mesh'}_Wire`;
        wire.userData.isWireOverlay = true;
        wire.castShadow = false;
        wire.receiveShadow = false;
        rec.mesh.add(wire);
        wireOverlays.push(wire);
      } else if (mode === VIEW_MODES.SSS_INSPECTOR) {
        if (rec.isCornea) {
          rec.mesh.visible = false;
        } else if (rec.isSkinOrLip) {
          rec.mesh.visible = rec.originalVisible;
          rec.mesh.material = rec.originalMaterial;
        } else {
          rec.mesh.visible = rec.originalVisible;
          rec.mesh.material = materials.sssMutedMaterial;
        }
      }
    }
  }

  function setViewMode(mode) {
    currentViewMode = mode;
    clearWireframeOverlays();

    const sssU = materials.sssUniforms;

    if (mode === VIEW_MODES.VICE_NEON || mode === VIEW_MODES.CREAM_STUDIO) {
      sssU.uSssDebug.value = 0.0;
      sssU.uSssIntensity.value = mode === VIEW_MODES.CREAM_STUDIO ? 0.86 : 0.78;
      sssU.uPoreStrength.value = 0.045;
      if (lights.phoneLight) lights.phoneLight.intensity = mode === VIEW_MODES.CREAM_STUDIO ? 0.16 : 0.35;
      if (lights.ankleLedLight) lights.ankleLedLight.intensity = mode === VIEW_MODES.CREAM_STUDIO ? 0.12 : 0.24;
    } else if (mode === VIEW_MODES.SSS_INSPECTOR) {
      sssU.uSssDebug.value = 1.0;
      sssU.uSssIntensity.value = 1.15;
      sssU.uPoreStrength.value = 0.015;
      if (lights.phoneLight) lights.phoneLight.intensity = 0.0;
      if (lights.ankleLedLight) lights.ankleLedLight.intensity = 0.0;
    } else {
      sssU.uSssDebug.value = 0.0;
      if (lights.phoneLight) lights.phoneLight.intensity = 0.0;
      if (lights.ankleLedLight) lights.ankleLedLight.intensity = 0.0;
    }

    applyViewModeToRecords(proceduralRecords, mode);
    applyViewModeToRecords(customHeadRecords, mode);
  }

  function disposeCustomHead() {
    // Remove wireframe overlays attached to custom head meshes & restore original materials before disposing
    for (let i = wireOverlays.length - 1; i >= 0; i--) {
      const ov = wireOverlays[i];
      if (ov.parent && customHeadRecords.some((r) => r.mesh === ov.parent)) {
        ov.parent.remove(ov);
        wireOverlays.splice(i, 1);
      }
    }

    for (const rec of customHeadRecords) {
      rec.mesh.material = rec.originalMaterial;
      if (rec.mesh.geometry && typeof rec.mesh.geometry.dispose === 'function') {
        rec.mesh.geometry.dispose();
      }
      const mats = Array.isArray(rec.originalMaterial) ? rec.originalMaterial : [rec.originalMaterial];
      for (const m of mats) {
        if (m && typeof m.dispose === 'function') {
          m.dispose();
        }
      }
    }
    customHeadRecords.length = 0;

    if (customHeadState.mountedWrapper) {
      customHeadMount.remove(customHeadState.mountedWrapper);
      customHeadState.mountedWrapper = null;
    }
  }

  function applyCustomHeadTransform() {
    const t = customHeadState.transform;
    customHeadMount.scale.setScalar(t.scale);
    customHeadMount.position.set(0, t.offsetY, t.offsetZ);
    customHeadMount.rotation.set(0, t.rotY, 0);
    if (customHeadState.hasCustomHead) {
      joints.hairRoot.visible = !customHeadState.hideHair;
    }
  }

  function getHeadInfo() {
    return {
      headMode: customHeadState.headMode,
      hasCustomHead: customHeadState.hasCustomHead,
      hideHair: customHeadState.hideHair,
      transform: { ...customHeadState.transform },
    };
  }

  function mountCustomHead(gltfScene, options = {}) {
    if (!gltfScene || !gltfScene.isObject3D) {
      throw new Error('mountCustomHead expects a valid THREE.Object3D / gltf.scene');
    }

    const {
      autoFit = true,
      hideHair = true,
      scale = 1.0,
      offsetY = 0.0,
      offsetZ = 0.0,
      rotY = 0.0,
    } = options;

    disposeCustomHead();

    const wrapper = new THREE.Group();
    wrapper.name = 'CustomGlbHeadNormalized';
    wrapper.add(gltfScene);

    let autoScale = 1.0;
    if (autoFit) {
      gltfScene.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(gltfScene);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());

      if (!box.isEmpty() && size.y > 1e-4) {
        // Normalize imported head height cleanly to ~0.225m anchored atop joints.head / neck top
        autoScale = 0.225 / size.y;
        gltfScene.scale.multiplyScalar(autoScale);
        gltfScene.position.x -= center.x * autoScale;
        gltfScene.position.y -= center.y * autoScale;
        gltfScene.position.z -= center.z * autoScale;
        // Seat head center gently so chin/neck base merges cleanly atop LuciaNeckSkin
        gltfScene.position.y += 0.014;
      }
    }

    wrapper.traverse((obj) => {
      if (obj.isMesh && !obj.userData.isWireOverlay) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        customHeadRecords.push({
          mesh: obj,
          originalMaterial: obj.material,
          originalVisible: obj.visible,
          isSkinOrLip: false,
          isCornea: false,
          isCustomHead: true,
        });
      }
    });

    customHeadMount.add(wrapper);
    customHeadState.mountedWrapper = wrapper;
    customHeadState.headMode = 'CUSTOM_GLB';
    customHeadState.hasCustomHead = true;
    customHeadState.hideHair = Boolean(hideHair);
    customHeadState.autoScale = autoScale;
    customHeadState.transform = {
      scale: Number.isFinite(scale) ? Math.max(0.05, Math.min(10.0, scale)) : 1.0,
      offsetY: Number.isFinite(offsetY) ? offsetY : 0.0,
      offsetZ: Number.isFinite(offsetZ) ? offsetZ : 0.0,
      rotY: Number.isFinite(rotY) ? rotY : 0.0,
    };

    // Hide procedural head (keeps full body, contrapposto, breathing, and gaze pivot intact!)
    proceduralHeadGroup.visible = false;
    applyCustomHeadTransform();
    setViewMode(currentViewMode);

    const stats = getStats();
    return {
      headMode: 'CUSTOM_GLB',
      triangles: stats.triangles,
      vertices: stats.vertices,
      meshes: stats.meshes,
      autoScale,
      transform: { ...customHeadState.transform },
    };
  }

  function updateCustomHeadTransform(params = {}) {
    const { scale, offsetY, offsetZ, rotY, yawDeg, hideHair } = params;
    if (Number.isFinite(scale)) {
      customHeadState.transform.scale = Math.max(0.05, Math.min(10.0, scale));
    }
    if (Number.isFinite(offsetY)) {
      customHeadState.transform.offsetY = offsetY;
    }
    if (Number.isFinite(offsetZ)) {
      customHeadState.transform.offsetZ = offsetZ;
    }
    if (Number.isFinite(rotY)) {
      customHeadState.transform.rotY = rotY;
    } else if (Number.isFinite(yawDeg)) {
      customHeadState.transform.rotY = THREE.MathUtils.degToRad(yawDeg);
    }
    if (typeof hideHair === 'boolean') {
      customHeadState.hideHair = hideHair;
    }
    applyCustomHeadTransform();
    return getHeadInfo();
  }

  function restoreProceduralHead() {
    disposeCustomHead();
    customHeadState.headMode = 'PROCEDURAL';
    customHeadState.hasCustomHead = false;
    customHeadState.hideHair = false;
    customHeadState.autoScale = 1.0;
    customHeadState.transform = { scale: 1.0, offsetY: 0.0, offsetZ: 0.0, rotY: 0.0 };
    customHeadMount.scale.setScalar(1.0);
    customHeadMount.position.set(0, 0, 0);
    customHeadMount.rotation.set(0, 0, 0);

    proceduralHeadGroup.visible = true;
    joints.hairRoot.visible = true;
    setViewMode(currentViewMode);

    const stats = getStats();
    return {
      ...getHeadInfo(),
      triangles: stats.triangles,
      vertices: stats.vertices,
      meshes: stats.meshes,
    };
  }

  // --- ALIVE IDLE ANIMATION STATE ---
  const animState = {
    nextBlinkTime: 3.6,
    blinkProgress: -1, // < 0 means eyes open
    blinkDuration: 0.21,
    eyeYaw: 0,
    eyePitch: 0,
    headTrackYaw: 0,
    headTrackPitch: 0,
    baseLeftEarringRot: joints.leftEarring.rotation.clone(),
    baseRightEarringRot: joints.rightEarring.rotation.clone(),
  };

  const tmpCamLocal = new THREE.Vector3();
  const tmpEyeWorld = new THREE.Vector3();
  const tmpDefaultTarget = new THREE.Vector3(...config.eyeLookTargetDefault);
  const headWorldQuatInv = new THREE.Quaternion();

  function update(elapsedSec, deltaSec = 0.016, cameraWorldPos = null) {
    const dt = Math.min(0.05, Math.max(0.0001, deltaSec || 0.016));
    const t = elapsedSec || 0;

    // 1. Subtle natural breathing (chest expansion, clavicle lift, soft spine rhythm ~0.24 Hz)
    const breath = Math.sin(t * 1.52);
    const breathSoft = Math.sin(t * 1.52 - 0.55);
    const weightShift = Math.sin(t * 0.72);

    joints.spine1.rotation.x = basePose.spine1Rot.x + breath * 0.008;
    joints.spine1.rotation.z = basePose.spine1Rot.z + weightShift * 0.009;
    joints.spine2.rotation.x = basePose.spine2Rot.x + breath * 0.012;
    joints.spine3.rotation.x = basePose.spine3Rot.x + breath * 0.016;
    joints.spine3.rotation.z = basePose.spine3Rot.z - weightShift * 0.007;
    joints.spine3.scale.set(1.0 + breath * 0.004, 1.0, 1.0 + breath * 0.009);

    joints.leftClavicle.rotation.z = basePose.leftClavicleRot.z + breathSoft * 0.014;
    joints.rightClavicle.rotation.z = basePose.rightClavicleRot.z - breathSoft * 0.014;

    // Subtle relaxed arm micro-life (phone hand breathes naturally with torso)
    joints.rightShoulder.rotation.x = basePose.rightShoulderRot.x + breathSoft * 0.010;
    joints.rightWrist.rotation.x = basePose.rightWristRot.x + Math.sin(t * 1.1) * 0.016;

    // 2. Smooth clamped camera gaze tracking (eyes + subtle head follow)
    const lookTarget = cameraWorldPos instanceof THREE.Vector3
      ? cameraWorldPos
      : cameraWorldPos && typeof cameraWorldPos.x === 'number'
        ? tmpCamLocal.set(cameraWorldPos.x, cameraWorldPos.y, cameraWorldPos.z)
        : tmpDefaultTarget;

    joints.neck.updateWorldMatrix(true, false);
    joints.head.getWorldPosition(tmpEyeWorld);
    tmpEyeWorld.y += 0.015; // eye level

    // Compute camera direction relative to neck frame so head & eye yaw/pitch stay anatomically clamped
    joints.neck.getWorldQuaternion(headWorldQuatInv).invert();
    const toTarget = new THREE.Vector3().subVectors(lookTarget, tmpEyeWorld).applyQuaternion(headWorldQuatInv);
    const horizDist = Math.max(0.15, Math.sqrt(toTarget.x * toTarget.x + toTarget.z * toTarget.z));

    // Only track warmly when camera is in front hemisphere; otherwise relax softly to default confident gaze
    let desiredYaw = 0.0;
    let desiredPitch = 0.0;
    if (toTarget.z > 0.05) {
      desiredYaw = Math.atan2(toTarget.x, toTarget.z);
      desiredPitch = -Math.atan2(toTarget.y, horizDist);
    }

    const targetHeadYaw = THREE.MathUtils.clamp(desiredYaw * 0.28, -0.22, 0.22);
    const targetHeadPitch = THREE.MathUtils.clamp(desiredPitch * 0.22, -0.14, 0.14);
    const dampHead = 1.0 - Math.exp(-3.2 * dt);
    animState.headTrackYaw = THREE.MathUtils.lerp(animState.headTrackYaw, targetHeadYaw, dampHead);
    animState.headTrackPitch = THREE.MathUtils.lerp(animState.headTrackPitch, targetHeadPitch, dampHead);

    joints.neck.rotation.y = basePose.neckRot.y + animState.headTrackYaw * 0.35 + Math.sin(t * 0.58) * 0.012;
    joints.head.rotation.y = basePose.headRot.y + animState.headTrackYaw * 0.65;
    joints.head.rotation.x = basePose.headRot.x + animState.headTrackPitch + breathSoft * 0.008;
    joints.head.rotation.z = basePose.headRot.z + Math.sin(t * 0.45) * 0.010;

    // Fine eyeball saccade / smooth gaze lock onto camera
    const residualYaw = desiredYaw - (joints.head.rotation.y + joints.neck.rotation.y);
    const residualPitch = desiredPitch - joints.head.rotation.x;
    const targetEyeYaw = THREE.MathUtils.clamp(residualYaw * 0.65, -0.26, 0.26);
    const targetEyePitch = THREE.MathUtils.clamp(residualPitch * 0.60, -0.18, 0.18);
    const dampEye = 1.0 - Math.exp(-9.0 * dt);
    animState.eyeYaw = THREE.MathUtils.lerp(animState.eyeYaw, targetEyeYaw, dampEye);
    animState.eyePitch = THREE.MathUtils.lerp(animState.eyePitch, targetEyePitch, dampEye);

    if (joints.leftEye && joints.rightEye) {
      joints.leftEye.rotation.y = animState.eyeYaw;
      joints.leftEye.rotation.x = animState.eyePitch;
      joints.rightEye.rotation.y = animState.eyeYaw;
      joints.rightEye.rotation.x = animState.eyePitch;
    }

    // 3. Natural eye blinks every 3.5s - 5.0s (fast close 35%, smooth open 65%)
    if (t >= animState.nextBlinkTime && animState.blinkProgress < 0) {
      animState.blinkProgress = 0;
      // Deterministic pseudo-random interval in [3.5, 5.0]s
      const frac = Math.abs(Math.sin(t * 12.9898) * 43758.5453) % 1;
      animState.nextBlinkTime = t + 3.5 + frac * 1.5;
    }
    let blinkAmount = 0;
    if (animState.blinkProgress >= 0) {
      animState.blinkProgress += dt / animState.blinkDuration;
      if (animState.blinkProgress >= 1.0) {
        animState.blinkProgress = -1;
        blinkAmount = 0;
      } else if (animState.blinkProgress < 0.35) {
        const u = animState.blinkProgress / 0.35;
        blinkAmount = u * u * (3 - 2 * u);
      } else {
        const u = (animState.blinkProgress - 0.35) / 0.65;
        blinkAmount = 1.0 - u * u * (3 - 2 * u);
      }
    }
    if (joints.leftUpperLid && joints.rightUpperLid) {
      const lidCloseRad = blinkAmount * 0.56 + Math.max(0, animState.eyePitch) * 0.35;
      joints.leftUpperLid.rotation.x = lidCloseRad;
      joints.rightUpperLid.rotation.x = lidCloseRad;
    }

    // 4. Miami Ocean Breeze sway on 68 layered wavy hair locks & gold hoop earrings
    const breezeGust = 0.65 + 0.35 * Math.sin(t * 0.62) + 0.18 * Math.sin(t * 1.48);
    for (let i = 0; i < animatedStrands.length; i++) {
      const s = animatedStrands[i];
      const waveA = Math.sin(t * s.speed + s.phase);
      const waveB = Math.cos(t * (s.speed * 0.73) + s.phase * 1.3);
      s.pivot.rotation.z = waveA * s.ampZ * breezeGust;
      s.pivot.rotation.x = waveB * s.ampX * breezeGust;
    }

    if (joints.leftEarring && joints.rightEarring) {
      const hoopSwing = Math.sin(t * 1.85) * 0.055 * breezeGust + Math.sin(t * 3.1) * 0.015;
      const hoopPitch = Math.cos(t * 1.45) * 0.035 * breezeGust;
      joints.leftEarring.rotation.z = animState.baseLeftEarringRot.z + hoopSwing;
      joints.leftEarring.rotation.x = animState.baseLeftEarringRot.x + hoopPitch;
      joints.rightEarring.rotation.z = animState.baseRightEarringRot.z + hoopSwing * 0.92 + 0.01;
      joints.rightEarring.rotation.x = animState.baseRightEarringRot.x - hoopPitch * 0.85;
    }

    // 5. Slow-pulsing Leonida GPS Ankle Monitor crimson/amber status LED & subtle phone screen glow
    const pulseWave = Math.pow(0.5 + 0.5 * Math.sin(t * 2.4), 3.0);
    const activeNormalLighting =
      currentViewMode === VIEW_MODES.VICE_NEON || currentViewMode === VIEW_MODES.CREAM_STUDIO;

    if (materials.ankleLed) {
      materials.ankleLed.emissiveIntensity = 0.45 + pulseWave * 2.85;
    }
    if (lights.ankleLedLight && activeNormalLighting) {
      const baseLed = currentViewMode === VIEW_MODES.CREAM_STUDIO ? 0.05 : 0.10;
      const peakLed = currentViewMode === VIEW_MODES.CREAM_STUDIO ? 0.14 : 0.34;
      lights.ankleLedLight.intensity = baseLed + pulseWave * peakLed;
    }
    if (lights.phoneLight && activeNormalLighting) {
      const basePhone = currentViewMode === VIEW_MODES.CREAM_STUDIO ? 0.15 : 0.34;
      lights.phoneLight.intensity = basePhone + Math.sin(t * 4.2) * 0.025;
    }
  }

  // Run one initial pose/update sync at t=0
  update(0, 0.016, tmpDefaultTarget);

  function getStats() {
    let triangles = 0;
    let vertices = 0;
    let meshes = 0;

    // traverseVisible dynamically counts ONLY the active head (procedural or mounted .glb) + body + visible hair!
    root.traverseVisible((obj) => {
      if (!obj.isMesh || obj.userData.isWireOverlay) return;
      meshes += 1;
      const geo = obj.geometry;
      if (!geo) return;
      const pos = geo.attributes.position;
      if (pos) vertices += pos.count;
      if (geo.index) {
        triangles += Math.floor(geo.index.count / 3);
      } else if (pos) {
        triangles += Math.floor(pos.count / 3);
      }
    });

    return { triangles, vertices, meshes };
  }

  // Expose locked required material keys cleanly (while preserving internal auxiliaries if needed)
  const exportedMaterials = {
    skin: materials.skin,
    lips: materials.lips,
    hair: materials.hair,
    jacket: materials.jacket,
    tankTop: materials.tankTop,
    denim: materials.denim,
    boots: materials.boots,
    gold: materials.gold,
    cornea: materials.cornea,
    iris: materials.iris,
    sclera: materials.sclera,
    phoneScreen: materials.phoneScreen,
    ankleMonitor: materials.ankleMonitor,
    ankleLed: materials.ankleLed,
  };

  return {
    root,
    joints,
    materials: exportedMaterials,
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
