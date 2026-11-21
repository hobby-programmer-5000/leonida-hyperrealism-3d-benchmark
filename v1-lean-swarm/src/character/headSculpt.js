import * as THREE from 'three';
import {
  createCurvedLoft,
  ensureThicknessAttribute,
  stitchSeamNormals,
  enableShadows,
} from './geometryUtils.js';

function gauss2D(x, y, cx, cy, sx, sy) {
  const dx = (x - cx) / sx;
  const dy = (y - cy) / sy;
  return Math.exp(-0.5 * (dx * dx + dy * dy));
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Evaluate Lucia's anatomically proportional 1/3-1/3-1/3 sculpted Latina cranial & facial surface:
 * - Crown at y = +0.118 (world Y = 1.678), hairline ~ +0.074, brows ~ +0.030, eyes at y = +0.014,
 *   nose base ~ -0.021, lips at y = -0.044, graceful oval/heart chin ending cleanly at y = -0.083.
 * - Closes cleanly underneath the jawline (submental plane) so the neck emerges organically beneath the jaw.
 */
function evalLuciaHeadSurface(theta, phi) {
  const sinP = Math.sin(phi);
  const cosP = Math.cos(phi);
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);

  const upperMask = smoothstep(-0.10, 0.55, cosP);
  const lowerMask = smoothstep(0.18, -0.78, cosP);
  const frontMask = smoothstep(-0.12, 0.42, cosT);
  const backMask = smoothstep(0.15, -0.55, cosT);

  // Authentic refined Latina female cranium & graceful oval-heart facial proportions
  let rx = 0.0715;
  let ryTop = 0.117;
  let ryBot = 0.083; // Shortened graceful lower face (chin ~3.6cm below mouth!)
  let rz = 0.0875;

  // Parietal width in upper cranium; soft balanced Latina oval-heart jawline (no sharp V-pinch!)
  rx += upperMask * backMask * 0.0055;
  rx -= lowerMask * (0.0122 + frontMask * 0.0078);

  // Occipital curve in back of skull; smooth taper beneath sub-occiput
  rz += backMask * smoothstep(-0.25, 0.45, cosP) * 0.010;
  rz -= lowerMask * backMask * 0.026;

  let x = sinP * sinT * rx;
  let y = cosP >= 0 ? cosP * ryTop : cosP * ryBot;
  let z = sinP * cosT * rz;

  // Subtle cranial dome lift so crown rests right at +0.1185
  if (cosP > 0) {
    y += Math.pow(cosP, 1.8) * 0.002;
  }

  // Crisp, clean submental under-jaw closure at bottom pole (phi > 2.42):
  // Sweeps cleanly from chin tip horizontally backward into upper neck center (zero chin-neck blob!)
  const underJaw = smoothstep(2.38, Math.PI, phi);
  if (underJaw > 0.0001) {
    // Keep front chin rounded at y = -0.082 while sweeping smoothly underneath toward throat (0, -0.074, -0.012)
    const throatTargetY = -0.076;
    const throatTargetZ = -0.014;
    const chinTuck = Math.pow(underJaw, 1.25);
    y = THREE.MathUtils.lerp(y, throatTargetY, chinTuck * 0.65);
    z = THREE.MathUtils.lerp(z, throatTargetZ, chinTuck * 0.78);
    x *= 1.0 - chinTuck * 0.45;
  }

  // --- ANATOMICAL FACIAL SCULPTING (Front Hemisphere) ---
  let thickness = 0.34;
  let lipWeight = 0.0;

  if (frontMask > 0.001 && phi < 2.85) {
    const absX = Math.abs(x);
    const fm = frontMask * smoothstep(2.85, 2.35, phi);

    // 1. Soft refined forehead plane & delicate temple contour
    const temple = gauss2D(absX, y, 0.061, 0.036, 0.014, 0.020);
    x -= Math.sign(x) * temple * 0.0028 * fm;
    z += gauss2D(absX, y, 0.0, 0.056, 0.044, 0.024) * 0.0038 * fm;

    // 2. Subtle feminine supraorbital brow arch
    const browArchY = 0.030 + gauss2D(absX, 0, 0.034, 0, 0.015, 1) * 0.003;
    const browRidge = gauss2D(absX, y, 0.027, browArchY, 0.020, 0.0075);
    z += browRidge * 0.0044 * fm;

    // Gentle glabella transition between brows
    z -= gauss2D(absX, y, 0.0, 0.023, 0.008, 0.006) * 0.0016 * fm;

    // 3. Recessed Almond Orbital Eye Sockets (centered at x = +-0.0295, y = +0.014 — ~1 eye-width apart!)
    const eyeCx = 0.0295;
    const eyeCy = 0.014;
    const dxEye = absX - eyeCx;
    const dyEye = y - eyeCy;
    const orbitOuter = Math.exp(-0.5 * ((dxEye / 0.0195) ** 2 + (dyEye / 0.0120) ** 2));
    const cantY = dyEye - dxEye * 0.095; // subtle graceful Latina almond outer lift
    const eyeAperture = Math.exp(-0.5 * ((dxEye / 0.0136) ** 2 + (cantY / 0.0066) ** 2));
    const tearDuct = gauss2D(absX, y, 0.0155, 0.0128, 0.0044, 0.0042);

    z -= orbitOuter * 0.0075 * fm;
    z -= eyeAperture * 0.0148 * fm;
    z -= tearDuct * 0.0048 * fm;

    // 4. Soft, Graceful Zygomatic Cheekbones & Balanced Oval-Heart Feminine Jawline
    const cheekBone = gauss2D(absX, y, 0.044, -0.006, 0.020, 0.017);
    const malarSoft = gauss2D(absX, y, 0.031, -0.015, 0.019, 0.016);
    x += Math.sign(x) * cheekBone * 0.0022 * fm;
    z += (cheekBone * 0.0046 + malarSoft * 0.0046) * fm;

    // Very subtle soft lower-cheek plane blending smoothly into mandibular jawline
    const buccal = gauss2D(absX, y, 0.041, -0.036, 0.015, 0.016);
    x -= Math.sign(x) * buccal * 0.0012 * fm;
    z -= buccal * 0.0014 * fm;

    // Softly defined feminine mandibular jaw curve & rounded chin (peaks at y = -0.072)
    const jawCurve = gauss2D(absX, y, 0.045, -0.052, 0.018, 0.017);
    x += Math.sign(x) * jawCurve * 0.0036 * fm;
    z += jawCurve * 0.0024 * fm;

    const chinRound = gauss2D(absX, y, 0.0, -0.072, 0.020, 0.013);
    z += chinRound * 0.0096 * fm;

    // 5. Sleek Sculpted Nose: Continuous Slender Bridge from Nasion to Defined Rounded Tip + Delicate Alae
    const bridgeTop = smoothstep(0.029, 0.012, y);
    const bridgeBot = smoothstep(-0.023, -0.012, y);
    const bridgeT = smoothstep(0.020, -0.016, y);
    const bridgeHalfW = 0.0042 + bridgeT * 0.0022;
    const bridgeDorsum = Math.exp(-0.5 * (absX / bridgeHalfW) ** 2) * bridgeTop * bridgeBot;
    const bridgeHeight = 0.0090 + bridgeT * 0.0118;

    const sideCarve = gauss2D(absX, y, 0.0132, -0.002, 0.0052, 0.014);

    // Refined feminine nasal tip, defined soft alar wings, and delicate shadowed nostril recesses
    const noseTip = gauss2D(absX, y, 0.0, -0.0162, 0.0068, 0.0064);
    const noseAla = gauss2D(absX, y, 0.0110, -0.0195, 0.0046, 0.0038);
    const alarCrease = gauss2D(absX, y, 0.0156, -0.0186, 0.0032, 0.0056);
    const nostrilCav = gauss2D(absX, y, 0.0066, -0.0226, 0.0034, 0.0026);
    const columella = gauss2D(absX, y, 0.0, -0.0214, 0.0025, 0.0038);

    z += (bridgeDorsum * bridgeHeight + noseTip * 0.0150 + noseAla * 0.0080 + columella * 0.0058) * fm;
    x += Math.sign(x) * noseAla * 0.0024 * fm;
    z -= (sideCarve * 0.0028 + alarCrease * 0.0028 + nostrilCav * 0.0080) * fm;
    y += nostrilCav * 0.0022 * fm;

    // Warm dermal SSS translucency on nasal tip & alar wings
    thickness += (noseTip * 0.50 + noseAla * 0.52) * fm;

    // 6. Sculpted Philtrum Columns, Soft Modiolus Lip-Corner Dimples & Full Latina Lips
    const philtrumDimple = gauss2D(absX, y, 0.0, -0.0302, 0.0038, 0.0058);
    const philtrumRidges = gauss2D(absX, y, 0.0058, -0.0312, 0.0028, 0.0060);
    z -= philtrumDimple * 0.0028 * fm;
    z += philtrumRidges * 0.0022 * fm;

    // Soft dental barrel fullness supporting mouth area
    const mouthBarrel = gauss2D(absX, y, 0.0, -0.0445, 0.029, 0.019);
    z += mouthBarrel * 0.0086 * fm;

    // Sculpted Upper Lip with gentle Cupid's bow peaks at x = +-0.0065
    const lipSpanX = smoothstep(0.0278, 0.010, absX);
    const cupidsBowY =
      -0.0380 +
      gauss2D(absX, 0, 0.0066, 0, 0.0054, 1) * 0.0024 -
      gauss2D(absX, 0, 0.0, 0, 0.0038, 1) * 0.0015;
    const upperLip = Math.exp(-0.5 * ((y - cupidsBowY) / 0.0045) ** 2) * lipSpanX;
    const upperTubercle = gauss2D(absX, y, 0.0, -0.0402, 0.0064, 0.0035);

    // Full Rounded Lower Lip Pillow
    const lowerLipY = -0.0492 + (absX / 0.025) ** 2 * 0.0026;
    const lowerLip = Math.exp(-0.5 * ((y - lowerLipY) / 0.0057) ** 2) * smoothstep(0.0262, 0.0085, absX);

    // Subtle crisp oral parting crease + soft modiolus lip-corner dimples blending cleanly into cheeks
    const partingY = -0.0438 + (absX / 0.025) ** 2 * 0.0016;
    const partingCrease = Math.exp(-0.5 * ((y - partingY) / 0.0018) ** 2) * smoothstep(0.0270, 0.015, absX);
    const cornerDimple = gauss2D(absX, y, 0.0242, -0.0430, 0.0044, 0.0046);
    const modiolusPad = gauss2D(absX, y, 0.0315, -0.0438, 0.0075, 0.0085);

    // Gentle mentolabial fold beneath lower lip separating lip pillow from softly rounded chin
    const mentolabial = gauss2D(absX, y, 0.0, -0.0608, 0.018, 0.0056);

    z += (upperLip * 0.0080 + upperTubercle * 0.0028 + lowerLip * 0.0092 + modiolusPad * 0.0024) * fm;
    z -= (partingCrease * 0.0064 + cornerDimple * 0.0044 + mentolabial * 0.0050) * fm;

    lipWeight = Math.min(1.0, (upperLip + lowerLip) * 1.18) * fm;
    thickness += lipWeight * 0.48 + cheekBone * 0.14 * fm;
  }

  // Warm SSS near ear attachments
  const sideWarmth = smoothstep(0.054, 0.070, Math.abs(x)) * smoothstep(-0.03, 0.03, y);
  thickness = Math.min(1.0, thickness + sideWarmth * 0.18);

  return { x, y, z, thickness, lipWeight };
}

/**
 * Build the primary high-resolution (96 x 84) parametric closed sculpted head mesh.
 */
function createHeadMesh(skinMaterial) {
  const segU = 96;
  const segV = 84;
  const cols = segU + 1;
  const rows = segV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const thicknesses = new Float32Array(vertCount);
  const indices = [];

  for (let iv = 0; iv <= segV; iv++) {
    const vFrac = iv / segV; // 0 = crown pole, 1 = closed submental throat base
    const phi = 0.032 + vFrac * (Math.PI - 0.064);
    const uvV = 1.0 - vFrac;

    for (let iu = 0; iu <= segU; iu++) {
      const uFrac = iu / segU; // 0.5 = front midline (+Z)
      const theta = (uFrac - 0.5) * Math.PI * 2;

      const s = evalLuciaHeadSurface(theta, phi);
      const idx = iv * cols + iu;
      positions[idx * 3] = s.x;
      positions[idx * 3 + 1] = s.y;
      positions[idx * 3 + 2] = s.z;
      uvs[idx * 2] = uFrac;
      uvs[idx * 2 + 1] = uvV;
      thicknesses[idx] = s.thickness;
    }
  }

  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * cols + iu;
      const b = (iv + 1) * cols + iu;
      const c = (iv + 1) * cols + (iu + 1);
      const d = iv * cols + (iu + 1);
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('aThickness', new THREE.BufferAttribute(thicknesses, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  stitchSeamNormals(geo, rows, segU);

  const mesh = new THREE.Mesh(geo, skinMaterial);
  mesh.name = 'LuciaHeadSkin';
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Precision-fitted organic almond/Cupid's-bow vermilion lip sculpt (~4.8cm wide)
 * aligned accurately to y = -0.0438 with subtle darker parting crease & satin SSS rose sheen.
 */
function createLipsOverlayMesh(lipsMaterial) {
  const segU = 48;
  const segV = 24;
  const cols = segU + 1;
  const rows = segV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const thicknesses = new Float32Array(vertCount);
  const indices = [];

  // Calibrated to exact phi where y = -0.0438 on lower face (cos(phi) = -0.0438 / 0.083 = -0.528 => phi ~ 2.127)
  const thetaSpan = 0.60; // full sculpted ~4.8cm Latina lips

  for (let iv = 0; iv <= segV; iv++) {
    const vf = iv / segV; // 0 = upper vermilion border, 0.5 = oral parting line, 1 = lower vermilion border
    for (let iu = 0; iu <= segU; iu++) {
      const uf = iu / segU; // 0 = right corner, 1 = left corner
      const s = (uf - 0.5) * 2.0; // -1 .. +1
      const absS = Math.abs(s);
      const theta = s * thetaSpan;

      const cornerPinch = Math.pow(Math.max(0.0, 1.0 - absS * absS), 0.72);
      // Graceful Cupid's bow peaks at |s| ~ 0.25 with soft central dip
      const bowPeak = Math.exp(-(((absS - 0.26) / 0.22) ** 2)) * 0.022 - Math.exp(-((absS / 0.14) ** 2)) * 0.013;

      const phiMid = 2.126 - absS * absS * 0.016;
      const phiTop = phiMid - (0.072 * cornerPinch + Math.max(0, bowPeak) * cornerPinch);
      const phiBot = phiMid + 0.092 * cornerPinch;
      const phi = THREE.MathUtils.lerp(phiTop, phiBot, vf);

      const surf = evalLuciaHeadSurface(theta, phi);

      const vDist = Math.abs(vf - 0.5) * 2.0;
      const edgeFade = smoothstep(1.0, 0.80, vDist) * smoothstep(1.0, 0.84, absS);
      // Crisp darker inner parting groove right at vf = 0.5
      const partingDip = Math.exp(-(((vf - 0.5) / 0.085) ** 2)) * (1.0 - absS * 0.35) * 0.00055;
      const zOffset = THREE.MathUtils.lerp(-0.0004, 0.00095, edgeFade) - partingDip;

      const idx = iv * cols + iu;
      positions[idx * 3] = surf.x;
      positions[idx * 3 + 1] = surf.y;
      positions[idx * 3 + 2] = surf.z + zOffset;
      uvs[idx * 2] = uf;
      uvs[idx * 2 + 1] = 1.0 - vf;
      thicknesses[idx] = 0.86;
    }
  }

  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * cols + iu;
      const b = (iv + 1) * cols + iu;
      const c = (iv + 1) * cols + (iu + 1);
      const d = iv * cols + (iu + 1);
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('aThickness', new THREE.BufferAttribute(thicknesses, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const mesh = new THREE.Mesh(geo, lipsMaterial);
  mesh.name = 'LuciaLips';
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Build a multi-layer hyper-real human eye assembly (sclera + spherical-cap fibrous dark brown iris
 * + domed clearcoat cornea + caruncle + articulated almond upper eyelid with dark lash line & 18 curved lashes).
 */
function createEyeAssembly(sideSign, materials) {
  // sideSign: +1 = left eye (+X), -1 = right eye (-X) — spaced cleanly ~1 eye-width apart!
  const eyePos = new THREE.Vector3(sideSign * 0.0295, 0.014, 0.0685);
  const eyeSocketGroup = new THREE.Group();
  eyeSocketGroup.name = sideSign > 0 ? 'LeftEyeSocket' : 'RightEyeSocket';
  eyeSocketGroup.position.copy(eyePos);

  const eyeJoint = new THREE.Group();
  eyeJoint.name = sideSign > 0 ? 'leftEye' : 'rightEye';
  eyeSocketGroup.add(eyeJoint);

  // 1. Sclera eyeball sphere (radius = 12.2mm)
  const scleraGeo = new THREE.SphereGeometry(0.0122, 32, 24);
  scleraGeo.rotateY(-Math.PI * 0.5);
  const scleraMesh = new THREE.Mesh(scleraGeo, materials.sclera);
  scleraMesh.name = sideSign > 0 ? 'LeftSclera' : 'RightSclera';
  scleraMesh.castShadow = false;
  scleraMesh.receiveShadow = true;
  eyeJoint.add(scleraMesh);

  // 2. Multi-Ring Spherical Cap Dark Brown Iris (+0.25mm cleanly proud of 0.0122 sclera everywhere -> ZERO clipping!)
  const irisSphereR = 0.01245;
  const irisRadius = 0.0066;
  const irisThetaLen = Math.asin(irisRadius / irisSphereR);
  const irisGeo = new THREE.SphereGeometry(irisSphereR, 36, 16, 0, Math.PI * 2, 0, irisThetaLen);
  irisGeo.rotateX(Math.PI * 0.5);
  const iPos = irisGeo.attributes.position;
  const iUv = irisGeo.attributes.uv;
  for (let i = 0; i < iPos.count; i++) {
    const ix = iPos.getX(i);
    const iy = iPos.getY(i);
    iUv.setXY(i, 0.5 + ix / (2.0 * irisRadius), 0.5 + iy / (2.0 * irisRadius));
  }
  iUv.needsUpdate = true;
  irisGeo.computeVertexNormals();
  const irisMesh = new THREE.Mesh(irisGeo, materials.iris);
  irisMesh.name = sideSign > 0 ? 'LeftIris' : 'RightIris';
  eyeJoint.add(irisMesh);

  // 3. Separate Specular-Only Domed Cornea Layer (crisp bright catchlights, zero white haze)
  const corneaGeo = new THREE.SphereGeometry(0.01275, 32, 24, 0, Math.PI * 2, 0, Math.PI * 0.44);
  corneaGeo.rotateX(Math.PI * 0.5);
  const cPos = corneaGeo.attributes.position;
  for (let i = 0; i < cPos.count; i++) {
    const cz = cPos.getZ(i);
    if (cz > 0.006) {
      cPos.setZ(i, cz + Math.pow((cz - 0.006) / 0.0068, 2.0) * 0.00075);
    }
  }
  corneaGeo.computeVertexNormals();
  const corneaMesh = new THREE.Mesh(corneaGeo, materials.cornea);
  corneaMesh.name = sideSign > 0 ? 'LeftCornea' : 'RightCornea';
  corneaMesh.userData.isCornea = true;
  corneaMesh.renderOrder = 3;
  eyeJoint.add(corneaMesh);

  // 4. Delicate medial tear duct (lacrimal caruncle)
  const caruncleGeo = new THREE.SphereGeometry(0.0022, 12, 10);
  caruncleGeo.scale(1.12, 0.68, 0.72);
  ensureThicknessAttribute(caruncleGeo, 0.85);
  const caruncleMesh = new THREE.Mesh(caruncleGeo, materials.lips);
  caruncleMesh.position.set(-sideSign * 0.0125, -0.0012, 0.0052);
  eyeSocketGroup.add(caruncleMesh);

  // 5. Articulated Upper Eyelid Joint (tight sculpted almond fold hugging eye cleanly!)
  const upperLidJoint = new THREE.Group();
  upperLidJoint.name = sideSign > 0 ? 'leftUpperLid' : 'rightUpperLid';
  eyeSocketGroup.add(upperLidJoint);

  const lidU = 28;
  const lidV = 12;
  const uPos = [];
  const uUv = [];
  const uThick = [];
  const uIdx = [];
  const Rlid = 0.0135;

  for (let iv = 0; iv <= lidV; iv++) {
    const vf = iv / lidV; // 0 = upper crease fold, 1 = lower lash edge
    for (let iu = 0; iu <= lidU; iu++) {
      const uf = iu / lidU;
      const s = (uf - 0.5) * 2.0; // -1 .. +1
      const az = sideSign * s * 1.04;
      const archLift = Math.cos(s * Math.PI * 0.5) * 0.25 + s * 0.05;
      const elTop = 0.86 - Math.abs(s) * 0.24;
      const elBot = 0.020 + archLift;
      const el = THREE.MathUtils.lerp(elTop, elBot, vf);

      // Sleek tight lid fold crease
      const marginThick = Math.sin(vf * Math.PI) * 0.0011 + (vf > 0.84 ? 0.0004 : 0.0);
      const r = Rlid + marginThick;

      uPos.push(r * Math.cos(el) * Math.sin(az), r * Math.sin(el), r * Math.cos(el) * Math.cos(az));
      uUv.push(0.5 + sideSign * 0.082 + s * 0.022, 0.562 + (1 - vf) * 0.018);
      uThick.push(0.70);
    }
  }
  const cols = lidU + 1;
  for (let iv = 0; iv < lidV; iv++) {
    for (let iu = 0; iu < lidU; iu++) {
      const a = iv * cols + iu;
      const b = (iv + 1) * cols + iu;
      const c = (iv + 1) * cols + (iu + 1);
      const d = iv * cols + (iu + 1);
      if (sideSign > 0) {
        uIdx.push(a, b, d, b, c, d);
      } else {
        uIdx.push(a, d, b, b, d, c);
      }
    }
  }
  const upperLidGeo = new THREE.BufferGeometry();
  upperLidGeo.setAttribute('position', new THREE.Float32BufferAttribute(uPos, 3));
  upperLidGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uUv, 2));
  upperLidGeo.setAttribute('aThickness', new THREE.Float32BufferAttribute(uThick, 1));
  upperLidGeo.setIndex(uIdx);
  upperLidGeo.computeVertexNormals();

  const upperLidMesh = new THREE.Mesh(upperLidGeo, materials.eyelidSkin || materials.skin);
  upperLidMesh.name = sideSign > 0 ? 'LeftUpperEyelid' : 'RightUpperEyelid';
  upperLidMesh.castShadow = true;
  upperLidMesh.receiveShadow = true;
  upperLidJoint.add(upperLidMesh);

  // Defined smoky dark upper lash-line rim + 18 curved eyelashes moving with blink
  const lashLinePts = [];
  for (let i = 0; i <= 14; i++) {
    const uf = i / 14;
    const s = (uf - 0.5) * 2.0;
    const az = sideSign * s * 0.96;
    const archLift = Math.cos(s * Math.PI * 0.5) * 0.25 + s * 0.05;
    const el = 0.018 + archLift;
    const r = Rlid + 0.00055;
    lashLinePts.push(new THREE.Vector3(r * Math.cos(el) * Math.sin(az), r * Math.sin(el), r * Math.cos(el) * Math.cos(az)));
  }
  const lashLineGeo = createCurvedLoft(lashLinePts, {
    tubularSegments: 16,
    radialSegments: 6,
    radiusFn: (t) => {
      const taper = Math.sin(t * Math.PI);
      const outerWing = smoothstep(0.55, 0.95, t) * 0.00035;
      return [0.00095 * (0.4 + 0.7 * taper) + outerWing, 0.00085 * (0.4 + 0.7 * taper) + outerWing];
    },
    withHairTangent: true,
  });
  upperLidJoint.add(new THREE.Mesh(lashLineGeo, materials.hair));

  const lashCount = 18;
  for (let k = 0; k < lashCount; k++) {
    const uf = 0.08 + (k / (lashCount - 1)) * 0.84;
    const s = (uf - 0.5) * 2.0;
    const az = sideSign * s * 0.92;
    const archLift = Math.cos(s * Math.PI * 0.5) * 0.25 + s * 0.05;
    const el = 0.016 + archLift;
    const r = Rlid + 0.00055;

    const rootPt = new THREE.Vector3(r * Math.cos(el) * Math.sin(az), r * Math.sin(el), r * Math.cos(el) * Math.cos(az));
    const lashLen = 0.0040 + smoothstep(-0.5, 0.85, s) * 0.0036;
    const outFan = sideSign * (0.0006 + Math.max(0, s) * 0.0024);
    const midPt = rootPt.clone().add(new THREE.Vector3(outFan * 0.45, 0.0003, lashLen * 0.55));
    const tipPt = rootPt.clone().add(new THREE.Vector3(outFan, lashLen * 0.44, lashLen * 0.85));

    const lashGeo = createCurvedLoft([rootPt, midPt, tipPt], {
      tubularSegments: 4,
      radialSegments: 4,
      radiusFn: (t) => {
        const w = 0.00036 * (1.0 - t * 0.82);
        return [w, w];
      },
      withHairTangent: true,
      capStart: false,
      capEnd: true,
    });
    upperLidJoint.add(new THREE.Mesh(lashGeo, materials.hair));
  }

  // 6. Subtle Soft Lower Eyelid Margin (tucked snugly & matte-warm -> ZERO cool cyan specular rim!)
  const lowerPts = [];
  for (let i = 0; i <= 16; i++) {
    const uf = i / 16;
    const s = (uf - 0.5) * 2.0;
    const az = sideSign * s * 0.96;
    const el = -0.31 * Math.cos(s * Math.PI * 0.5) + s * 0.045 - 0.028;
    const r = Rlid - 0.0002;
    lowerPts.push(new THREE.Vector3(r * Math.cos(el) * Math.sin(az), r * Math.sin(el) - 0.0005, r * Math.cos(el) * Math.cos(az)));
  }
  const lowerLidGeo = createCurvedLoft(lowerPts, {
    tubularSegments: 18,
    radialSegments: 8,
    radiusFn: (t) => {
      const env = Math.sin(t * Math.PI);
      return [0.00115 * (0.45 + 0.60 * env), 0.00145 * (0.45 + 0.60 * env)];
    },
    thicknessFn: () => 0.64,
  });
  const lowerLidMesh = new THREE.Mesh(lowerLidGeo, materials.eyelidSkin || materials.skin);
  lowerLidMesh.name = sideSign > 0 ? 'LeftLowerEyelid' : 'RightLowerEyelid';
  lowerLidMesh.receiveShadow = true;
  eyeSocketGroup.add(lowerLidMesh);

  // Soft smoky lower lash-line accent hugging lower lid edge
  const lowerLashGeo = createCurvedLoft(
    lowerPts.slice(2, 15).map((p) => p.clone().add(new THREE.Vector3(0, 0.0009, 0.0006))),
    {
      tubularSegments: 12,
      radialSegments: 5,
      radiusFn: (t) => {
        const w = 0.00046 * Math.sin(t * Math.PI);
        return [w, w];
      },
      withHairTangent: true,
    }
  );
  eyeSocketGroup.add(new THREE.Mesh(lowerLashGeo, materials.hair));

  return { eyeSocketGroup, eyeJoint, upperLidJoint };
}

/**
 * Build graceful, curved, tapered Latina eyebrows conforming 100% FLUSH to the sculpted brow ridge
 * (sampled directly on `evalLuciaHeadSurface` + 1.0mm lift -> ZERO floating thick dark bars!).
 */
function createEyebrows(hairMaterial) {
  const group = new THREE.Group();
  group.name = 'LuciaEyebrows';

  for (const sideSign of [1, -1]) {
    // Sample 7 points along the exact sculpted brow ridge curve in (theta, phi) space
    // phi ~ 1.32 is y ~ +0.029 (inner brow), arching to phi ~ 1.275 (y ~ +0.0345 apex), tapering out to phi ~ 1.335
    const browSpec = [
      [0.145, 1.328], // inner brow head (softly above medial canthus)
      [0.245, 1.304],
      [0.365, 1.284],
      [0.490, 1.276], // graceful defined feminine arch apex
      [0.605, 1.292],
      [0.715, 1.322],
      [0.805, 1.356], // slender feathered outer tail
    ];

    const browPts = browSpec.map(([thMag, phi]) => {
      const s = evalLuciaHeadSurface(sideSign * thMag, phi);
      // Offset strictly +0.9mm radially outward so brow sits completely flush against skin
      const len = Math.max(1e-5, Math.sqrt(s.x * s.x + s.z * s.z));
      return new THREE.Vector3(s.x + (s.x / len) * 0.0008, s.y, s.z + (s.z / len) * 0.0010);
    });

    const browGeo = createCurvedLoft(browPts, {
      tubularSegments: 24,
      radialSegments: 8,
      radiusFn: (t) => {
        // Tapered natural brow profile: soft rounded head, sleek body, fine pointed outer tail
        const headEase = smoothstep(0.0, 0.16, t);
        const tailTaper = 1.0 - smoothstep(0.48, 1.0, t) * 0.82;
        const height = 0.0024 * (0.35 + 0.65 * headEase) * tailTaper;
        const depth = 0.0011 * (0.40 + 0.60 * headEase) * tailTaper;
        return [depth, height];
      },
      withHairTangent: true,
    });
    const browMesh = new THREE.Mesh(browGeo, hairMaterial);
    browMesh.castShadow = false;
    browMesh.receiveShadow = true;
    group.add(browMesh);
  }

  return group;
}

/**
 * Build sculpted anatomical external ear (pinna, helix rim, antihelix, tragus, fleshy earlobe)
 * with high dermal SSS thickness + pierced 18k gold hoop earring pivot.
 */
function createEarAndEarring(sideSign, materials) {
  const earGroup = new THREE.Group();
  earGroup.name = sideSign > 0 ? 'LeftEarGroup' : 'RightEarGroup';
  earGroup.position.set(sideSign * 0.0685, 0.002, -0.0075);
  earGroup.rotation.set(0.08, -sideSign * 0.34, -sideSign * 0.14);

  // 1. Cupped concha / pinna backing bowl
  const pinnaGeo = new THREE.SphereGeometry(0.0188, 22, 18);
  pinnaGeo.scale(0.32, 1.24, 0.78);
  const pPos = pinnaGeo.attributes.position;
  for (let i = 0; i < pPos.count; i++) {
    const px = pPos.getX(i);
    const py = pPos.getY(i);
    const pz = pPos.getZ(i);
    const isOuter = px * sideSign > 0;
    if (isOuter && Math.abs(py) < 0.014 && pz > -0.006) {
      pPos.setX(i, px - sideSign * 0.0036 * Math.exp(-((py / 0.011) ** 2 + ((pz - 0.001) / 0.009) ** 2)));
    }
    if (py < -0.009) {
      pPos.setZ(i, pz + (-py - 0.009) * 0.25);
    }
  }
  pinnaGeo.computeVertexNormals();
  ensureThicknessAttribute(pinnaGeo, 0.94);
  const earSkinMat = materials.bodySkin || materials.skin;
  const pinnaMesh = new THREE.Mesh(pinnaGeo, earSkinMat);
  pinnaMesh.castShadow = true;
  pinnaMesh.receiveShadow = true;
  earGroup.add(pinnaMesh);

  // 2. Sculpted outer rolled Helix C-rim sweeping cleanly into fleshy earlobe
  const helixPts = [
    new THREE.Vector3(sideSign * 0.0022, 0.0050, 0.0082),
    new THREE.Vector3(sideSign * 0.0038, 0.0215, 0.0062),
    new THREE.Vector3(sideSign * 0.0046, 0.0240, -0.0052),
    new THREE.Vector3(sideSign * 0.0040, 0.0095, -0.0138),
    new THREE.Vector3(sideSign * 0.0030, -0.0100, -0.0110),
    new THREE.Vector3(sideSign * 0.0024, -0.0235, -0.0015),
    new THREE.Vector3(sideSign * 0.0012, -0.0215, 0.0076),
  ];
  const helixGeo = createCurvedLoft(helixPts, {
    tubularSegments: 24,
    radialSegments: 10,
    radiusFn: (t) => {
      const lobeFull = smoothstep(0.68, 0.92, t) * 0.0024;
      return [0.0028 + lobeFull, 0.0034 + lobeFull];
    },
    thicknessFn: () => 0.96,
  });
  const helixMesh = new THREE.Mesh(helixGeo, earSkinMat);
  helixMesh.castShadow = true;
  helixMesh.receiveShadow = true;
  earGroup.add(helixMesh);

  // 3. Inner Antihelix ridge & Tragus nub
  const antiHelixPts = [
    new THREE.Vector3(sideSign * 0.0036, 0.015, 0.001),
    new THREE.Vector3(sideSign * 0.0046, 0.0055, -0.0065),
    new THREE.Vector3(sideSign * 0.0040, -0.0105, -0.0048),
  ];
  const antiHelixGeo = createCurvedLoft(antiHelixPts, {
    tubularSegments: 12,
    radialSegments: 8,
    radiusFn: () => [0.0022, 0.0026],
    thicknessFn: () => 0.90,
  });
  earGroup.add(new THREE.Mesh(antiHelixGeo, earSkinMat));

  const tragusGeo = new THREE.SphereGeometry(0.0033, 10, 8);
  tragusGeo.scale(0.85, 1.32, 0.72);
  ensureThicknessAttribute(tragusGeo, 0.90);
  const tragusMesh = new THREE.Mesh(tragusGeo, earSkinMat);
  tragusMesh.position.set(sideSign * 0.0030, -0.0042, 0.0088);
  earGroup.add(tragusMesh);

  // 4. Pierced Gold Hoop Earring Joint
  const earringJoint = new THREE.Group();
  earringJoint.name = sideSign > 0 ? 'leftEarring' : 'rightEarring';
  earringJoint.position.set(sideSign * 0.0030, -0.0235, 0.0015);
  earringJoint.rotation.set(-0.08, sideSign * 0.14, sideSign * 0.14);
  earGroup.add(earringJoint);

  const hoopRadius = 0.0168;
  const hoopGeo = new THREE.TorusGeometry(hoopRadius, 0.00125, 16, 42);
  hoopGeo.rotateY(Math.PI * 0.5 - sideSign * 0.18);
  const hoopMesh = new THREE.Mesh(hoopGeo, materials.gold);
  hoopMesh.position.set(0, -hoopRadius + 0.0022, 0);
  hoopMesh.castShadow = true;
  earringJoint.add(hoopMesh);

  const claspGeo = new THREE.SphereGeometry(0.0020, 10, 8);
  const claspMesh = new THREE.Mesh(claspGeo, materials.gold);
  claspMesh.position.set(0, 0.0005, 0);
  earringJoint.add(claspMesh);

  return { earGroup, earringJoint };
}

/**
 * Assemble Lucia's complete sculpted head, facial features, multi-layer eyes, lids, eyebrows,
 * ears, and pierced gold hoop earrings onto `headJoint`.
 */
export function buildLuciaHead(headJoint, materials) {
  const proceduralHeadGroup = new THREE.Group();
  proceduralHeadGroup.name = 'LuciaProceduralHeadGroup';
  headJoint.add(proceduralHeadGroup);

  const headSkin = createHeadMesh(materials.skin);
  proceduralHeadGroup.add(headSkin);

  const lipsMesh = createLipsOverlayMesh(materials.lips);
  proceduralHeadGroup.add(lipsMesh);

  const leftEyeAsm = createEyeAssembly(1, materials);
  const rightEyeAsm = createEyeAssembly(-1, materials);
  proceduralHeadGroup.add(leftEyeAsm.eyeSocketGroup);
  proceduralHeadGroup.add(rightEyeAsm.eyeSocketGroup);

  const eyebrows = createEyebrows(materials.hair);
  proceduralHeadGroup.add(eyebrows);

  const leftEarAsm = createEarAndEarring(1, materials);
  const rightEarAsm = createEarAndEarring(-1, materials);
  proceduralHeadGroup.add(leftEarAsm.earGroup);
  proceduralHeadGroup.add(rightEarAsm.earGroup);

  enableShadows(proceduralHeadGroup, true, true);
  proceduralHeadGroup.traverse((child) => {
    if (
      child.isMesh &&
      (child.userData.isCornea ||
        child.name === 'LuciaLips' ||
        child.name.includes('Sclera') ||
        child.name.includes('Iris'))
    ) {
      child.castShadow = false;
    }
  });

  return {
    proceduralHeadGroup,
    leftEye: leftEyeAsm.eyeJoint,
    rightEye: rightEyeAsm.eyeJoint,
    leftUpperLid: leftEyeAsm.upperLidJoint,
    rightUpperLid: rightEyeAsm.upperLidJoint,
    leftEarring: leftEarAsm.earringJoint,
    rightEarring: rightEarAsm.earringJoint,
  };
}
