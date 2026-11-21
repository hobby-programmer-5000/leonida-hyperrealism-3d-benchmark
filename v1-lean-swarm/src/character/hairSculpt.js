import * as THREE from 'three';
import {
  createCurvedLoft,
  createTaperedHairRibbon,
  ensureHairTangentAttribute,
  enableShadows,
} from './geometryUtils.js';

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Build Lucia's sculpted center-parted hairline scalp base dome hugging her cranium
 * while carving cleanly around her forehead, temples, and ears.
 */
function createScalpBase(hairMaterial) {
  const segU = 56;
  const segV = 36;
  const cols = segU + 1;
  const rows = segV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const tangents = new Float32Array(vertCount * 3);
  const indices = [];

  for (let iv = 0; iv <= segV; iv++) {
    const vf = iv / segV; // 0 = crown top, 1 = hairline border / nape
    for (let iu = 0; iu <= segU; iu++) {
      const uf = iu / segU;
      const theta = (uf - 0.5) * Math.PI * 2; // 0 = front (+Z), +-PI = back (-Z)
      const absT = Math.abs(theta);
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      // Compute natural hairline elevation angle phiMax as a function of azimuth theta:
      // Natural lower forehead hairline at front (theta~0), hugging temples cleanly, sweeping behind ears,
      // and extending smoothly down the back occiput to the nape (theta~PI)
      let phiMax;
      if (absT < 0.78) {
        // Natural lower forehead hairline (~y=+0.070 at center forehead, curving softly across temples!)
        const tNorm = absT / 0.78;
        phiMax = 0.96 + tNorm * tNorm * 0.24 - Math.exp(-(((theta - 0.07) / 0.16) ** 2)) * 0.04;
      } else if (absT < 1.85) {
        // Temple hugging snugly down toward sideburns then sweeping cleanly behind ears
        const tNorm = (absT - 0.78) / (1.85 - 0.78);
        const earCutout = Math.sin(tNorm * Math.PI) * 0.07;
        phiMax = THREE.MathUtils.lerp(1.20, 1.94, smoothstep(0, 1, tNorm)) - earCutout;
      } else {
        // Full occipital back skull coverage down to nape
        const tNorm = (absT - 1.85) / (Math.PI - 1.85);
        phiMax = THREE.MathUtils.lerp(1.94, 2.38, smoothstep(0, 1, tNorm));
      }

      const phi = 0.03 + vf * (phiMax - 0.03);
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);

      // Flush-tucked hairline border (zero floating forehead/temple gaps!) with plush volume over crown/back
      const borderTuck = smoothstep(0.74, 1.0, vf);
      const frontSideMask = smoothstep(-0.25, 0.55, cosT);
      const edgeTaper = 1.0 - Math.pow(borderTuck, 1.35);
      const partGroove = Math.exp(-(((theta - 0.06) / 0.14) ** 2)) * smoothstep(0.55, 0.08, vf) * 0.0035;
      const waveRelief = Math.sin(theta * 14.0 + vf * 5.0) * 0.0012 * edgeTaper;
      const volume =
        (0.0062 + 0.0048 * smoothstep(0.05, 0.50, vf)) * edgeTaper -
        borderTuck * (0.0022 + frontSideMask * 0.0042) -
        partGroove +
        waveRelief;

      const rx = 0.0718 + volume - frontSideMask * borderTuck * 0.0022;
      const ry = 0.1180 + volume * 0.85;
      const rz = 0.0880 + volume + smoothstep(0.2, -0.8, cosT) * 0.008;

      let x = sinP * sinT * rx;
      let y = cosP * ry;
      let z = sinP * cosT * rz;

      // Tuck nape slightly inward beneath occiput
      if (cosP < -0.25 && cosT < 0) {
        const napePull = smoothstep(-0.25, -0.72, cosP) * smoothstep(0, -0.7, cosT);
        z += napePull * 0.015;
        x *= 1.0 - napePull * 0.16;
      }

      const idx = iv * cols + iu;
      positions[idx * 3] = x;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = z;

      uvs[idx * 2] = uf * 3.0;
      uvs[idx * 2 + 1] = vf;

      // Hair growth tangent sweeps radially away from crown part and backward/downward
      const tx = cosP * sinT * 0.65 + Math.sign(sinT) * 0.20 * (1.0 - vf);
      const ty = -sinP;
      const tz = cosP * cosT * 0.65 - 0.32 * smoothstep(0.15, 0.85, vf);
      const invLen = 1.0 / Math.max(1e-5, Math.sqrt(tx * tx + ty * ty + tz * tz));
      tangents[idx * 3] = tx * invLen;
      tangents[idx * 3 + 1] = ty * invLen;
      tangents[idx * 3 + 2] = tz * invLen;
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
  geo.setAttribute('aHairTangent', new THREE.BufferAttribute(tangents, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const mesh = new THREE.Mesh(geo, hairMaterial);
  mesh.name = 'LuciaScalpHairCap';
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Build twin swept-back French/Dutch braided crown twists using 3 interlocking helical strands
 * along each crown-to-occiput spline path (genuine sculpted 3D plait silhouettes!).
 */
function createCrownBraids(hairMaterial) {
  const braidGroup = new THREE.Group();
  braidGroup.name = 'LuciaCrownBraids';

  for (const sideSign of [1, -1]) {
    const spinePts = [
      new THREE.Vector3(sideSign * 0.020, 0.104, 0.062),
      new THREE.Vector3(sideSign * 0.056, 0.088, 0.044),
      new THREE.Vector3(sideSign * 0.077, 0.056, 0.012),
      new THREE.Vector3(sideSign * 0.079, 0.020, -0.036),
      new THREE.Vector3(sideSign * 0.056, -0.012, -0.078),
      new THREE.Vector3(sideSign * 0.014, -0.026, -0.098),
    ];
    const spineCurve = new THREE.CatmullRomCurve3(spinePts);

    // 3 interlocking plait strands weaving tightly around the crown braid spline
    const sampleCount = 34;
    for (let strandIdx = 0; strandIdx < 3; strandIdx++) {
      const phaseOffset = (strandIdx / 3) * Math.PI * 2;
      const plaitPts = [];
      const tmpTan = new THREE.Vector3();
      const tmpOut = new THREE.Vector3();
      const tmpBin = new THREE.Vector3();

      for (let i = 0; i <= sampleCount; i++) {
        const t = i / sampleCount;
        const p = spineCurve.getPoint(t);
        spineCurve.getTangent(t, tmpTan).normalize();
        tmpOut.set(p.x, p.y * 0.45, p.z).normalize();
        tmpBin.crossVectors(tmpTan, tmpOut).normalize();

        // Figure-8 / braided helical displacement
        const freq = 10.5 * Math.PI * 2;
        const ampB = 0.0068 * (0.65 + 0.35 * Math.sin(t * Math.PI));
        const ampO = 0.0042 * (0.65 + 0.35 * Math.sin(t * Math.PI));
        const angle = t * freq + phaseOffset;

        const pt = p
          .clone()
          .addScaledVector(tmpBin, Math.sin(angle) * ampB)
          .addScaledVector(tmpOut, Math.cos(angle * 2.0) * ampO + 0.0045);
        plaitPts.push(pt);
      }

      const strandGeo = createCurvedLoft(plaitPts, {
        tubularSegments: 42,
        radialSegments: 7,
        radiusFn: (t) => {
          const env = 0.55 + 0.55 * Math.sin(t * Math.PI);
          return [0.0056 * env, 0.0048 * env];
        },
        withHairTangent: true,
        capStart: true,
        capEnd: true,
      });

      const strandMesh = new THREE.Mesh(strandGeo, hairMaterial);
      strandMesh.castShadow = true;
      strandMesh.receiveShadow = true;
      braidGroup.add(strandMesh);
    }
  }

  // Subtle woven hair tie / braid-join gather at back occiput
  const gatherGeo = new THREE.TorusGeometry(0.015, 0.0052, 10, 20);
  gatherGeo.scale(1.35, 0.72, 0.75);
  ensureHairTangentAttribute(gatherGeo, [1, 0, 0]);
  const gatherMesh = new THREE.Mesh(gatherGeo, hairMaterial);
  gatherMesh.position.set(0, -0.028, -0.098);
  gatherMesh.rotation.x = 0.18;
  braidGroup.add(gatherMesh);

  return braidGroup;
}

/**
 * Create 68 layered, curved, tapered wavy hair locks falling organically over Lucia's
 * cheeks (soft wispy tendrils), shoulders, and upper/mid back, with ocean-breeze sway metadata.
 */
function createLayeredHairStrands(hairMaterial) {
  const strandGroup = new THREE.Group();
  strandGroup.name = 'LuciaWavyHairStrands';
  const animatedStrands = [];
  const rand = mulberry32(6162026);

  function addAnimatedRibbon(worldPoints, { width, archDepth, twistRad, ampScale, lengthSegments = 18 }) {
    const rootPos = worldPoints[0].clone();
    const localPts = worldPoints.map((p) => p.clone().sub(rootPos));

    const pivot = new THREE.Group();
    pivot.position.copy(rootPos);

    const geo = createTaperedHairRibbon(localPts, {
      width,
      archDepth,
      lengthSegments,
      widthSegments: 4,
      twistRad,
    });
    const mesh = new THREE.Mesh(geo, hairMaterial);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    pivot.add(mesh);
    strandGroup.add(pivot);

    animatedStrands.push({
      pivot,
      phase: rand() * Math.PI * 2,
      speed: 0.95 + rand() * 0.55,
      ampX: (0.014 + rand() * 0.014) * ampScale,
      ampZ: (0.022 + rand() * 0.020) * ampScale,
    });
  }

  // --- TIER A: 12 Soft Curved Curtain Bangs & Face-Framing Locks (hugging forehead, temples & cheekbones!) ---
  for (const sideSign of [1, -1]) {
    // 2 soft center-parted sweeping forehead curtain layers curving smoothly along the upper forehead into temples
    for (let b = 0; b < 2; b++) {
      const bf = b * 0.5;
      const pts = [
        new THREE.Vector3(sideSign * (0.008 + bf * 0.012), 0.088 - bf * 0.006, 0.075 - bf * 0.004),
        new THREE.Vector3(sideSign * (0.036 + bf * 0.008), 0.074 - bf * 0.008, 0.074 - bf * 0.005),
        new THREE.Vector3(sideSign * (0.061 + bf * 0.006), 0.044 - bf * 0.008, 0.056 - bf * 0.008),
        new THREE.Vector3(sideSign * (0.072 + bf * 0.004), 0.002 - bf * 0.010, 0.032 - bf * 0.008),
        new THREE.Vector3(sideSign * (0.068 + bf * 0.005), -0.052 - bf * 0.014, 0.022 - bf * 0.008),
        new THREE.Vector3(sideSign * (0.074 + bf * 0.006), -0.108 - bf * 0.016, 0.028 - bf * 0.006),
      ];
      addAnimatedRibbon(pts, {
        width: 0.020 - bf * 0.004,
        archDepth: 0.0048,
        twistRad: sideSign * 0.28,
        ampScale: 0.72,
        lengthSegments: 18,
      });
    }

    // 4 close-draping wavy cheek/jaw framing locks hugging gracefully close to her face & collarbone
    for (let i = 0; i < 4; i++) {
      const f = i / 3;
      const startX = sideSign * (0.046 + f * 0.020);
      const startY = 0.068 - f * 0.022;
      const startZ = 0.044 - f * 0.032;

      const waveDir = sideSign * (0.006 + rand() * 0.005);
      const len = 0.21 + f * 0.05 + rand() * 0.02;

      const pts = [
        new THREE.Vector3(startX, startY, startZ),
        new THREE.Vector3(startX + sideSign * 0.016, startY - len * 0.28, startZ - 0.004 - f * 0.008),
        new THREE.Vector3(startX + sideSign * 0.014 + waveDir, startY - len * 0.56, startZ - 0.008 - f * 0.012),
        new THREE.Vector3(startX + sideSign * 0.012 - waveDir * 0.4, startY - len * 0.80, startZ + 0.004 - f * 0.012),
        new THREE.Vector3(startX + sideSign * 0.018, startY - len, startZ + 0.012 - f * 0.010),
      ];

      addAnimatedRibbon(pts, {
        width: 0.016 + (1.0 - f) * 0.004,
        archDepth: 0.0045,
        twistRad: sideSign * (0.38 + rand() * 0.30),
        ampScale: 0.95,
        lengthSegments: 16,
      });
    }
  }

  // --- TIER B: 22 Shoulder-Draping Layered Wavy Locks (pulled gracefully close — zero stiff A-frame flaps!) ---
  for (const sideSign of [1, -1]) {
    for (let i = 0; i < 11; i++) {
      const f = i / 10;
      const angle = sideSign * (1.66 + f * 0.78); // behind ear to rear lateral
      const rStart = 0.076 + (i % 2) * 0.005;
      const rootX = Math.sin(angle) * rStart;
      const rootZ = Math.cos(angle) * rStart - 0.014;
      const rootY = 0.036 - f * 0.042 + (rand() - 0.5) * 0.014;

      // Soft natural gravity cascade close along neck & shoulders (never flaring stiffly outward!)
      const drapeForward = (1.0 - f) * 0.042;
      const flareOut = sideSign * (0.014 + Math.sin(f * Math.PI) * 0.016 + rand() * 0.010);
      const dropLen = 0.25 + Math.sin(f * Math.PI * 0.85) * 0.06 + rand() * 0.035;
      const waveAmp = 0.010 + rand() * 0.008;
      const wavePhase = rand() * Math.PI * 2;

      const pts = [];
      const steps = 6;
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const sw = Math.sin(t * Math.PI * 2.5 + wavePhase) * waveAmp * smoothstep(0.12, 0.85, t);
        // Gentle rounded shoulder contour only near lower shoulder line (y ~ -0.17)
        const shoulderCurve = Math.exp(-(((t - 0.64) / 0.24) ** 2)) * 0.014;

        const px = rootX + flareOut * Math.pow(t, 0.95) + sideSign * shoulderCurve + sw * 0.55;
        const py = rootY - dropLen * t;
        const pz = rootZ + drapeForward * Math.pow(t, 1.25) - f * 0.034 * t + sw * 0.65;
        pts.push(new THREE.Vector3(px, py, pz));
      }

      addAnimatedRibbon(pts, {
        width: 0.022 + rand() * 0.008,
        archDepth: 0.0060,
        twistRad: sideSign * (0.48 + rand() * 0.48),
        ampScale: 0.95,
        lengthSegments: 18,
      });
    }
  }

  // --- TIER C: 36 Full Back Cascading Wavy Hair Veil (3 overlapping depth layers for lush 360° silhouette!) ---
  const backRows = [
    { count: 14, yBase: 0.018, zOut: -0.094, dropBase: 0.34, widthBase: 0.032, spreadX: 0.088 }, // outer crown wave veil
    { count: 12, yBase: -0.024, zOut: -0.098, dropBase: 0.31, widthBase: 0.030, spreadX: 0.078 }, // mid-occiput body layer
    { count: 10, yBase: -0.062, zOut: -0.084, dropBase: 0.25, widthBase: 0.026, spreadX: 0.064 }, // lower nape under-layer
  ];

  for (let rowIdx = 0; rowIdx < backRows.length; rowIdx++) {
    const row = backRows[rowIdx];
    for (let i = 0; i < row.count; i++) {
      const u = row.count > 1 ? (i / (row.count - 1)) * 2.0 - 1.0 : 0; // -1 .. +1 across back
      const rootX = u * row.spreadX + (rand() - 0.5) * 0.008;
      const rootY = row.yBase + (1.0 - u * u) * 0.018 + (rand() - 0.5) * 0.012;
      // Follow rounded occipital dome curvature
      const rootZ = row.zOut + u * u * 0.034 - rowIdx * 0.003;

      // V-shaped / U-shaped organic layered back hem (longest at center-back, slightly layered on edges)
      const dropLen = row.dropBase * (1.0 - 0.14 * u * u) + (rand() - 0.5) * 0.04;
      const waveAmpX = 0.010 + rand() * 0.010;
      const waveAmpZ = 0.014 + rand() * 0.012;
      const wavePhase = rand() * Math.PI * 2;
      const curlFreq = 2.1 + rand() * 0.9;

      const pts = [];
      const steps = 6;
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const env = smoothstep(0.08, 0.85, t);
        // Clear upper back & jacket collar smoothly (z pushes slightly back to -0.145 over shoulder blades)
        const backClearance = Math.sin(Math.min(1, t * 1.15) * Math.PI * 0.85) * 0.038;
        const px =
          rootX * (1.0 + t * 0.38) +
          Math.sin(t * Math.PI * curlFreq + wavePhase) * waveAmpX * env;
        const py = rootY - dropLen * t;
        const pz =
          rootZ -
          backClearance -
          rowIdx * 0.005 * t +
          Math.cos(t * Math.PI * curlFreq + wavePhase) * waveAmpZ * env;
        pts.push(new THREE.Vector3(px, py, pz));
      }

      addAnimatedRibbon(pts, {
        width: row.widthBase + (rand() - 0.5) * 0.008,
        archDepth: 0.0072,
        twistRad: (u >= 0 ? 1 : -1) * (0.4 + rand() * 0.65),
        ampScale: 0.85 + (rowIdx === 0 ? 0.35 : 0.0),
        lengthSegments: 20,
      });
    }
  }

  return { strandGroup, animatedStrands };
}

/**
 * Assemble Lucia's complete braided & layered wavy dark-espresso hair onto `hairRoot`.
 * Returns `{ animatedStrands }` for subtle Miami ocean-breeze sway in `update()`.
 */
export function buildLuciaHair(hairRoot, materials) {
  const scalp = createScalpBase(materials.hair);
  hairRoot.add(scalp);

  const braids = createCrownBraids(materials.hair);
  hairRoot.add(braids);

  const { strandGroup, animatedStrands } = createLayeredHairStrands(materials.hair);
  hairRoot.add(strandGroup);

  enableShadows(hairRoot, true, true);
  return { animatedStrands };
}
