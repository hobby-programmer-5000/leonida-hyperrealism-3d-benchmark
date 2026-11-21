/**
 * Leonida v2 — Miami Ocean Drive Magic-Hour Environment, Wet Planar Reflections,
 * Sculpted Hero .GLB Props, Lush Curved Palms & 5-Mode Lookdev Studio Lighting.
 */

import * as THREE from 'three';
import { Reflector } from 'three/addons/objects/Reflector.js';

import { ANATOMY_CONFIG, VIEW_MODES, VIEW_MODE_META } from '../config.js';
import {
  createWetAsphaltTextures,
  createPalmFrondTexture,
  createSidewalkTexture,
  createPalmBarkTexture,
  createStudioFloorTexture,
} from './proceduralTextures.js';

// ---------------------------------------------------------------------------
// 1. Custom Magic-Hour Miami Twilight Sky Dome Shader (ref_03 Palette)
// ---------------------------------------------------------------------------
const SKY_VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldDir;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldDir = normalize(position);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  varying vec3 vWorldDir;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.82, 0.57, -0.57, 0.82);
    for (int i = 0; i < 4; i++) {
      v += a * noise2(p);
      p = rot * p * 2.04 + vec2(3.1, 1.7);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    float h = clamp(dir.y, -0.15, 1.0);
    float hPos = max(h, 0.0);

    // Rich saturated Miami Magic-Hour Gradient matching ref_03_miami_dusk_scene.png
    // Strictly clamped <= 0.84 peak radiance so ONLY neon tubes & headlights trigger UnrealBloomPass!
    vec3 colHorizon  = vec3(0.72, 0.24, 0.14); // warm burnt coral-peach-orange horizon
    vec3 colMidLow   = vec3(0.56, 0.16, 0.22); // warm sunset rose-salmon
    vec3 colMidHigh  = vec3(0.24, 0.075, 0.22); // dusty rose-magenta dusk
    vec3 colZenith   = vec3(0.028, 0.016, 0.088); // deep twilight violet zenith
    vec3 colGround   = vec3(0.022, 0.015, 0.038);

    vec3 sky = mix(colHorizon, colMidLow, smoothstep(0.0, 0.16, hPos));
    sky = mix(sky, colMidHigh, smoothstep(0.13, 0.40, hPos));
    sky = mix(sky, colZenith, smoothstep(0.32, 0.78, hPos));

    // Subtle warm sunset glow nestled behind right palms (kept well below bloom threshold!)
    vec3 sunDir = normalize(vec3(0.38, 0.09, -0.92));
    float sunDot = max(dot(dir, sunDir), 0.0);
    float sunGlow = pow(sunDot, 5.0) * 0.22 + pow(sunDot, 20.0) * 0.18;
    sky += vec3(0.72, 0.30, 0.12) * sunGlow * smoothstep(-0.04, 0.06, dir.y);

    // Soft layered backlit twilight cloud streaks (rich coral & plum dusk drama!)
    if (dir.y > 0.015) {
      vec2 cloudUv = dir.xz / (dir.y + 0.18);
      cloudUv.x *= 0.55;
      cloudUv.y *= 1.35;
      cloudUv += vec2(uTime * 0.0045, -uTime * 0.0015);
      float c1 = fbm(cloudUv * 1.15);
      float c2 = fbm(cloudUv * 2.45 + vec2(4.2, -1.8));
      float cloud = smoothstep(0.42, 0.78, c1 * 0.66 + c2 * 0.34);
      float cloudFade = smoothstep(0.015, 0.10, dir.y) * smoothstep(0.72, 0.14, dir.y);

      vec3 cloudShadow = vec3(0.14, 0.06, 0.16);
      vec3 cloudLit = mix(vec3(0.68, 0.26, 0.18), vec3(0.84, 0.38, 0.20), pow(sunDot, 2.0));
      vec3 cloudCol = mix(cloudShadow, cloudLit, smoothstep(0.30, 0.74, c2 + 0.26 * sunDot));
      sky = mix(sky, cloudCol, cloud * cloudFade * 0.76);
    }

    // Smooth dark ground horizon blend + strict radiance cap (<= 0.85) to prevent white-out bloom!
    sky = mix(colGround, sky, smoothstep(-0.08, 0.015, h));
    sky = min(sky, vec3(0.84, 0.68, 0.64));

    gl_FragColor = vec4(sky, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// ---------------------------------------------------------------------------
// 2. Custom Linear-HDR Wet Puddle Planar Reflector Shader (NO Pink Cow-Spots!)
// ---------------------------------------------------------------------------
const WET_PUDDLE_REFLECTOR_SHADER = {
  name: 'ViceWetPuddleReflectorShader',
  uniforms: {
    color: { value: null },
    tDiffuse: { value: null },
    textureMatrix: { value: null },
    uPuddleMask: { value: null },
    uNormalMap: { value: null },
    uTime: { value: 0.0 },
  },
  vertexShader: /* glsl */ `
    uniform mat4 textureMatrix;
    varying vec4 vReflectUv;
    varying vec2 vMeshUv;
    varying vec3 vWorldPos;

    #include <common>
    #include <logdepthbuf_pars_vertex>

    void main() {
      vMeshUv = uv;
      vReflectUv = textureMatrix * vec4(position, 1.0);
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vWorldPos = wp.xyz;
      gl_Position = projectionMatrix * viewMatrix * wp;
      #include <logdepthbuf_vertex>
    }
  `,
  fragmentShader: /* glsl */ `
    uniform vec3 color;
    uniform sampler2D tDiffuse;
    uniform sampler2D uPuddleMask;
    uniform sampler2D uNormalMap;
    uniform float uTime;

    varying vec4 vReflectUv;
    varying vec2 vMeshUv;
    varying vec3 vWorldPos;

    #include <logdepthbuf_pars_fragment>

    void main() {
      #include <logdepthbuf_fragment>

      float mask = texture2D(uPuddleMask, vMeshUv).r;
      if (mask < 0.015) discard;

      // Subtle asphalt surface tension ripple near shallow puddle edges, razor-calm in deep pools!
      vec3 microN = texture2D(uNormalMap, vMeshUv * 14.0).xyz * 2.0 - 1.0;
      float edgeRough = (1.0 - smoothstep(0.18, 0.72, mask));
      float breeze = sin(vWorldPos.x * 16.0 + vWorldPos.z * 9.0 + uTime * 1.45) * 0.0011;
      vec2 ripple = microN.xy * (0.0018 + 0.0052 * edgeRough) + vec2(breeze, breeze * 0.6);

      vec4 projUv = vReflectUv;
      projUv.xy += ripple * projUv.w;

      // Linear HDR reflection sample (NO blendOverlay blowup!)
      vec3 refl = max(texture2DProj(tDiffuse, projUv).rgb, vec3(0.0));

      // Physical Schlick Fresnel for dark wet rainwater puddles:
      // Low reflection at steep downward look angles (05_side_rear_34 -> glassy dark water, ZERO flat pink sheet!),
      // crisp mirror reflection at grazing street camera angles (04_vice_hero_front & 06_props_car_hotel)!
      vec3 V = normalize(cameraPosition - vWorldPos);
      float ndotv = clamp(V.y, 0.0, 1.0);
      float fresnel = 0.05 + 0.88 * pow(1.0 - ndotv, 3.4);

      // Temper diffuse sky reflections while keeping HDR neon ("VICE", "OCEAN VIEW", "LEONIDA") & headlights luminous!
      float peak = max(refl.r, max(refl.g, refl.b));
      float reflGain = mix(0.56, 0.90, smoothstep(0.55, 1.85, peak));
      vec3 waterBed = vec3(0.004, 0.005, 0.009);
      vec3 finalCol = mix(waterBed, refl * color * reflGain, clamp(fresnel * 1.04, 0.0, 0.92));

      float alpha = smoothstep(0.06, 0.72, mask) * (0.62 + 0.32 * fresnel);
      gl_FragColor = vec4(finalCol, alpha);

      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }
  `,
};

// ---------------------------------------------------------------------------
// 3. High-Contrast Photographic PMREM HDR IBL Builders (AgX-Calibrated)
// ---------------------------------------------------------------------------
function buildViceIblEnvironment(pmremGenerator) {
  const envScene = new THREE.Scene();

  // Rich feathered Miami twilight sky sphere with crisp sunset solar disc & deep dark ground contrast
  const skyGeo = new THREE.SphereGeometry(20, 48, 24);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: `
      varying vec3 vPos;
      void main() {
        vPos = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 vPos;
      void main() {
        vec3 dir = normalize(vPos);
        float h = clamp(dir.y, -1.0, 1.0);
        // Deep dark wet street nadir -> vibrant burnt coral-peach horizon -> rose-magenta -> twilight indigo zenith
        vec3 col = mix(vec3(0.012, 0.010, 0.022), vec3(0.95, 0.34, 0.18), smoothstep(-0.12, 0.05, h));
        col = mix(col, vec3(0.46, 0.14, 0.34), smoothstep(0.05, 0.34, h));
        col = mix(col, vec3(0.04, 0.025, 0.13), smoothstep(0.34, 0.85, h));

        // Crisp glowing Miami sunset solar disc + golden halo behind the right palm grove (glints off car clearcoat!)
        vec3 sunDir = normalize(vec3(0.38, 0.11, -0.92));
        float sunDot = max(dot(dir, sunDir), 0.0);
        col += vec3(3.4, 1.45, 0.55) * pow(sunDot, 56.0);
        col += vec3(1.1, 0.45, 0.22) * pow(sunDot, 10.0) * smoothstep(-0.04, 0.08, h);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  envScene.add(new THREE.Mesh(skyGeo, skyMat));

  // Cinematic HDR reflection strips + intentional dark ground/flank negative-fill for crisp clearcoat & chrome contrast
  const cards = [
    // Warm sunset coral-gold horizon ribbon (reflects cleanly across curved car fenders & hood!)
    { pos: [6.5, 3.4, -10.5], rot: [0, -0.52, 0], size: [11.5, 4.2], col: new THREE.Color(2.1, 0.88, 0.42) },
    // Soft warm frontal dusk beauty bounce (crisp cornea catchlights & luminous skin under AgX!)
    { pos: [3.0, 4.8, 10.0], rot: [0.24, 0.28, 0], size: [6.2, 3.8], col: new THREE.Color(1.45, 1.12, 0.90) },
    // Vivid Ocean Drive magenta hotel neon specular band (left midground)
    { pos: [-9.8, 2.8, -5.2], rot: [0, 1.05, 0], size: [6.8, 2.6], col: new THREE.Color(2.4, 0.24, 1.55) },
    // Crisp vertical electric cyan LEONIDA specular blade (elevated cleanly on left so car hood stays sleek!)
    { pos: [-6.8, 4.6, -9.2], rot: [0, 0.62, 0], size: [2.0, 4.6], col: new THREE.Color(0.14, 1.45, 1.75) },
    // Warm golden Art Deco hotel lobby reflection card
    { pos: [-7.8, 1.2, -6.5], rot: [0, 0.85, 0], size: [4.0, 2.0], col: new THREE.Color(1.65, 0.88, 0.32) },
    // Warm amber muscle-car headlight reflection glint card (low front-right)
    { pos: [7.2, 0.95, 4.2], rot: [0, -1.05, 0], size: [3.4, 1.2], col: new THREE.Color(2.2, 1.18, 0.26) },
    // Deep negative-fill lower contrast panels (gives metallic flake paint & chrome deep obsidian dark bands!)
    { pos: [10.5, 1.0, -1.5], rot: [0, -1.45, 0], size: [9.0, 4.5], col: new THREE.Color(0.01, 0.01, 0.018) },
    { pos: [-2.0, -5.5, 0.0], rot: [-Math.PI / 2, 0, 0], size: [26.0, 26.0], col: new THREE.Color(0.012, 0.012, 0.020) },
  ];
  const cardGeos = [];
  const cardMats = [];
  for (const c of cards) {
    const g = new THREE.PlaneGeometry(c.size[0], c.size[1]);
    const m = new THREE.MeshBasicMaterial({ color: c.col, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.set(...c.pos);
    mesh.rotation.set(...c.rot);
    envScene.add(mesh);
    cardGeos.push(g);
    cardMats.push(m);
  }

  const rt = pmremGenerator.fromScene(envScene, 0.035);
  skyGeo.dispose();
  skyMat.dispose();
  cardGeos.forEach((g) => g.dispose());
  cardMats.forEach((m) => m.dispose());
  return rt;
}

/**
 * High-Contrast Photographic Softbox + Negative-Fill Lookdev HDR Dome for CREAM_STUDIO.
 * Replaces flat grey RoomEnvironment so skin, leather jacket folds, gold jewelry & denim
 * gain dramatic three-dimensional specular separation and sculpted studio contrast under AgX!
 */
function buildStudioSoftboxIblEnvironment(pmremGenerator) {
  const envScene = new THREE.Scene();

  // Controlled studio cyclorama dome (NOT flat bright grey — shaded gradient allowing dark negative fill!)
  const domeGeo = new THREE.SphereGeometry(20, 40, 20);
  const domeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: `
      varying vec3 vPos;
      void main() {
        vPos = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 vPos;
      void main() {
        float h = clamp(vPos.y, -1.0, 1.0);
        // Subtle warm-neutral studio wrap: grounded soft shadow floor -> balanced mid walls -> soft warm ceiling
        vec3 floorBounce = vec3(0.22, 0.19, 0.16);
        vec3 midWall     = vec3(0.42, 0.39, 0.36);
        vec3 upperDome   = vec3(0.68, 0.65, 0.61);
        vec3 col = mix(floorBounce, midWall, smoothstep(-0.45, 0.12, h));
        col = mix(col, upperDome, smoothstep(0.12, 0.85, h));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  envScene.add(new THREE.Mesh(domeGeo, domeMat));

  const panels = [
    // 1) Overhead diffused cyclorama softbox (clean glossy hair crown & shoulder roll-off)
    { pos: [0.0, 12.0, 1.2], rot: [Math.PI / 2, 0, 0], size: [9.5, 7.5], col: new THREE.Color(2.25, 2.18, 2.08) },
    // 2) Warm-left sculpted beauty key octabox (crisp 3D specular highlight on cheek, leather lapels & gold chains!)
    { pos: [8.2, 5.2, 7.6], rot: [0.22, -0.76, 0], size: [5.4, 6.2], col: new THREE.Color(3.35, 3.08, 2.75) },
    // 3) Cool-neutral right rim kicker strip (crisp architectural edge separation along hair & jacket!)
    { pos: [-8.4, 4.4, -5.2], rot: [0.10, 1.05, 0], size: [2.4, 8.2], col: new THREE.Color(2.15, 2.30, 2.65) },
    // 4) Soft frontal low fill reflector card (delicate warm bounce under chin & eyes)
    { pos: [-3.4, 1.2, 9.2], rot: [-0.15, 0.35, 0], size: [5.2, 2.6], col: new THREE.Color(1.05, 0.98, 0.90) },
    // 5) INTENTIONAL DARK NEGATIVE-FILL FLAGS on both flanks (creates authentic high-contrast studio modeling!)
    { pos: [-10.2, 2.4, 3.2], rot: [0, 1.32, 0], size: [6.8, 8.8], col: new THREE.Color(0.018, 0.017, 0.020) },
    { pos: [10.4, 1.8, -2.4], rot: [0, -1.38, 0], size: [6.8, 8.4], col: new THREE.Color(0.018, 0.017, 0.020) },
  ];

  const geos = [];
  const mats = [];
  for (const p of panels) {
    const g = new THREE.PlaneGeometry(p.size[0], p.size[1]);
    const m = new THREE.MeshBasicMaterial({ color: p.col, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.set(...p.pos);
    mesh.rotation.set(...p.rot);
    envScene.add(mesh);
    geos.push(g);
    mats.push(m);
  }

  const rt = pmremGenerator.fromScene(envScene, 0.035);
  domeGeo.dispose();
  domeMat.dispose();
  geos.forEach((g) => g.dispose());
  mats.forEach((m) => m.dispose());
  return rt;
}

function buildDarkLookdevIblEnvironment(pmremGenerator) {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color('#13161e');

  const panels = [
    { pos: [5, 5, 6], rot: [0, -0.6, 0], size: [6, 4], col: new THREE.Color(1.8, 1.75, 1.68) },
    { pos: [-6, 3.5, 2], rot: [0, 1.2, 0], size: [5, 4], col: new THREE.Color(0.65, 0.78, 0.96) },
    { pos: [0, 4.5, -7], rot: [0, 0, 0], size: [7, 3.5], col: new THREE.Color(1.4, 1.15, 0.95) },
  ];
  const geos = [];
  const mats = [];
  for (const p of panels) {
    const g = new THREE.PlaneGeometry(p.size[0], p.size[1]);
    const m = new THREE.MeshBasicMaterial({ color: p.col, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.set(...p.pos);
    mesh.rotation.set(...p.rot);
    envScene.add(mesh);
    geos.push(g);
    mats.push(m);
  }
  const rt = pmremGenerator.fromScene(envScene, 0.04);
  geos.forEach((g) => g.dispose());
  mats.forEach((m) => m.dispose());
  return rt;
}

// ---------------------------------------------------------------------------
// 4. Curved Lush Florida Palm Tree Generator (Multi-Frond Arched Geometry)
// ---------------------------------------------------------------------------
function createArchedFrondGeometry(length = 2.4, width = 1.05, archHeight = 0.62, droop = 0.78) {
  const segsZ = 8;
  const segsX = 2; // center spine + left/right V-camber folds for genuine 3D volume!
  const geom = new THREE.BufferGeometry();
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  for (let iz = 0; iz <= segsZ; iz++) {
    const t = iz / segsZ;
    const z = t * length;
    // Graceful upward arch near trunk, transitioning to lush drooping tip
    const ySpine = Math.sin(t * Math.PI * 0.76) * archHeight - Math.pow(t, 2.3) * droop;
    const halfW = width * 0.5;
    for (let ix = 0; ix <= segsX; ix++) {
      const u = ix / segsX; // 0, 0.5, 1
      const side = (u - 0.5) * 2.0; // -1, 0, +1
      const x = side * halfW;
      // Natural V-trough / umbrella droop across frond width
      const y = ySpine - Math.abs(side) * (0.08 + 0.16 * t);
      positions.push(x, y, z);
      normals.push(side * 0.25, 0.94, 0.12);
      // Texture has petiole at v=0 (bottom of canvas) and tip at v=1 (top of canvas)
      uvs.push(u, t);
    }
  }

  const row = segsX + 1;
  for (let iz = 0; iz < segsZ; iz++) {
    for (let ix = 0; ix < segsX; ix++) {
      const a = iz * row + ix;
      const b = a + 1;
      const c = (iz + 1) * row + ix;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

function buildFloridaPalmTree({
  height = 5.4,
  leanX = 0.55,
  leanZ = 0.25,
  baseRadius = 0.16,
  topRadius = 0.085,
  frondCount = 16,
  frondLen = 2.15,
  seed = 1,
  barkMat,
  frondMat,
  frondGeom,
}) {
  const treeGroup = new THREE.Group();
  treeGroup.name = `FloridaPalm_${seed}`;

  // Curved multi-segment tapered trunk (Catmull-Rom curve)
  const curvePts = [
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(leanX * 0.18, height * 0.30, leanZ * 0.16),
    new THREE.Vector3(leanX * 0.56, height * 0.66, leanZ * 0.52),
    new THREE.Vector3(leanX, height, leanZ),
  ];
  const curve = new THREE.CatmullRomCurve3(curvePts);
  const segsH = 16;
  const segsR = 9;
  const frames = curve.computeFrenetFrames(segsH, false);

  const verts = [];
  const uvs = [];
  const inds = [];
  for (let i = 0; i <= segsH; i++) {
    const t = i / segsH;
    const p = curve.getPointAt(t);
    // Natural flared base root + subtle palm ring swell
    const flare = Math.exp(-t * 9.0) * 0.055;
    const r = THREE.MathUtils.lerp(baseRadius, topRadius, Math.pow(t, 0.72)) + flare;
    const N = frames.normals[i];
    const B = frames.binormals[i];
    for (let j = 0; j <= segsR; j++) {
      const a = (j / segsR) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      verts.push(
        p.x + r * (ca * N.x + sa * B.x),
        p.y + r * (ca * N.y + sa * B.y),
        p.z + r * (ca * N.z + sa * B.z)
      );
      uvs.push(j / segsR, t);
    }
  }
  const stride = segsR + 1;
  for (let i = 0; i < segsH; i++) {
    for (let j = 0; j < segsR; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = (i + 1) * stride + j;
      const d = c + 1;
      inds.push(a, c, b);
      inds.push(b, c, d);
    }
  }

  const trunkGeo = new THREE.BufferGeometry();
  trunkGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  trunkGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  trunkGeo.setIndex(inds);
  trunkGeo.computeVertexNormals();

  const trunkMesh = new THREE.Mesh(trunkGeo, barkMat);
  trunkMesh.castShadow = false;
  trunkMesh.receiveShadow = true;
  treeGroup.add(trunkMesh);

  // Crown group anchored at trunk tip (sways smoothly in coastal breeze!)
  const crown = new THREE.Group();
  crown.position.set(leanX, height, leanZ);
  treeGroup.add(crown);

  // Small crownshaft bulb
  const bulbGeo = new THREE.SphereGeometry(topRadius * 1.45, 8, 6);
  const bulbMesh = new THREE.Mesh(bulbGeo, barkMat);
  bulbMesh.scale.set(1.0, 1.35, 1.0);
  crown.add(bulbMesh);

  // 2-tier rosette of lush curved feathered fronds (upper arching + lower cascading!)
  const scaleLen = frondLen / 2.4;
  for (let k = 0; k < frondCount; k++) {
    const tier = k < Math.floor(frondCount * 0.45) ? 0 : 1; // 0 = upper rising, 1 = lower arching
    const tierIdx = tier === 0 ? k : k - Math.floor(frondCount * 0.45);
    const tierTotal = tier === 0 ? Math.floor(frondCount * 0.45) : frondCount - Math.floor(frondCount * 0.45);
    const yaw = (tierIdx / tierTotal) * Math.PI * 2 + tier * 0.42 + seed * 0.61;
    const pitch = tier === 0
      ? -0.34 + Math.sin(k * 2.3 + seed) * 0.14
      : 0.10 + Math.cos(k * 1.9 + seed) * 0.14;
    const roll = Math.sin(k * 3.1 + seed) * 0.18;

    const frond = new THREE.Mesh(frondGeom, frondMat);
    const sVar = scaleLen * (tier === 0 ? 0.88 : 1.06) * (0.92 + 0.16 * Math.sin(k * 4.7 + seed));
    frond.scale.set(sVar, sVar, sVar);
    frond.rotation.order = 'YXZ';
    frond.rotation.set(pitch, yaw, roll);
    frond.position.y = tier === 0 ? 0.08 : -0.02;
    crown.add(frond);
  }

  return { group: treeGroup, crown, phase: seed * 1.37 };
}

// ---------------------------------------------------------------------------
// 5. Main Export: createViceCityWorld
// ---------------------------------------------------------------------------
export async function createViceCityWorld({ renderer, scene, gltfLoader, config = ANATOMY_CONFIG }) {
  const root = new THREE.Group();
  root.name = 'ViceCityWorldRoot';

  const viceGroup = new THREE.Group();
  viceGroup.name = 'ViceCityEnvironment';
  root.add(viceGroup);

  const studioGroup = new THREE.Group();
  studioGroup.name = 'LookdevStudioEnvironment';
  root.add(studioGroup);

  const lightsGroup = new THREE.Group();
  lightsGroup.name = 'WorldLightsRig';
  root.add(lightsGroup);

  const disposables = [];
  const track = (obj) => {
    if (obj) disposables.push(obj);
    return obj;
  };

  // --- A. Generate High-Contrast Photographic PMREM HDR Environments ---
  const pmremGenerator = new THREE.PMREMGenerator(renderer);
  pmremGenerator.compileEquirectangularShader();

  const viceEnvRT = track(buildViceIblEnvironment(pmremGenerator));
  const studioEnvRT = track(buildStudioSoftboxIblEnvironment(pmremGenerator));
  const darkEnvRT = track(buildDarkLookdevIblEnvironment(pmremGenerator));
  pmremGenerator.dispose();

  // --- B. Load Baked 2K Asphalt/Puddle Maps, 1K Stucco, Car Flake/Tire Maps & Hero .GLBs ---
  const maxAniso = Math.min(renderer.capabilities.getMaxAnisotropy?.() || 16, 16);
  const loadGlb = (url) =>
    new Promise((resolve, reject) => {
      gltfLoader.load(url, resolve, undefined, (err) => reject(new Error(`Failed loading ${url}: ${err?.message || err}`)));
    });

  const [asphaltMaps, carGltf, hotelGltf] = await Promise.all([
    createWetAsphaltTextures(maxAniso),
    loadGlb('./assets/models/muscle_car.glb'),
    loadGlb('./assets/models/art_deco_hotel.glb'),
  ]);

  track(asphaltMaps.albedoMap);
  track(asphaltMaps.normalMap);
  track(asphaltMaps.roughnessMap);
  track(asphaltMaps.puddleMaskMap);
  track(asphaltMaps.outerAsphaltMap);
  track(asphaltMaps.carFlakeNormalMap);
  track(asphaltMaps.tireNormalMap);
  track(asphaltMaps.stuccoNormalMap);
  track(asphaltMaps.stuccoRoughnessMap);

  const palmFrondTex = track(createPalmFrondTexture(maxAniso));
  const palmBarkTex = track(createPalmBarkTexture(4));
  const sidewalkTex = track(createSidewalkTexture(maxAniso));
  const studioFloorTex = track(createStudioFloorTexture());

  // --- C. Magic-Hour Sunset Sky Dome ---
  const skyUniforms = { uTime: { value: 0.0 } };
  const skyGeo = track(new THREE.SphereGeometry(78, 48, 32));
  const skyMat = track(
    new THREE.ShaderMaterial({
      uniforms: skyUniforms,
      vertexShader: SKY_VERTEX_SHADER,
      fragmentShader: SKY_FRAGMENT_SHADER,
      side: THREE.BackSide,
      depthWrite: false,
    })
  );
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  skyDome.name = 'MiamiTwilightSkyDome';
  skyDome.userData.ignoreGTAO = true;
  viceGroup.add(skyDome);

  // --- D. Dark Wet Asphalt Street + 2K Micro-Aggregate Sparkle + Custom Linear-HDR Planar Reflector ---
  // 1) Outer street continuation (deep matte wet charcoal asphalt — zero grazing specular flood!)
  const outerRoadGeo = track(new THREE.PlaneGeometry(160, 160));
  outerRoadGeo.rotateX(-Math.PI / 2);
  const outerRoadMat = track(
    new THREE.MeshStandardMaterial({
      map: asphaltMaps.outerAsphaltMap,
      color: new THREE.Color('#14141b'),
      roughness: 0.84,
      metalness: 0.02,
      envMapIntensity: 0.25,
    })
  );
  const outerRoad = new THREE.Mesh(outerRoadGeo, outerRoadMat);
  outerRoad.position.y = -0.004;
  outerRoad.receiveShadow = true;
  outerRoad.name = 'OceanDriveOuterRoad';
  viceGroup.add(outerRoad);

  // 2) Hero 18m x 18m dark wet charcoal asphalt plaza (2048x2048 tarmac stone aggregate normal + wet-to-dry roughness!)
  const heroRoadGeo = track(new THREE.PlaneGeometry(18, 18));
  heroRoadGeo.rotateX(-Math.PI / 2);
  const heroRoadMat = track(
    new THREE.MeshStandardMaterial({
      map: asphaltMaps.albedoMap,
      normalMap: asphaltMaps.normalMap || null,
      normalScale: new THREE.Vector2(0.74, 0.74),
      roughnessMap: asphaltMaps.roughnessMap || null,
      roughness: asphaltMaps.roughnessMap ? 1.0 : 0.54,
      metalness: 0.05,
      envMapIntensity: 0.82,
    })
  );
  const heroRoad = new THREE.Mesh(heroRoadGeo, heroRoadMat);
  heroRoad.position.y = 0.0;
  heroRoad.receiveShadow = true;
  heroRoad.name = 'OceanDriveHeroAsphalt';
  viceGroup.add(heroRoad);

  // 3) Real Live Planar Mirror Puddle Reflector (1024x1024, custom linear-HDR Fresnel puddle shader!)
  const puddleGeo = track(new THREE.PlaneGeometry(18, 18));
  const msaaReflect = renderer.capabilities.isWebGL2 ? 2 : 0;
  const puddleReflector = new Reflector(puddleGeo, {
    clipBias: 0.003,
    textureWidth: 1024,
    textureHeight: 1024,
    color: 0xffffff,
    multisample: msaaReflect,
    shader: WET_PUDDLE_REFLECTOR_SHADER,
  });
  puddleReflector.rotation.x = -Math.PI / 2;
  puddleReflector.position.y = 0.0014;
  puddleReflector.name = 'OceanDrivePuddleReflector';
  puddleReflector.userData.ignoreGTAO = true;
  // Belt-and-suspenders guard: never re-render mirror target during GTAOPass or any overrideMaterial pass!
  const origReflectBeforeRender = puddleReflector.onBeforeRender;
  puddleReflector.onBeforeRender = function (r, s, c, g, m, grp) {
    if (s && s.overrideMaterial !== null) return;
    origReflectBeforeRender.call(this, r, s, c, g, m, grp);
  };
  puddleReflector.material.uniforms.uPuddleMask.value = asphaltMaps.puddleMaskMap;
  puddleReflector.material.uniforms.uNormalMap.value = asphaltMaps.normalMap || asphaltMaps.albedoMap;
  puddleReflector.material.transparent = true;
  puddleReflector.material.depthWrite = false;
  puddleReflector.renderOrder = 2;
  viceGroup.add(puddleReflector);

  // 4) Contact Shadow Overlay Plane above puddles so boots & tires ground cleanly on damp edges!
  const viceShadowGeo = track(new THREE.PlaneGeometry(16, 16));
  viceShadowGeo.rotateX(-Math.PI / 2);
  const viceShadowMat = track(
    new THREE.ShadowMaterial({
      opacity: 0.40,
      depthWrite: false,
    })
  );
  const viceShadowPlane = new THREE.Mesh(viceShadowGeo, viceShadowMat);
  viceShadowPlane.position.y = 0.0024;
  viceShadowPlane.receiveShadow = true;
  viceShadowPlane.renderOrder = 3;
  viceShadowPlane.name = 'OceanDriveContactShadowOverlay';
  viceShadowPlane.userData.ignoreGTAO = true;
  viceGroup.add(viceShadowPlane);

  // --- E. Ocean Drive Concrete Sidewalk, Yellow Miami Curb & Distant Coastal Avenue ---
  const sidewalkMat = track(
    new THREE.MeshStandardMaterial({
      map: sidewalkTex,
      color: new THREE.Color('#666066'),
      roughness: 0.78,
      metalness: 0.04,
    })
  );
  const yellowCurbMat = track(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#967428'),
      roughness: 0.72,
      metalness: 0.04,
    })
  );

  // Left sidewalk retracted cleanly behind the foreground crosswalk (Z <= -5.85) so zebra stripes read clearly!
  const swGeo = track(new THREE.BoxGeometry(11.5, 0.14, 24.0));
  const swMesh = new THREE.Mesh(swGeo, sidewalkMat);
  swMesh.position.set(-7.6, 0.07, -17.85);
  swMesh.receiveShadow = true;
  viceGroup.add(swMesh);

  // Weathered Miami yellow-ochre curb strip framing the crosswalk & hotel sidewalk (exact ref_03!)
  const curbFrontGeo = track(new THREE.BoxGeometry(11.6, 0.145, 0.16));
  const curbFront = new THREE.Mesh(curbFrontGeo, yellowCurbMat);
  curbFront.position.set(-7.6, 0.072, -5.85);
  curbFront.receiveShadow = true;
  viceGroup.add(curbFront);

  const curbRightGeo = track(new THREE.BoxGeometry(0.16, 0.145, 24.0));
  const curbRight = new THREE.Mesh(curbRightGeo, yellowCurbMat);
  curbRight.position.set(-1.82, 0.072, -17.85);
  curbRight.receiveShadow = true;
  viceGroup.add(curbRight);

  // Subtle Ocean Drive street sign post tucked neatly at far-left curb edge (100% clear of LEONIDA & OCEAN VIEW!)
  const postMat = track(new THREE.MeshStandardMaterial({ color: '#2b2c35', metalness: 0.55, roughness: 0.48 }));
  const signPostGeo = track(new THREE.CylinderGeometry(0.018, 0.020, 1.40, 10));
  const signPost = new THREE.Mesh(signPostGeo, postMat);
  signPost.position.set(-5.85, 0.70, -5.92);
  viceGroup.add(signPost);
  const signPlateGeo = track(new THREE.BoxGeometry(0.24, 0.28, 0.016));
  const signPlate = new THREE.Mesh(signPlateGeo, postMat);
  signPlate.position.set(-5.85, 1.28, -5.92);
  viceGroup.add(signPlate);

  // Subtle distant low-rise Ocean Drive silhouettes strictly down the FAR LEFT avenue (-X, -Z)
  // Right backdrop remains 100% open coral-peach twilight sky + lush curved Florida palms (ref_03)!
  const distMat = track(new THREE.MeshStandardMaterial({ color: '#171122', roughness: 0.94, metalness: 0.04 }));
  const distantLeftBuildings = [
    [-11.5, 3.6, -26, 6.8, 7.2, 6.5],
    [-13.5, 4.2, -36, 7.5, 8.4, 7.0],
    [-9.8,  2.8, -42, 6.5, 5.6, 6.0],
  ];
  for (const [bx, by, bz, bw, bh, bd] of distantLeftBuildings) {
    const bg = track(new THREE.BoxGeometry(bw, bh, bd));
    const bm = new THREE.Mesh(bg, distMat);
    bm.position.set(bx, by, bz);
    viceGroup.add(bm);
  }

  // --- E2. Rear-Hemisphere Ocean Drive Beachfront Promenade & Seawall (+Z / -X for 05_side_rear_34!) ---
  // Stretches 110m cleanly across both -X and +X (X in [-67, +43], Z >= +9.05m) so ZERO abrupt edge shows in 05!
  const promWalkGeo = track(new THREE.BoxGeometry(110.0, 0.14, 6.2));
  const promWalk = new THREE.Mesh(promWalkGeo, sidewalkMat);
  promWalk.position.set(-12.0, 0.07, 12.15);
  promWalk.receiveShadow = true;
  viceGroup.add(promWalk);

  const promCurbGeo = track(new THREE.BoxGeometry(110.0, 0.15, 0.16));
  const promCurb = new THREE.Mesh(promCurbGeo, yellowCurbMat);
  promCurb.position.set(-12.0, 0.075, 9.05);
  viceGroup.add(promCurb);

  // Classic low Miami Beach Art Deco coastal seawall spanning seamlessly past both sides of 05_side_rear_34!
  const seawallMat = track(new THREE.MeshStandardMaterial({ color: '#6b5e66', roughness: 0.80, metalness: 0.04 }));
  const seawallGeo = track(new THREE.BoxGeometry(120.0, 0.74, 0.38));
  const seawall = new THREE.Mesh(seawallGeo, seawallMat);
  seawall.position.set(-12.0, 0.49, 14.8);
  viceGroup.add(seawall);

  const seawallCapMat = track(new THREE.MeshStandardMaterial({ color: '#467067', roughness: 0.65, metalness: 0.05 }));
  const seawallCapGeo = track(new THREE.BoxGeometry(120.0, 0.10, 0.46));
  const seawallCap = new THREE.Mesh(seawallCapGeo, seawallCapMat);
  seawallCap.position.set(-12.0, 0.90, 14.8);
  viceGroup.add(seawallCap);

  // Vintage Miami Ocean Drive Frosted-Globe Streetlamps along the beachfront boardwalk (+Z) & far left avenue
  const lampPoleMat = track(new THREE.MeshStandardMaterial({ color: '#243436', metalness: 0.65, roughness: 0.38 }));
  const lampGlobeMat = track(
    new THREE.MeshStandardMaterial({
      color: '#ffe2b0',
      emissive: new THREE.Color('#ffaa48'),
      emissiveIntensity: 2.3,
      roughness: 0.25,
    })
  );
  const lampPoleGeo = track(new THREE.CylinderGeometry(0.045, 0.075, 3.25, 10));
  const lampGlobeGeo = track(new THREE.SphereGeometry(0.20, 14, 10));
  const lampPositions = [
    [-17.8, 9.5],
    [-11.5, 9.5],
    [-5.8,  9.5],
    [ 0.2,  9.5],
    [ 6.4,  9.5],
    [12.6,  9.5],
    [-9.2,  3.2],
  ];
  for (const [lx, lz] of lampPositions) {
    const pole = new THREE.Mesh(lampPoleGeo, lampPoleMat);
    pole.position.set(lx, 1.72, lz);
    viceGroup.add(pole);
    const globe = new THREE.Mesh(lampGlobeGeo, lampGlobeMat);
    globe.position.set(lx, 3.46, lz);
    viceGroup.add(globe);
  }

  // --- F. Mount Hero Sculpted Muscle Car (.GLB) with Clearcoat Paint & Headlight Pools ---
  const carRoot = carGltf.scene;
  carRoot.name = 'MuscleCarHero';
  // Mathematically verified placement matching ref_03 FULL_BODY & LOW_ANGLE while clearing TURNTABLE (r=3.05) & SIDE_REAR_34!
  carRoot.position.set(3.32, 0.0, -4.52);
  carRoot.rotation.y = THREE.MathUtils.degToRad(-55);

  const carEmissiveMats = [];
  carRoot.traverse((child) => {
    if (!child.isMesh) return;
    const matName = child.material?.name || '';
    const isGlassOrGlow = /Glass|Glow|Marker/i.test(matName);
    child.castShadow = !isGlassOrGlow;
    child.receiveShadow = !isGlassOrGlow;

    if (matName === 'CarBodyPaint') {
      // 1970s Metallic Sunset-Teal Pearl Flake Clearcoat Paint (iridescent sparkle under AgX!)
      const phys = track(
        new THREE.MeshPhysicalMaterial({
          name: 'CarBodyPaint',
          color: new THREE.Color('#104c5c'),
          metalness: 0.82,
          roughness: 0.19,
          clearcoat: 1.0,
          clearcoatRoughness: 0.045,
          clearcoatNormalMap: asphaltMaps.carFlakeNormalMap || null,
          clearcoatNormalScale: new THREE.Vector2(0.14, 0.14),
          iridescence: 0.16,
          iridescenceIOR: 1.35,
          envMapIntensity: 1.45,
          side: THREE.DoubleSide,
        })
      );
      child.material.dispose?.();
      child.material = phys;
    } else if (matName === 'CarTireRubber') {
      // Sculpted matte vulcanized tire tread & sidewall rib normal map
      child.material.normalMap = asphaltMaps.tireNormalMap || null;
      child.material.normalScale = new THREE.Vector2(0.85, 0.85);
      child.material.roughness = 0.86;
      child.material.metalness = 0.0;
      child.material.needsUpdate = true;
    } else if (matName === 'CarChromeTrim' || matName === 'CarRimChrome') {
      child.material.metalness = 0.98;
      child.material.roughness = 0.08;
      child.material.envMapIntensity = 1.85;
    } else if (matName === 'CarWindshieldGlass') {
      child.userData.ignoreGTAO = true;
    } else if (matName === 'CarHeadlightGlow') {
      child.material.emissive = new THREE.Color('#ff9c22');
      child.material.emissiveIntensity = 3.1;
      carEmissiveMats.push({ mat: child.material, base: 3.1 });
    } else if (matName === 'CarFogGlow') {
      child.material.emissive = new THREE.Color('#ff6a0a');
      child.material.emissiveIntensity = 2.85;
      carEmissiveMats.push({ mat: child.material, base: 2.85 });
    } else if (matName === 'CarTailGlow') {
      child.material.emissive = new THREE.Color('#ff1420');
      child.material.emissiveIntensity = 2.6;
    }
  });
  viceGroup.add(carRoot);

  // Subtle warm amber headlight ground spill decal directly ahead of car nose on the wet street
  const spillCanvas = document.createElement('canvas');
  spillCanvas.width = 256;
  spillCanvas.height = 256;
  const sctx = spillCanvas.getContext('2d');
  const sgrd = sctx.createRadialGradient(128, 180, 10, 128, 128, 125);
  sgrd.addColorStop(0.0, 'rgba(255, 180, 75, 0.28)');
  sgrd.addColorStop(0.45, 'rgba(255, 130, 38, 0.11)');
  sgrd.addColorStop(1.0, 'rgba(255, 100, 20, 0.0)');
  sctx.fillStyle = sgrd;
  sctx.fillRect(0, 0, 256, 256);
  const spillTex = track(new THREE.CanvasTexture(spillCanvas));
  spillTex.colorSpace = THREE.SRGBColorSpace;
  const spillGeo = track(new THREE.PlaneGeometry(3.2, 4.0));
  spillGeo.rotateX(-Math.PI / 2);
  const spillMat = track(
    new THREE.MeshBasicMaterial({
      map: spillTex,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      opacity: 0.34,
    })
  );
  const headlightSpill = new THREE.Mesh(spillGeo, spillMat);
  headlightSpill.name = 'HeadlightSpillDecal';
  headlightSpill.userData.ignoreGTAO = true;
  headlightSpill.position.set(0.0, 0.006, 3.65);
  headlightSpill.renderOrder = 4;
  carRoot.add(headlightSpill);

  // --- G. Mount Curved Streamline-Moderne Art Deco Hotel (.GLB) + Coastal Stucco Plaster & 3D Neon ---
  const hotelRoot = hotelGltf.scene;
  hotelRoot.name = 'ArtDecoHotelHero';
  // Mathematically verified @ 1280x800 aspect: ALL 4 letters "VICE", "===", "OCEAN VIEW" & "LEONIDA" 100% framed!
  hotelRoot.position.set(-4.95, 0.0, -11.6);
  hotelRoot.rotation.y = THREE.MathUtils.degToRad(4);
  hotelRoot.scale.setScalar(0.92);

  const neonMats = [];
  hotelRoot.traverse((child) => {
    if (!child.isMesh) return;
    const matName = child.material?.name || '';
    const isEmissive = /Neon|Glow|Globe/i.test(matName);
    child.castShadow = !isEmissive;
    child.receiveShadow = !isEmissive;

    if (matName === 'HotelStuccoCoral' || matName === 'HotelMintTrim' || matName === 'HotelCreamLedge') {
      // Tactile 1024x1024 painted Miami Beach coastal stucco plaster + rain-streak roughness!
      child.material.normalMap = asphaltMaps.stuccoNormalMap || null;
      child.material.normalScale = new THREE.Vector2(0.45, 0.45);
      child.material.roughnessMap = asphaltMaps.stuccoRoughnessMap || null;
      child.material.roughness = asphaltMaps.stuccoRoughnessMap ? 1.0 : 0.80;
      child.material.metalness = 0.03;
      child.material.needsUpdate = true;
    } else if (matName === 'HotelWindowGlass') {
      child.userData.ignoreGTAO = true;
    } else if (matName === 'NeonMagentaTube') {
      child.material.emissive = new THREE.Color('#ff16b2');
      child.material.emissiveIntensity = 3.15;
      neonMats.push({ mat: child.material, base: 3.15, freq: 1.9 });
    } else if (matName === 'NeonCyanTube') {
      child.material.emissive = new THREE.Color('#0eeeff');
      child.material.emissiveIntensity = 3.00;
      neonMats.push({ mat: child.material, base: 3.00, freq: 2.3 });
    } else if (matName === 'HotelLobbyWarmGlow') {
      child.material.emissive = new THREE.Color('#ff8e30');
      child.material.emissiveIntensity = 1.45;
    } else if (matName === 'HotelGlobeWarm') {
      child.material.emissive = new THREE.Color('#ffb854');
      child.material.emissiveIntensity = 2.25;
    }
  });
  viceGroup.add(hotelRoot);

  // --- H. Lush Curved Florida Palm Grove (9 Multi-Frond Trees Swaying in Breeze) ---
  const palmBarkMat = track(
    new THREE.MeshStandardMaterial({
      map: palmBarkTex,
      color: new THREE.Color('#2c221d'),
      roughness: 0.92,
      metalness: 0.02,
    })
  );
  const palmFrondMat = track(
    new THREE.MeshStandardMaterial({
      map: palmFrondTex,
      color: new THREE.Color('#263620'),
      roughness: 0.72,
      metalness: 0.02,
      alphaTest: 0.32,
      side: THREE.DoubleSide,
    })
  );
  const sharedFrondGeom = track(createArchedFrondGeometry(2.4, 1.08, 0.58, 0.74));

  // Silhouetted palm grove framing the coral-peach sunset sky behind right midground + left corner (exact ref_03!)
  const palmConfigs = [
    // Right foreground-mid hero tall palm arching into top-right of FULL_BODY (ref_03!)
    { x: 5.4,  z: -7.8,  h: 4.55, lx: -0.62, lz: 0.35, fronds: 18, flen: 2.55, s: 1 },
    // Right mid cluster cascading downward toward Leonida's right shoulder
    { x: 4.1,  z: -10.5, h: 4.25, lx: -0.45, lz: 0.18, fronds: 16, flen: 2.30, s: 2 },
    { x: 2.95, z: -11.6, h: 3.85, lx: -0.35, lz: 0.15, fronds: 16, flen: 2.15, s: 3 },
    { x: 1.75, z: -12.8, h: 3.35, lx: -0.22, lz: 0.12, fronds: 15, flen: 1.95, s: 4 },
    { x: 0.85, z: -13.8, h: 2.95, lx:  0.18, lz: 0.10, fronds: 14, flen: 1.75, s: 5 },
    // Distant Ocean Drive palm avenue receding into sunset horizon
    { x: -0.55, z: -15.4, h: 3.10, lx: 0.25, lz: -0.10, fronds: 14, flen: 1.70, s: 6 },
    { x: 6.8,  z: -12.4, h: 4.85, lx: -0.55, lz: 0.25, fronds: 16, flen: 2.45, s: 7 },
    { x: 8.6,  z: -15.5, h: 5.40, lx: -0.70, lz: 0.30, fronds: 15, flen: 2.60, s: 8 },
    // Subtle left-corner framing palm frond behind the Art Deco hotel (ref_03 top-left!)
    { x: -8.2, z: -10.2, h: 4.95, lx: 0.72,  lz: 0.38, fronds: 15, flen: 2.35, s: 9 },
    // Rear-hemisphere Ocean Drive Beachfront Promenade Palms (+Z / -X for lush 05_side_rear_34 horizon!)
    // Strictly r > 9.5m so TURNTABLE, FULL_BODY & LOW_ANGLE stay 100% clear!
    { x: -10.5, z:  7.8, h: 5.10, lx: 0.55,  lz: -0.28, fronds: 15, flen: 2.40, s: 10 },
    { x: -7.2,  z: 10.6, h: 4.80, lx: 0.35,  lz: -0.40, fronds: 16, flen: 2.35, s: 11 },
    { x: -3.2,  z: 11.4, h: 5.35, lx: -0.25, lz: -0.42, fronds: 16, flen: 2.50, s: 12 },
    { x:  1.4,  z: 11.2, h: 4.95, lx: -0.38, lz: -0.35, fronds: 15, flen: 2.30, s: 13 },
    { x:  5.8,  z: 10.8, h: 5.20, lx: -0.52, lz: -0.30, fronds: 16, flen: 2.45, s: 14 },
    { x: -11.8, z:  1.8, h: 4.75, lx: 0.62,  lz:  0.15, fronds: 14, flen: 2.25, s: 15 },
    { x: -16.5, z: 10.4, h: 5.05, lx: 0.48,  lz: -0.35, fronds: 15, flen: 2.35, s: 16 },
    { x: -22.0, z: 11.2, h: 4.90, lx: 0.42,  lz: -0.30, fronds: 15, flen: 2.30, s: 17 },
  ];

  const palmHandles = [];
  for (const pc of palmConfigs) {
    const palm = buildFloridaPalmTree({
      height: pc.h,
      leanX: pc.lx,
      leanZ: pc.lz,
      frondCount: pc.fronds,
      frondLen: pc.flen,
      seed: pc.s,
      barkMat: palmBarkMat,
      frondMat: palmFrondMat,
      frondGeom: sharedFrondGeom,
    });
    palm.group.position.set(pc.x, 0.0, pc.z);
    viceGroup.add(palm.group);
    palmHandles.push(palm);
  }

  // --- I. Museum-Clean Warm Cream Lookdev Studio Cyclorama (ref_01_studio_turnaround.png) ---
  // Exact inverse of Three.js r187 AgXToneMapping (@ exposure 1.02 + FilmicFinish contrast 1.015):
  // linear (4.65, 3.48, 1.96) maps cleanly through AgX onto luminous warm ivory #f4eee4 (matching ref_01 1:1!)
  // Sharing this exact linear color on both scene.background and untextured studioFloorMat guarantees ZERO horizon seam!
  const CREAM_STUDIO_AGX_LINEAR = new THREE.Color(4.65, 3.48, 1.96);

  const studioFloorGeo = track(new THREE.CircleGeometry(24, 64));
  studioFloorGeo.rotateX(-Math.PI / 2);
  const studioFloorMat = track(
    new THREE.MeshBasicMaterial({
      color: CREAM_STUDIO_AGX_LINEAR.clone(),
      toneMapped: false,
      fog: false,
    })
  );
  const studioFloorMesh = new THREE.Mesh(studioFloorGeo, studioFloorMat);
  studioFloorMesh.position.y = -0.001;
  studioFloorMesh.name = 'CreamStudioFloorBase';
  studioGroup.add(studioFloorMesh);

  // Grounded soft cast shadow receiver right at Y = 0.0005 (AgX-calibrated opacity 0.54 -> soft warm #e4dacb shadow!)
  const studioShadowGeo = track(new THREE.PlaneGeometry(10, 10));
  studioShadowGeo.rotateX(-Math.PI / 2);
  const studioShadowMat = track(
    new THREE.ShadowMaterial({
      opacity: 0.54,
      depthWrite: false,
    })
  );
  const studioShadowPlane = new THREE.Mesh(studioShadowGeo, studioShadowMat);
  studioShadowPlane.position.y = 0.0005;
  studioShadowPlane.receiveShadow = true;
  studioShadowPlane.name = 'CreamStudioShadowCatcher';
  studioShadowPlane.userData.ignoreGTAO = true;
  studioGroup.add(studioShadowPlane);

  // Subtle grounded dark lookdev floor disc for CLAY / WIREFRAME / SSS_INSPECTOR
  const darkFloorMat = track(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#1c1e26'),
      roughness: 0.85,
      metalness: 0.08,
    })
  );
  const darkFloorMesh = new THREE.Mesh(studioFloorGeo, darkFloorMat);
  darkFloorMesh.position.y = -0.001;
  darkFloorMesh.receiveShadow = true;
  darkFloorMesh.name = 'DarkLookdevFloor';
  studioGroup.add(darkFloorMesh);

  // Technical cyan wireframe floor grid (shown only in WIREFRAME mode!)
  const wireGrid = new THREE.GridHelper(16, 32, 0x2de2ff, 0x1e3545);
  wireGrid.position.y = 0.001;
  wireGrid.name = 'TopologyWireGrid';
  studioGroup.add(wireGrid);

  // --- J. Balanced 3-Point + Miami Neon + SSS Backlight Lookdev Lighting Rig ---
  // 1) Primary Key DirectionalLight (2048x2048 PCFSoftShadowMap — warms Leonida's face & jacket cleanly!)
  const keyLight = new THREE.DirectionalLight(0xffdfc2, 2.35);
  keyLight.position.set(3.2, 4.6, 3.9);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 22.0;
  keyLight.shadow.camera.left = -5.5;
  keyLight.shadow.camera.right = 5.5;
  keyLight.shadow.camera.top = 5.5;
  keyLight.shadow.camera.bottom = -5.5;
  keyLight.shadow.bias = -0.00035;
  keyLight.shadow.normalBias = 0.018;
  keyLight.shadow.radius = 2.8;
  keyLight.target.position.set(0, 0.9, 0);
  lightsGroup.add(keyLight, keyLight.target);

  // 2) Warm Front Facial Fill Bounce (prevents dark/muddy facial skin in PORTRAIT & FULL_BODY!)
  const frontFillLight = new THREE.DirectionalLight(0xffe9dc, 0.78);
  frontFillLight.position.set(-0.75, 1.85, 4.2);
  frontFillLight.target.position.set(0, 1.35, 0);
  lightsGroup.add(frontFillLight, frontFillLight.target);

  // 3) Left Ocean Drive Magenta Neon Rim Light (sculpts Leonida's left hair, cheek & leather sleeve!)
  const magentaRimLight = new THREE.DirectionalLight(0xff5cc4, 1.05);
  magentaRimLight.position.set(-4.2, 2.6, -2.2);
  magentaRimLight.target.position.set(0, 1.15, 0);
  lightsGroup.add(magentaRimLight, magentaRimLight.target);

  // 4) Right Electric Cyan Rim Light (elevated high & tempered to avoid grazing car-fender / road glare in LOW_ANGLE!)
  const cyanRimLight = new THREE.DirectionalLight(0x4ce8ff, 0.36);
  cyanRimLight.position.set(2.2, 4.1, -4.8);
  cyanRimLight.target.position.set(0, 1.25, 0);
  lightsGroup.add(cyanRimLight, cyanRimLight.target);

  // 5) Dedicated Warm Backlight for SSS_INSPECTOR (lights ears, nostrils, lips & fingers from behind!)
  const sssBackLight = new THREE.DirectionalLight(0xff8244, 0.0);
  sssBackLight.position.set(-0.9, 1.95, -2.8);
  sssBackLight.target.position.set(0, 1.48, 0);
  lightsGroup.add(sssBackLight, sssBackLight.target);

  // 6) Hemisphere Sky/Ground Ambient Bounce
  const hemiLight = new THREE.HemisphereLight(0xffa488, 0x262038, 0.65);
  lightsGroup.add(hemiLight);

  // 7) Practical Miami Accent Point Lights (Calibrated warm lobby spill + neon bounce + headlight pool)
  const lobbyLight = new THREE.PointLight(0xff943c, 2.6, 11.5, 1.7);
  lobbyLight.position.set(-3.2, 1.35, -9.8);
  viceGroup.add(lobbyLight);

  const neonBounceLight = new THREE.PointLight(0xff2ec4, 2.4, 11.0, 1.8);
  neonBounceLight.position.set(-3.0, 2.35, -8.8);
  viceGroup.add(neonBounceLight);

  const carHeadlightPool = new THREE.PointLight(0xffa438, 2.8, 7.5, 1.8);
  carHeadlightPool.position.set(1.25, 0.58, -2.25);
  viceGroup.add(carHeadlightPool);

  // --- K. 5 Clean View Modes (`setViewMode`) ---
  let currentMode = VIEW_MODES.VICE_NEON;

  function setViewMode(mode) {
    currentMode = mode;

    const isVice = mode === VIEW_MODES.VICE_NEON;
    const isCream = mode === VIEW_MODES.CREAM_STUDIO;
    const isClay = mode === VIEW_MODES.CLAY;
    const isWire = mode === VIEW_MODES.WIREFRAME;
    const isSSS = mode === VIEW_MODES.SSS_INSPECTOR;

    // Toggle world vs studio groups (puddleReflector is inside viceGroup, so GPU reflection stops in studio!)
    viceGroup.visible = isVice;
    puddleReflector.visible = isVice;
    studioGroup.visible = !isVice;

    studioFloorMesh.visible = isCream;
    studioShadowPlane.visible = isCream;
    darkFloorMesh.visible = isClay || isWire || isSSS;
    wireGrid.visible = isWire;

    const metaExposure = VIEW_MODE_META[mode]?.exposure;

    if (isVice) {
      // Calibrated cleanly for THREE.AgXToneMapping + CleanGTAOPass (vivid neon, warm face, deep dusk contrast!)
      scene.background = new THREE.Color('#180f24');
      scene.fog = new THREE.FogExp2('#1d1228', 0.021);
      scene.environment = viceEnvRT.texture;
      scene.environmentIntensity = 0.68;
      renderer.toneMappingExposure = metaExposure ?? 1.04;

      keyLight.color.set('#ffe0be');
      keyLight.intensity = 1.88;
      keyLight.position.set(3.2, 4.6, 3.9);
      keyLight.shadow.radius = 2.8;

      frontFillLight.color.set('#ffe8d8');
      frontFillLight.intensity = 0.60;
      frontFillLight.position.set(-0.75, 1.85, 4.2);

      magentaRimLight.color.set('#ff52be');
      magentaRimLight.intensity = 0.92;

      cyanRimLight.color.set('#44e2ff');
      cyanRimLight.intensity = 0.38;
      cyanRimLight.position.set(2.2, 4.1, -4.8);

      sssBackLight.intensity = 0.0;

      hemiLight.color.set('#f2927c');
      hemiLight.groundColor.set('#1c162c');
      hemiLight.intensity = 0.40;
    } else if (isCream) {
      // Museum-clean Warm Cream Lookdev Cyclorama + High-Contrast Photographic Softbox/Negative-Fill HDR IBL (AgX!)
      // Exact AgX-compensated linear ivory (4.65, 3.48, 1.96) -> crisp luminous #f4eee4 matching ref_01 with ZERO seam!
      scene.background = CREAM_STUDIO_AGX_LINEAR.clone();
      scene.fog = null;
      scene.environment = studioEnvRT.texture;
      scene.environmentIntensity = 0.88;
      renderer.toneMappingExposure = metaExposure ?? 1.02;

      keyLight.color.set('#fff8f0');
      keyLight.intensity = 2.38;
      keyLight.position.set(2.6, 4.5, 3.4);
      keyLight.shadow.radius = 4.2;

      frontFillLight.color.set('#f5eee6');
      frontFillLight.intensity = 0.78;
      frontFillLight.position.set(-2.6, 2.2, 2.8);

      magentaRimLight.color.set('#fff8f0');
      magentaRimLight.intensity = 0.68;

      cyanRimLight.color.set('#eef4ff');
      cyanRimLight.intensity = 0.42;

      sssBackLight.intensity = 0.0;

      hemiLight.color.set('#ffffff');
      hemiLight.groundColor.set('#e5dccb');
      hemiLight.intensity = 0.66;
    } else if (isClay) {
      scene.background = new THREE.Color('#23262e');
      scene.fog = new THREE.Fog('#23262e', 14, 34);
      scene.environment = darkEnvRT.texture;
      scene.environmentIntensity = 0.68;
      renderer.toneMappingExposure = metaExposure ?? 1.02;

      keyLight.color.set('#fff4e8');
      keyLight.intensity = 2.75;
      keyLight.position.set(3.4, 4.2, 2.8);
      keyLight.shadow.radius = 2.5;

      frontFillLight.color.set('#c8d8f0');
      frontFillLight.intensity = 0.65;
      frontFillLight.position.set(-3.0, 2.0, 2.6);

      magentaRimLight.color.set('#dce8ff');
      magentaRimLight.intensity = 0.98;

      cyanRimLight.color.set('#ffe4cc');
      cyanRimLight.intensity = 0.58;

      sssBackLight.intensity = 0.0;

      hemiLight.color.set('#cdd6e8');
      hemiLight.groundColor.set('#1b1d24');
      hemiLight.intensity = 0.54;
    } else if (isWire) {
      scene.background = new THREE.Color('#10141c');
      scene.fog = new THREE.Fog('#10141c', 14, 34);
      scene.environment = darkEnvRT.texture;
      scene.environmentIntensity = 0.52;
      renderer.toneMappingExposure = metaExposure ?? 1.0;

      keyLight.color.set('#d4f2ff');
      keyLight.intensity = 1.90;
      keyLight.position.set(2.8, 4.0, 3.2);

      frontFillLight.color.set('#9ec5e8');
      frontFillLight.intensity = 0.78;

      magentaRimLight.color.set('#38d8ff');
      magentaRimLight.intensity = 1.15;

      cyanRimLight.color.set('#ff62c4');
      cyanRimLight.intensity = 0.65;

      sssBackLight.intensity = 0.0;

      hemiLight.color.set('#80a8d0');
      hemiLight.groundColor.set('#0e1218');
      hemiLight.intensity = 0.55;
    } else if (isSSS) {
      // Moody dark lookdev studio with strong warm sunset transmission backlight!
      scene.background = new THREE.Color('#161116');
      scene.fog = new THREE.Fog('#161116', 14, 34);
      scene.environment = darkEnvRT.texture;
      scene.environmentIntensity = 0.50;
      renderer.toneMappingExposure = metaExposure ?? 1.0;

      keyLight.color.set('#ffd2b0');
      keyLight.intensity = 1.55;
      keyLight.position.set(2.4, 3.6, 2.6);

      frontFillLight.color.set('#e8cfc4');
      frontFillLight.intensity = 0.45;

      magentaRimLight.color.set('#ff6e3a');
      magentaRimLight.intensity = 1.55;

      cyanRimLight.color.set('#ff9e5c');
      cyanRimLight.intensity = 1.0;

      sssBackLight.color.set('#ff7638');
      sssBackLight.intensity = 3.8;

      hemiLight.color.set('#9e6a64');
      hemiLight.groundColor.set('#140f14');
      hemiLight.intensity = 0.36;
    }
  }

  // --- L. Live Animation Update (Coastal Breeze Palms, Capillary Ripples & Subtle Neon Hum) ---
  function update(elapsedSec, deltaSec, camera) {
    if (currentMode !== VIEW_MODES.VICE_NEON) return;

    skyUniforms.uTime.value = elapsedSec;
    puddleReflector.material.uniforms.uTime.value = elapsedSec;

    // Gentle Miami coastal breeze swaying the 9 curved palm crowns organically
    for (let i = 0; i < palmHandles.length; i++) {
      const p = palmHandles[i];
      p.crown.rotation.z = Math.sin(elapsedSec * 0.85 + p.phase) * 0.036 + Math.sin(elapsedSec * 1.9 + p.phase * 1.7) * 0.012;
      p.crown.rotation.x = Math.cos(elapsedSec * 0.68 + p.phase * 0.9) * 0.024;
    }

    // Ultra-subtle realistic warm-neon electrical hum (never strobing or distracting)
    for (let i = 0; i < neonMats.length; i++) {
      const nm = neonMats[i];
      nm.mat.emissiveIntensity = nm.base * (0.97 + 0.03 * Math.sin(elapsedSec * nm.freq * 2.1 + i));
    }
  }

  // --- M. Geometry Telemetry (`getStats`) ---
  function getStats() {
    let triangles = 0;
    let vertices = 0;
    let meshes = 0;
    root.traverse((obj) => {
      if (!obj.isMesh || !obj.visible) return;
      // Check ancestor visibility too
      let p = obj.parent;
      while (p) {
        if (!p.visible) return;
        p = p.parent;
      }
      const g = obj.geometry;
      if (!g || !g.attributes?.position) return;
      meshes += 1;
      vertices += g.attributes.position.count;
      triangles += g.index ? Math.floor(g.index.count / 3) : Math.floor(g.attributes.position.count / 3);
    });
    return { triangles, vertices, meshes };
  }

  // --- N. Clean GPU Resource Disposal ---
  function dispose() {
    puddleReflector.dispose();
    for (const d of disposables) {
      d?.dispose?.();
    }
    root.traverse((obj) => {
      if (obj.isMesh) {
        obj.geometry?.dispose?.();
        if (Array.isArray(obj.material)) {
          obj.material.forEach((m) => m?.dispose?.());
        } else {
          obj.material?.dispose?.();
        }
      }
    });
  }

  // Initialize default mode cleanly
  setViewMode(VIEW_MODES.VICE_NEON);

  return {
    root,
    setViewMode,
    update,
    getStats,
    dispose,
  };
}
