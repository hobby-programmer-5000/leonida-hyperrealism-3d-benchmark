import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { VIEW_MODES } from '../config.js';
import {
  createAsphaltTextures,
  createSidewalkTexture,
  createNeonSignTexture,
  createPalmBarkTexture,
  createPalmFrondTexture,
  createTireTreadTexture,
  createContactShadowTexture,
  createHeadlightPoolTexture,
} from './proceduralTextures.js';

function buildViceNeonEnvMap(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();

  // Gradient sky sphere inside PMREM studio
  const envSkyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 vDir;
      void main() {
        float h = clamp(vDir.y, -1.0, 1.0);
        vec3 zenith = vec3(0.11, 0.06, 0.24);
        vec3 dusk = vec3(0.55, 0.19, 0.48);
        vec3 horizon = vec3(1.15, 0.54, 0.38);
        vec3 ground = vec3(0.10, 0.08, 0.14);

        vec3 col;
        if (h >= 0.0) {
          float t1 = smoothstep(0.0, 0.34, h);
          float t2 = smoothstep(0.24, 0.88, h);
          col = mix(horizon, dusk, t1);
          col = mix(col, zenith, t2);
        } else {
          col = mix(horizon * 0.45, ground, smoothstep(0.0, -0.35, h));
        }
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  envScene.add(new THREE.Mesh(new THREE.SphereGeometry(20, 24, 16), envSkyMat));

  // Softbox HDR light panels for realistic eye catchlights, gold jewelry & car clearcoat reflections
  const addPanel = (color, intensity, pos, rot, size) => {
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(size[0], size[1]), mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.rotation.set(rot[0], rot[1], rot[2]);
    envScene.add(mesh);
  };

  // Golden-hour sunset key panel (front-left)
  addPanel('#ffc694', 3.4, [-6.5, 4.2, 5.8], [0.45, -0.75, 0], [5.5, 3.8]);
  // Soft warm portrait catchlight bounce (front-right)
  addPanel('#ffe8d6', 2.0, [4.8, 3.2, 7.2], [0.25, 0.55, 0], [4.5, 3.2]);
  // Electric cyan neon hotel strip (rear-right)
  addPanel('#00f0ff', 3.6, [7.2, 2.4, -5.5], [0.1, -2.35, 0], [2.4, 5.2]);
  // Hot magenta Art Deco neon strip (left-rear)
  addPanel('#ff2a85', 3.0, [-7.5, 2.6, -4.5], [0.1, 2.2, 0], [3.2, 4.4]);
  // Sunset solar horizon glow behind palms
  addPanel('#ff8b54', 4.5, [-2.5, 1.8, -11.0], [0, 0, 0], [7.5, 2.6]);
  // Overhead cool-lavender fill
  addPanel('#b9a4e8', 1.2, [0, 10.5, 0], [Math.PI / 2, 0, 0], [9.0, 9.0]);

  const viceEnvRT = pmrem.fromScene(envScene, 0.035);

  // Neutral bright RoomEnvironment for CREAM_STUDIO
  const roomEnv = new RoomEnvironment();
  const studioEnvRT = pmrem.fromScene(roomEnv, 0.04);
  roomEnv.dispose();

  // Moody technical studio environment for CLAY / WIREFRAME / SSS_INSPECTOR
  const darkScene = new THREE.Scene();
  darkScene.background = new THREE.Color('#141720');
  const darkKey = new THREE.Mesh(
    new THREE.PlaneGeometry(6, 5),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#fff1e0').multiplyScalar(1.9), side: THREE.DoubleSide })
  );
  darkKey.position.set(-5, 5, 5);
  darkKey.lookAt(0, 0, 0);
  darkScene.add(darkKey);
  const darkRim = new THREE.Mesh(
    new THREE.PlaneGeometry(5, 6),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#8ec8ff').multiplyScalar(1.3), side: THREE.DoubleSide })
  );
  darkRim.position.set(5, 3.5, -5);
  darkRim.lookAt(0, 0, 0);
  darkScene.add(darkRim);
  const darkEnvRT = pmrem.fromScene(darkScene, 0.05);

  envSkyMat.dispose();
  pmrem.dispose();

  return {
    viceEnv: viceEnvRT.texture,
    studioEnv: studioEnvRT.texture,
    darkEnv: darkEnvRT.texture,
    dispose() {
      viceEnvRT.dispose();
      studioEnvRT.dispose();
      darkEnvRT.dispose();
    },
  };
}

function createSunsetSkyDome() {
  const uniforms = {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(0.18, 0.095, -0.98).normalize() },
  };

  const mat = new THREE.ShaderMaterial({
    uniforms,
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    vertexShader: `
      varying vec3 vWorldDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldDir = normalize(wp.xyz);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uSunDir;
      varying vec3 vWorldDir;

      float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }

      float noise2(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
          mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      float fbm(vec2 p) {
        float v = 0.0;
        float a = 0.5;
        for (int i = 0; i < 4; i++) {
          v += a * noise2(p);
          p = p * 2.05 + vec2(17.1, 9.4);
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 d = normalize(vWorldDir);
        float h = clamp(d.y, -0.25, 1.0);

        // Vice City Magic-Hour palette: violet-indigo zenith -> dusk magenta -> Miami coral-peach horizon
        vec3 colZenith  = vec3(0.102, 0.063, 0.220); // #1a1038
        vec3 colMid     = vec3(0.486, 0.161, 0.431); // #7c296e
        vec3 colCoral   = vec3(1.000, 0.435, 0.380); // #ff6f61
        vec3 colPeach   = vec3(1.000, 0.667, 0.361); // #ffaa5c
        vec3 colGround  = vec3(0.120, 0.075, 0.165);

        float tLow  = smoothstep(-0.02, 0.16, h);
        float tMid  = smoothstep(0.09, 0.38, h);
        float tHigh = smoothstep(0.28, 0.85, h);

        vec3 sky = mix(colPeach, colCoral, tLow);
        sky = mix(sky, colMid, tMid);
        sky = mix(sky, colZenith, tHigh);
        sky = mix(colGround, sky, smoothstep(-0.14, 0.02, h));

        // Sunset solar glow disc & atmospheric Mie halo behind the palm treeline
        float sunDot = max(dot(d, normalize(uSunDir)), 0.0);
        float sunHalo = pow(sunDot, 7.0) * 0.48 + pow(sunDot, 42.0) * 0.52;
        float sunDisc = smoothstep(0.9965, 0.9988, sunDot);
        sky += vec3(1.0, 0.52, 0.28) * sunHalo;
        sky += vec3(1.18, 0.86, 0.56) * sunDisc * 1.15;

        // Subtle glowing Miami sunset cloud strata
        if (d.y > 0.02) {
          vec2 cloudUV = d.xz / (d.y + 0.24) * 1.15;
          cloudUV.x += uTime * 0.0065;
          float c1 = fbm(cloudUV * vec2(0.85, 2.2));
          float c2 = fbm(cloudUV * vec2(1.7, 3.8) + vec2(4.2, -1.7));
          float clouds = smoothstep(0.47, 0.78, c1 * 0.68 + c2 * 0.32);
          float bandMask = smoothstep(0.02, 0.16, d.y) * (1.0 - smoothstep(0.45, 0.82, d.y));
          vec3 cloudLit = mix(vec3(0.42, 0.16, 0.38), vec3(1.05, 0.58, 0.46), pow(sunDot, 2.2) * 0.85 + 0.25);
          sky = mix(sky, cloudLit, clouds * bandMask * 0.48);
        }

        // Subtle high-zenith twilight stars
        if (d.y > 0.35) {
          vec2 starCell = floor(d.xz / (d.y + 0.1) * 95.0);
          float starRnd = hash21(starCell);
          if (starRnd > 0.9955) {
            float twinkle = 0.65 + 0.35 * sin(uTime * 2.2 + starRnd * 100.0);
            sky += vec3(0.85, 0.9, 1.0) * smoothstep(0.35, 0.72, d.y) * twinkle * 0.55;
          }
        }

        gl_FragColor = vec4(sky, 1.0);
      }
    `,
  });

  const mesh = new THREE.Mesh(new THREE.SphereGeometry(120, 48, 32), mat);
  mesh.name = 'ViceCitySunsetSky';
  return { mesh, uniforms };
}

function createWetAsphaltStreet(asphaltTextures) {
  const puddleUniforms = {
    uTime: { value: 0 },
  };

  const mat = new THREE.MeshStandardMaterial({
    map: asphaltTextures.map,
    bumpMap: asphaltTextures.bumpMap,
    bumpScale: 0.024,
    color: '#464552',
    roughness: 0.76,
    metalness: 0.05,
    envMapIntensity: 0.22,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = puddleUniforms.uTime;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vAsphaltWorldPos;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vAsphaltWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        varying vec3 vAsphaltWorldPos;

        vec2 asphaltHash2(vec2 p) {
          p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
          return fract(sin(p) * 43758.5453123);
        }

        float voronoiPuddle(vec2 x) {
          vec2 n = floor(x);
          vec2 f = fract(x);
          float md = 8.0;
          for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
              vec2 g = vec2(float(i), float(j));
              vec2 o = asphaltHash2(n + g);
              vec2 r = g + o - f;
              float d = dot(r, r);
              md = min(md, d);
            }
          }
          return sqrt(md);
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        // Photoreal deep charcoal wet asphalt (#121118) with soft organic dampness gradients (ZERO cow-spot outlines!)
        vec2 pUV = vAsphaltWorldPos.xz * 0.65;
        float v1 = voronoiPuddle(pUV + vec2(1.3, 0.7));
        float v2 = voronoiPuddle(pUV * 2.3 - vec2(0.8, 1.9));
        float v3 = voronoiPuddle(pUV * 5.2 + vec2(2.4, -1.1));
        float puddleField = v1 * 0.56 + v2 * 0.30 + v3 * 0.14;
        float nearFade = 1.0 - smoothstep(5.5, 13.0, length(vAsphaltWorldPos.xz));
        // Wide soft feather so puddles blend seamlessly into damp dark asphalt
        float puddleMask = (1.0 - smoothstep(0.18, 0.54, puddleField)) * nearFade;
        // Deep dark wet charcoal tarmac base, subtly darker inside wet sheen zones
        diffuseColor.rgb = mix(diffuseColor.rgb * 0.58, vec3(0.032, 0.030, 0.044), puddleMask * 0.68);`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        // Dark mirror-glossy wet sheen (0.06) softly blending into damp matte tarmac (0.76)
        roughnessFactor = mix(0.76, 0.06, puddleMask);`
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        // Subtle anisotropic vertical-streak neon glints reflected along wet tarmac (never pale filled blobs)
        float grain = 0.65 + 0.35 * sin(vAsphaltWorldPos.x * 26.0 + vAsphaltWorldPos.z * 9.0 + uTime * 1.1)
                            * cos(vAsphaltWorldPos.z * 22.0 - uTime * 0.9);
        float distFade = exp(-length(vAsphaltWorldPos.xz) * 0.24);

        float magentaStreak = exp(-pow((vAsphaltWorldPos.x + 1.55) * 0.95, 2.0) - pow((vAsphaltWorldPos.z + 0.55) * 0.38, 2.0));
        float cyanStreak    = exp(-pow((vAsphaltWorldPos.x + 0.65) * 1.15, 2.0) - pow((vAsphaltWorldPos.z + 0.85) * 0.42, 2.0));
        float warmStreak    = exp(-pow((vAsphaltWorldPos.x - 1.35) * 1.05, 2.0) - pow((vAsphaltWorldPos.z - 0.25) * 0.48, 2.0));

        vec3 neonRefl =
          vec3(0.85, 0.12, 0.48) * magentaStreak * 0.085 +
          vec3(0.00, 0.72, 0.92) * cyanStreak * 0.075 +
          vec3(0.95, 0.62, 0.28) * warmStreak * 0.095;

        totalEmissiveRadiance += neonRefl * puddleMask * grain * distFade;`
      );
  };
  mat.customProgramCacheKey = () => 'vice-city-wet-asphalt-v3';

  const geo = new THREE.PlaneGeometry(54, 46, 1, 1);
  geo.rotateX(-Math.PI / 2);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(0, 0, 0);
  mesh.receiveShadow = true;
  mesh.name = 'WetAsphaltStreet';

  // Faded painted street lane dashes further forward in the street (well away from Lucia)
  const markingsGroup = new THREE.Group();
  const yellowPaintMat = new THREE.MeshStandardMaterial({
    color: '#c99432',
    roughness: 0.68,
    metalness: 0.05,
    transparent: true,
    opacity: 0.58,
  });
  for (let i = -3; i <= 3; i++) {
    const dash = new THREE.Mesh(new THREE.PlaneGeometry(2.1, 0.11), yellowPaintMat);
    dash.rotation.x = -Math.PI / 2;
    dash.position.set(i * 4.4, 0.003, 3.65);
    dash.receiveShadow = true;
    markingsGroup.add(dash);
  }

  return { mesh, markingsGroup, uniforms: puddleUniforms };
}

function createSidewalkAndCurb(sidewalkTexture) {
  const group = new THREE.Group();
  group.name = 'OceanDriveSidewalk';

  const curbMat = new THREE.MeshStandardMaterial({
    color: '#6e6472',
    roughness: 0.76,
    metalness: 0.04,
  });

  // Main raised curb running along Ocean Drive behind Lucia (Z = -2.45)
  const curb = new THREE.Mesh(new THREE.BoxGeometry(50, 0.11, 0.24), curbMat);
  curb.position.set(0, 0.055, -2.45);
  curb.receiveShadow = true;
  curb.castShadow = true;
  group.add(curb);

  // Subtle weathered dusk gold curb accent sections
  const accentMat = new THREE.MeshStandardMaterial({
    color: '#9c7238',
    roughness: 0.72,
    metalness: 0.05,
  });
  for (let x = -14; x <= 14; x += 6.5) {
    const stripe = new THREE.Mesh(new THREE.BoxGeometry(1.85, 0.114, 0.06), accentMat);
    stripe.position.set(x, 0.057, -2.332);
    stripe.receiveShadow = true;
    group.add(stripe);
  }

  // Dusk-lit concrete terrazzo Ocean Drive promenade behind the curb
  const sidewalkMat = new THREE.MeshStandardMaterial({
    map: sidewalkTexture,
    color: '#7c7280',
    roughness: 0.66,
    metalness: 0.06,
  });
  const walk = new THREE.Mesh(new THREE.BoxGeometry(50, 0.105, 11.5), sidewalkMat);
  walk.position.set(0, 0.0525, -8.25);
  walk.receiveShadow = true;
  group.add(walk);

  // Realistic cast-iron street storm drain grate embedded near the curb off to the left
  const drainMat = new THREE.MeshStandardMaterial({
    color: '#25262d',
    roughness: 0.42,
    metalness: 0.78,
  });
  const drain = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.012, 0.36), drainMat);
  drain.position.set(-2.35, 0.006, -2.06);
  drain.receiveShadow = true;
  group.add(drain);

  // Far-side Ocean Drive beachfront promenade curb (+Z side, visible in SIDE_REAR_34 & 360° orbits)
  const farCurb = new THREE.Mesh(new THREE.BoxGeometry(50, 0.14, 0.26), curbMat);
  farCurb.position.set(0, 0.07, 7.6);
  farCurb.receiveShadow = true;
  group.add(farCurb);

  const farWalk = new THREE.Mesh(new THREE.BoxGeometry(50, 0.13, 8.5), sidewalkMat);
  farWalk.position.set(0, 0.065, 11.95);
  farWalk.receiveShadow = true;
  group.add(farWalk);

  // Low pastel Art Deco Ocean Drive sea-wall along the beachfront edge
  const seaWall = new THREE.Mesh(
    new THREE.BoxGeometry(46, 0.78, 0.36),
    new THREE.MeshStandardMaterial({ color: '#bda8a6', roughness: 0.76, metalness: 0.04 })
  );
  seaWall.position.set(0, 0.45, 13.8);
  group.add(seaWall);

  return group;
}

function createNeonTube(points, colorHex, radius = 0.024, intensity = 2.4) {
  const curve = new THREE.CatmullRomCurve3(points);
  const geo = new THREE.TubeGeometry(curve, Math.max(points.length * 4, 16), radius, 8, false);
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    emissive: new THREE.Color(colorHex),
    emissiveIntensity: intensity,
    roughness: 0.15,
    metalness: 0.1,
    toneMapped: false,
  });
  return new THREE.Mesh(geo, mat);
}

function createArtDecoHotelFacade() {
  const group = new THREE.Group();
  group.name = 'ViceCityArtDecoHotel';
  // Positioned in left midground so glowing neon marquee, horizontal Deco neon stripes & lobby windows frame Lucia cleanly in FULL_BODY!
  group.position.set(-4.55, 0.10, -8.35);
  group.rotation.y = 0.24;

  const coralStucco = new THREE.MeshStandardMaterial({
    color: '#9c6274',
    roughness: 0.78,
    metalness: 0.04,
  });
  const creamTrim = new THREE.MeshStandardMaterial({
    color: '#bda8a6',
    roughness: 0.66,
    metalness: 0.05,
  });
  const mintAccent = new THREE.MeshStandardMaterial({
    color: '#4f9c96',
    roughness: 0.58,
    metalness: 0.08,
  });
  const darkMetal = new THREE.MeshStandardMaterial({
    color: '#171522',
    roughness: 0.36,
    metalness: 0.74,
  });
  const warmGlassMat = new THREE.MeshStandardMaterial({
    color: '#2b1e2e',
    emissive: new THREE.Color('#ff9d52'),
    emissiveIntensity: 0.82,
    roughness: 0.18,
    metalness: 0.22,
  });
  const tealGlassMat = new THREE.MeshStandardMaterial({
    color: '#162c38',
    emissive: new THREE.Color('#18b6cf'),
    emissiveIntensity: 0.68,
    roughness: 0.18,
    metalness: 0.28,
  });

  // Main hotel body
  const mainBody = new THREE.Mesh(new THREE.BoxGeometry(6.2, 7.2, 2.8), coralStucco);
  mainBody.position.set(0, 3.6, 0);
  mainBody.castShadow = true;
  mainBody.receiveShadow = true;
  group.add(mainBody);

  // Iconic stepped Art Deco central parapet tower
  const towerStep1 = new THREE.Mesh(new THREE.BoxGeometry(3.2, 1.25, 2.95), creamTrim);
  towerStep1.position.set(0, 7.75, 0.04);
  group.add(towerStep1);

  const towerStep2 = new THREE.Mesh(new THREE.BoxGeometry(1.95, 1.05, 3.04), mintAccent);
  towerStep2.position.set(0, 8.85, 0.06);
  group.add(towerStep2);

  // Vertical Art Deco fluted pilasters
  for (const px of [-2.88, -1.58, 1.58, 2.88]) {
    const pilaster = new THREE.Mesh(new THREE.BoxGeometry(0.28, 7.3, 0.24), creamTrim);
    pilaster.position.set(px, 3.65, 1.44);
    group.add(pilaster);
  }

  // Horizontal Art Deco "eyebrow" canopies with vivid magenta & electric cyan neon trim tubes visibly framed in FULL_BODY!
  const decoBands = [
    { y: 1.62, color: '#00f0ff', intensity: 2.3 },
    { y: 3.12, color: '#ff2a85', intensity: 2.5 },
    { y: 4.95, color: '#00f0ff', intensity: 2.2 },
  ];
  for (const band of decoBands) {
    const brow = new THREE.Mesh(new THREE.BoxGeometry(6.55, 0.18, 0.56), mintAccent);
    brow.position.set(0, band.y, 1.58);
    group.add(brow);

    const strip = createNeonTube(
      [
        new THREE.Vector3(-3.26, band.y + 0.01, 1.88),
        new THREE.Vector3(0.0, band.y + 0.01, 1.88),
        new THREE.Vector3(3.26, band.y + 0.01, 1.88),
      ],
      band.color,
      0.028,
      band.intensity
    );
    group.add(strip);
  }

  // Warm backlit Art Deco lobby windows with architectural dark mullions (ground floor Y=0.25..1.55)
  const lobbyFrame = new THREE.Mesh(new THREE.BoxGeometry(3.4, 1.45, 0.28), darkMetal);
  lobbyFrame.position.set(0.0, 0.80, 1.38);
  group.add(lobbyFrame);

  for (const lx of [-1.05, 0.0, 1.05]) {
    const pane = new THREE.Mesh(new THREE.PlaneGeometry(0.88, 1.22), lx === 0 ? warmGlassMat : tealGlassMat);
    pane.position.set(lx, 0.80, 1.53);
    group.add(pane);
    // Horizontal Art Deco window mullion crossbar
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.045, 0.06), darkMetal);
    bar.position.set(lx, 1.06, 1.54);
    group.add(bar);
  }

  // Upper-floor backlit Art Deco windows
  const windowCols = [-2.22, -0.76, 0.76, 2.22];
  for (const wy of [4.05, 5.85]) {
    windowCols.forEach((wx, cIdx) => {
      const frame = new THREE.Mesh(new THREE.BoxGeometry(0.88, 1.24, 0.12), creamTrim);
      frame.position.set(wx, wy, 1.42);
      group.add(frame);
      const pane = new THREE.Mesh(new THREE.PlaneGeometry(0.72, 1.06), cIdx % 2 === 0 ? warmGlassMat : tealGlassMat);
      pane.position.set(wx, wy, 1.49);
      group.add(pane);
    });
  }

  // HERO MIDGROUND NEON MARQUEE ("VICE / OCEAN VIEW") framed directly at Y = 2.38m inside FULL_BODY!
  const viceSignTex = createNeonSignTexture({
    text: 'VICE',
    subtext: 'OCEAN VIEW',
    primaryColor: '#ff2a85',
    secondaryColor: '#ffb84d',
    width: 1024,
    height: 384,
  });
  const viceSignBacking = new THREE.Mesh(new THREE.BoxGeometry(3.45, 1.18, 0.28), darkMetal);
  viceSignBacking.position.set(0.45, 2.38, 1.82);
  group.add(viceSignBacking);

  const viceSignFace = new THREE.Mesh(
    new THREE.PlaneGeometry(3.32, 1.06),
    new THREE.MeshBasicMaterial({
      map: viceSignTex,
      color: new THREE.Color('#ffffff').multiplyScalar(1.36),
      toneMapped: false,
    })
  );
  viceSignFace.position.set(0.45, 2.38, 1.97);
  group.add(viceSignFace);

  // Electric Cyan Vertical Marquee Blade ("LEONIDA") right beside Lucia's left silhouette at Y = 1.45m..3.75m!
  const leonidaTex = createNeonSignTexture({
    text: 'LEONIDA',
    primaryColor: '#00f0ff',
    secondaryColor: '#ff2a85',
    width: 256,
    height: 1024,
    vertical: true,
  });
  const bladeBacking = new THREE.Mesh(new THREE.BoxGeometry(0.66, 2.35, 0.22), darkMetal);
  bladeBacking.position.set(3.26, 2.60, 1.85);
  bladeBacking.rotation.y = -0.20;
  group.add(bladeBacking);

  const bladeFace = new THREE.Mesh(
    new THREE.PlaneGeometry(0.60, 2.24),
    new THREE.MeshBasicMaterial({
      map: leonidaTex,
      color: new THREE.Color('#ffffff').multiplyScalar(1.38),
      toneMapped: false,
    })
  );
  bladeFace.position.set(3.24, 2.60, 1.97);
  bladeFace.rotation.y = -0.20;
  group.add(bladeFace);

  // Rooftop neon spire accents
  for (const sx of [-0.55, 0.0, 0.55]) {
    const spire = createNeonTube(
      [
        new THREE.Vector3(sx, 7.2, 1.56),
        new THREE.Vector3(sx, 9.8 + (sx === 0 ? 0.45 : 0), 1.56),
      ],
      sx === 0 ? '#ffb84d' : '#00f0ff',
      0.028,
      2.4
    );
    group.add(spire);
  }

  return group;
}

function createDistantSkyline() {
  const group = new THREE.Group();
  group.name = 'ViceCityDistantSkyline';

  // Flanking skyline silhouettes ONLY on outer left & right so the center sunset sky + palm silhouettes stay wide open behind Lucia!
  const specs = [
    { x: -13.5, z: -14.5, w: 5.5, h: 9.5, d: 3.2, col: '#3a2248', neon: '#ff2a85' },
    { x: -9.8, z: -17.0, w: 4.4, h: 11.5, d: 3.4, col: '#2d1c42', neon: '#00f0ff' },
    { x: 9.8, z: -16.8, w: 4.8, h: 8.8, d: 3.2, col: '#352248', neon: '#ffb84d' },
    { x: 14.8, z: -14.5, w: 5.6, h: 10.2, d: 3.4, col: '#2b1d3e', neon: '#ff2a85' },
    // Far-side (+Z) beachfront Art Deco pavilions & distant boulevard skyline for grounded 360° & SIDE_REAR_34 views
    { x: -12.5, z: 16.5, w: 6.4, h: 6.8, d: 3.2, col: '#322245', neon: '#ff2a85' },
    { x: -4.8, z: 18.2, w: 5.2, h: 5.2, d: 3.0, col: '#2a1f3e', neon: '#00f0ff' },
    { x: 3.2, z: 17.8, w: 5.8, h: 6.0, d: 3.2, col: '#38254a', neon: '#ffb84d' },
    { x: 11.4, z: 16.2, w: 6.2, h: 7.4, d: 3.4, col: '#2e2040', neon: '#ff2a85' },
  ];

  specs.forEach((s) => {
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(s.w, s.h, s.d),
      new THREE.MeshStandardMaterial({
        color: s.col,
        roughness: 0.85,
        metalness: 0.05,
      })
    );
    body.position.set(s.x, s.h * 0.5, s.z);
    group.add(body);

    // Glowing roofline neon accent strip
    const strip = new THREE.Mesh(
      new THREE.BoxGeometry(s.w * 0.96, 0.14, 0.16),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(s.neon).multiplyScalar(1.5),
        toneMapped: false,
      })
    );
    strip.position.set(s.x, s.h - 0.35, s.z + s.d * 0.5 + 0.04);
    group.add(strip);
  });

  return group;
}

function createCurvedPalmFrondGeometry(length = 2.15, width = 0.72) {
  const geo = new THREE.PlaneGeometry(width, length, 4, 14);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i); // -length/2 to +length/2
    const t = (y + length * 0.5) / length; // 0 at base, 1 at tip

    // Arch outward and gracefully droop near tip
    const zArc = Math.sin(t * Math.PI * 0.85) * 0.42 - t * t * 0.92;
    const vFold = -Math.abs(x) * 0.24 * (1 - t * 0.35);

    pos.setY(i, t * length);
    pos.setZ(i, zArc + vFold);
  }
  geo.computeVertexNormals();
  return geo;
}

function createPalmTree({ x, z, height = 5.4, leanX = 0.45, leanZ = 0.22, rotY = 0, phase = 0 }, barkMat, frondMat, frondGeo) {
  const root = new THREE.Group();
  root.position.set(x, 0.08, z);
  root.rotation.y = rotY;

  // Curved segmented trunk via TubeGeometry along CatmullRomCurve3
  const p0 = new THREE.Vector3(0, 0, 0);
  const p1 = new THREE.Vector3(leanX * 0.28, height * 0.35, leanZ * 0.25);
  const p2 = new THREE.Vector3(leanX * 0.75, height * 0.72, leanZ * 0.68);
  const p3 = new THREE.Vector3(leanX, height, leanZ);
  const curve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);

  const segments = 16;
  const radialSegs = 8;
  const tubeGeo = new THREE.TubeGeometry(curve, segments, 0.115, radialSegs, false);

  // Taper palm trunk radius smoothly from thick base to slender neck
  const pos = tubeGeo.attributes.position;
  const v = new THREE.Vector3();
  const center = new THREE.Vector3();
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    curve.getPointAt(t, center);
    const scale = 1.25 - t * 0.62;
    for (let j = 0; j <= radialSegs; j++) {
      const idx = i * (radialSegs + 1) + j;
      v.fromBufferAttribute(pos, idx);
      v.sub(center).multiplyScalar(scale).add(center);
      pos.setXYZ(idx, v.x, v.y, v.z);
    }
  }
  tubeGeo.computeVertexNormals();

  const trunk = new THREE.Mesh(tubeGeo, barkMat);
  trunk.castShadow = false;
  trunk.receiveShadow = true;
  root.add(trunk);

  // Swaying crown pivot at the top of the trunk
  const crown = new THREE.Group();
  crown.position.copy(p3);
  root.add(crown);

  // Crown heart / coconut cluster
  const crownCap = new THREE.Mesh(
    new THREE.SphereGeometry(0.18, 10, 8),
    new THREE.MeshStandardMaterial({ color: '#3b3326', roughness: 0.9 })
  );
  crown.add(crownCap);

  const frondCount = 12;
  const fronds = [];
  for (let i = 0; i < frondCount; i++) {
    const angle = (i / frondCount) * Math.PI * 2 + (i % 2) * 0.14;
    const tier = i % 3;
    const pitch = tier === 0 ? 0.68 : tier === 1 ? 1.05 : 1.38;
    const scale = tier === 0 ? 0.82 : tier === 1 ? 1.04 : 0.94;

    const pivot = new THREE.Group();
    pivot.rotation.y = angle;
    pivot.rotation.x = pitch;

    const frond = new THREE.Mesh(frondGeo, frondMat);
    frond.scale.setScalar(scale);
    pivot.add(frond);
    crown.add(pivot);
    fronds.push({ pivot, basePitch: pitch, offset: i * 0.55 });
  }

  return { root, crown, fronds, phase };
}

function createMuscleCarCorner(tireTreadTex, headlightPoolTex) {
  const car = new THREE.Group();
  car.name = 'LeonidaMuscleCarCorner';

  // Positioned cleanly on right midground, angled gracefully, well outside Lucia's 0.42m radius!
  car.position.set(2.46, 0.0, -0.28);
  car.rotation.y = -0.62;

  // Deep metallic sunset-teal pearl clearcoat automotive paint (#0e3848)
  const bodyPaintMat = new THREE.MeshPhysicalMaterial({
    color: '#0e3848',
    metalness: 0.72,
    roughness: 0.14,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
    envMapIntensity: 1.25,
  });

  const chromeMat = new THREE.MeshStandardMaterial({
    color: '#9aa6b4',
    metalness: 0.94,
    roughness: 0.14,
    envMapIntensity: 1.15,
  });

  const darkTrimMat = new THREE.MeshStandardMaterial({
    color: '#090b10',
    metalness: 0.52,
    roughness: 0.48,
  });

  const tireMat = new THREE.MeshStandardMaterial({
    map: tireTreadTex,
    roughness: 0.84,
    metalness: 0.05,
  });

  // Crisp warm-amber 1970s sealed-beam glass headlights (no blown-out white circles)
  const headlightMat = new THREE.MeshStandardMaterial({
    color: '#ffdf9e',
    emissive: new THREE.Color('#ffaa44'),
    emissiveIntensity: 1.48,
    roughness: 0.12,
    metalness: 0.15,
    toneMapped: false,
  });

  const amberLampMat = new THREE.MeshStandardMaterial({
    color: '#ff9828',
    emissive: new THREE.Color('#ff7210'),
    emissiveIntensity: 1.55,
    roughness: 0.14,
    metalness: 0.1,
    toneMapped: false,
  });

  const glassMat = new THREE.MeshPhysicalMaterial({
    color: '#0e1722',
    metalness: 0.15,
    roughness: 0.06,
    clearcoat: 1.0,
    opacity: 0.86,
    transparent: true,
    envMapIntensity: 2.1,
  });

  // Lower front-left body & sculpted fender quarter
  const chassisMain = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.52, 2.55), bodyPaintMat);
  chassisMain.position.set(0, 0.58, 0.05);
  chassisMain.castShadow = true;
  chassisMain.receiveShadow = true;
  car.add(chassisMain);

  // Raised muscle-car sculpted power-bulge hood
  const hoodMain = new THREE.Mesh(new THREE.BoxGeometry(1.74, 0.14, 1.92), bodyPaintMat);
  hoodMain.position.set(0, 0.88, 0.24);
  hoodMain.rotation.x = 0.045;
  hoodMain.castShadow = true;
  car.add(hoodMain);

  const hoodBulge = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.09, 1.48), bodyPaintMat);
  hoodBulge.position.set(0, 0.96, 0.22);
  hoodBulge.rotation.x = 0.035;
  car.add(hoodBulge);

  // Subtle racing twin hood pin / cowl vent accent
  const cowlVent = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.05, 0.18), darkTrimMat);
  cowlVent.position.set(0, 0.94, -0.74);
  car.add(cowlVent);

  // Sculpted fender flare arches over front wheels
  for (const sx of [-0.94, 0.94]) {
    const flare = new THREE.Mesh(
      new THREE.TorusGeometry(0.39, 0.055, 10, 22, Math.PI),
      bodyPaintMat
    );
    flare.rotation.y = Math.PI / 2;
    flare.position.set(sx, 0.37, 0.56);
    car.add(flare);

    // Chrome side rocker molding strip
    const sideTrim = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.045, 2.2), chromeMat);
    sideTrim.position.set(sx + (sx < 0 ? -0.01 : 0.01), 0.56, 0.02);
    car.add(sideTrim);
  }

  // Windshield & A-pillar silhouette (rear edge of front section)
  const windshield = new THREE.Mesh(new THREE.BoxGeometry(1.66, 0.58, 0.06), glassMat);
  windshield.position.set(0, 1.15, -0.96);
  windshield.rotation.x = -0.68;
  car.add(windshield);

  for (const px of [-0.81, 0.81]) {
    const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.62, 0.08), bodyPaintMat);
    pillar.position.set(px, 1.15, -0.96);
    pillar.rotation.x = -0.68;
    car.add(pillar);
  }

  // Front fascia recessed black honeycomb grille + chrome surround
  const grilleRecess = new THREE.Mesh(new THREE.BoxGeometry(1.74, 0.30, 0.12), darkTrimMat);
  grilleRecess.position.set(0, 0.62, 1.30);
  car.add(grilleRecess);

  const grilleTopChrome = new THREE.Mesh(new THREE.BoxGeometry(1.86, 0.04, 0.16), chromeMat);
  grilleTopChrome.position.set(0, 0.78, 1.32);
  car.add(grilleTopChrome);

  const grilleBotChrome = new THREE.Mesh(new THREE.BoxGeometry(1.86, 0.04, 0.16), chromeMat);
  grilleBotChrome.position.set(0, 0.46, 1.32);
  car.add(grilleBotChrome);

  // Horizontal chrome grille slats
  for (let i = -2; i <= 2; i++) {
    const slat = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.014, 0.04), chromeMat);
    slat.position.set(0, 0.62 + i * 0.045, 1.35);
    car.add(slat);
  }

  // Heavy 1970s chrome front bumper + bumperettes (overriders)
  const bumper = new THREE.Mesh(new THREE.BoxGeometry(1.98, 0.16, 0.22), chromeMat);
  bumper.position.set(0, 0.36, 1.42);
  bumper.castShadow = true;
  car.add(bumper);

  for (const bx of [-0.52, 0.52]) {
    const overrider = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.24, 0.12), chromeMat);
    overrider.position.set(bx, 0.38, 1.50);
    car.add(overrider);
  }

  // Front air dam / chin spoiler below bumper
  const chinSpoiler = new THREE.Mesh(new THREE.BoxGeometry(1.72, 0.11, 0.12), darkTrimMat);
  chinSpoiler.position.set(0, 0.22, 1.30);
  car.add(chinSpoiler);

  // Quad round 1970s muscle-car headlights with recessed metallic bezels + crisp warm-amber lenses
  const headlightXs = [-0.74, -0.54, 0.54, 0.74];
  headlightXs.forEach((hx) => {
    const housing = new THREE.Mesh(new THREE.CylinderGeometry(0.082, 0.082, 0.09, 20), darkTrimMat);
    housing.rotation.x = Math.PI / 2;
    housing.position.set(hx, 0.63, 1.33);
    car.add(housing);

    const bezel = new THREE.Mesh(new THREE.TorusGeometry(0.072, 0.012, 10, 22), chromeMat);
    bezel.position.set(hx, 0.63, 1.372);
    car.add(bezel);

    const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.058, 0.058, 0.025, 20), headlightMat);
    lens.rotation.x = Math.PI / 2;
    lens.position.set(hx, 0.63, 1.365);
    car.add(lens);
  });

  // Sleek amber parking / turn-signal corner lamps
  for (const ax of [-0.76, 0.76]) {
    const amber = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.045, 0.06), amberLampMat);
    amber.position.set(ax, 0.45, 1.38);
    car.add(amber);
  }

  // Left-side chrome side mirror
  const mirrorStem = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.08, 0.05), chromeMat);
  mirrorStem.position.set(-0.96, 0.90, -0.45);
  car.add(mirrorStem);
  const mirrorHead = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.09, 0.09), chromeMat);
  mirrorHead.position.set(-1.02, 0.95, -0.45);
  car.add(mirrorHead);

  // Vintage 5-spoke deep-dish alloy front wheels with treaded tires & brake rotors
  const wheelZ = 0.56;
  for (const wx of [-0.90, 0.90]) {
    const wheelGroup = new THREE.Group();
    wheelGroup.position.set(wx, 0.345, wheelZ);
    // Slight heroic steering turn on front wheels
    wheelGroup.rotation.y = 0.24;

    const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.345, 0.345, 0.25, 28), tireMat);
    tire.rotation.z = Math.PI / 2;
    tire.castShadow = true;
    wheelGroup.add(tire);

    const rimBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.215, 0.215, 0.26, 24), chromeMat);
    rimBarrel.rotation.z = Math.PI / 2;
    wheelGroup.add(rimBarrel);

    const rimInner = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 0.265, 20), darkTrimMat);
    rimInner.rotation.z = Math.PI / 2;
    wheelGroup.add(rimInner);

    // 5 vintage mag alloy spokes
    for (let s = 0; s < 5; s++) {
      const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.34, 0.052), chromeMat);
      spoke.rotation.x = (s / 5) * Math.PI * 2;
      spoke.position.x = wx < 0 ? -0.115 : 0.115;
      wheelGroup.add(spoke);
    }

    const hubCap = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.275, 16), chromeMat);
    hubCap.rotation.z = Math.PI / 2;
    wheelGroup.add(hubCap);

    car.add(wheelGroup);
  }

  // Tight, subtle headlight lens haze + warm ground pool strictly in front of car (clear of Lucia's sightline)
  const coneMat = new THREE.MeshBasicMaterial({
    color: '#ffe2ad',
    transparent: true,
    opacity: 0.022,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  for (const hx of [-0.63, 0.63]) {
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.85, 20, 1, true), coneMat);
    cone.rotation.x = -Math.PI / 2 - 0.16;
    cone.position.set(hx, 0.58, 1.80);
    car.add(cone);
  }

  const poolMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1.75, 2.0),
    new THREE.MeshBasicMaterial({
      map: headlightPoolTex,
      transparent: true,
      opacity: 0.34,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  poolMesh.rotation.x = -Math.PI / 2;
  poolMesh.position.set(0.10, 0.006, 2.18);
  car.add(poolMesh);

  return car;
}

function createNeonStreetBollard() {
  const group = new THREE.Group();
  group.name = 'ViceNeonBollard';
  // Sleek low Art Deco neon bollard cleanly outside Lucia's radius (r ~ 1.1m)
  group.position.set(-1.05, 0.0, -0.45);

  const metalMat = new THREE.MeshStandardMaterial({
    color: '#232632',
    metalness: 0.82,
    roughness: 0.24,
  });
  const chromeMat = new THREE.MeshStandardMaterial({
    color: '#dde6ee',
    metalness: 0.94,
    roughness: 0.12,
  });

  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.135, 0.08, 20), chromeMat);
  base.position.y = 0.04;
  base.castShadow = true;
  group.add(base);

  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.082, 0.092, 0.66, 20), metalMat);
  body.position.y = 0.41;
  body.castShadow = true;
  group.add(body);

  const cap = new THREE.Mesh(new THREE.SphereGeometry(0.082, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2), chromeMat);
  cap.position.y = 0.74;
  group.add(cap);

  // Dual glowing cyan + hot magenta neon rings
  const cyanRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.086, 0.013, 10, 24),
    new THREE.MeshStandardMaterial({
      color: '#00f0ff',
      emissive: new THREE.Color('#00f0ff'),
      emissiveIntensity: 2.8,
      toneMapped: false,
    })
  );
  cyanRing.rotation.x = Math.PI / 2;
  cyanRing.position.y = 0.64;
  group.add(cyanRing);

  const magentaRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.088, 0.011, 10, 24),
    new THREE.MeshStandardMaterial({
      color: '#ff2a85',
      emissive: new THREE.Color('#ff2a85'),
      emissiveIntensity: 2.5,
      toneMapped: false,
    })
  );
  magentaRing.rotation.x = Math.PI / 2;
  magentaRing.position.y = 0.56;
  group.add(magentaRing);

  return group;
}

function createStudioCyclorama() {
  const group = new THREE.Group();
  group.name = 'StudioCyclorama';

  // Seamless studio cyclorama L-sweep (floor + smooth cove + backdrop wall)
  const width = 22;
  const floorLen = 10;
  const curveR = 2.8;
  const wallH = 8.5;
  const curveSteps = 18;

  const profile = [];
  // Front floor edge to cove start
  profile.push([floorLen * 0.5, 0]);
  profile.push([0, 0]);
  profile.push([-1.8, 0]);

  // Smooth quarter-circle cove
  for (let i = 1; i <= curveSteps; i++) {
    const a = (i / curveSteps) * (Math.PI * 0.5);
    const z = -1.8 - Math.sin(a) * curveR;
    const y = curveR - Math.cos(a) * curveR;
    profile.push([z, y]);
  }
  // Vertical back wall
  profile.push([-1.8 - curveR, curveR + wallH]);

  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i < profile.length; i++) {
    const [z, y] = profile[i];
    const v = i / (profile.length - 1);
    positions.push(-width * 0.5, y, z);
    uvs.push(0, v);
    positions.push(width * 0.5, y, z);
    uvs.push(1, v);
  }

  for (let i = 0; i < profile.length - 1; i++) {
    const a = i * 2;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    // Counter-clockwise winding so floor normals face +Y and cove/back wall normals face +Z
    indices.push(a, b, c);
    indices.push(b, d, c);
  }

  const cycGeo = new THREE.BufferGeometry();
  cycGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  cycGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  cycGeo.setIndex(indices);
  cycGeo.computeVertexNormals();

  // Warm editorial cream studio canvas gradient texture (#dfd4c2 floor -> #f0e9dc backdrop)
  const gradCanvas = document.createElement('canvas');
  gradCanvas.width = 64;
  gradCanvas.height = 512;
  const gctx = gradCanvas.getContext('2d');
  const grad = gctx.createLinearGradient(0, 512, 0, 0);
  grad.addColorStop(0.0, '#ddd2bf');
  grad.addColorStop(0.42, '#e8dfd1');
  grad.addColorStop(1.0, '#f0e9dc');
  gctx.fillStyle = grad;
  gctx.fillRect(0, 0, 64, 512);
  const creamTex = new THREE.CanvasTexture(gradCanvas);
  creamTex.colorSpace = THREE.SRGBColorSpace;

  const cycMat = new THREE.MeshStandardMaterial({
    map: creamTex,
    color: '#ffffff',
    roughness: 0.90,
    metalness: 0.0,
    envMapIntensity: 0.35,
  });

  const cycMesh = new THREE.Mesh(cycGeo, cycMat);
  cycMesh.receiveShadow = true;
  group.add(cycMesh);

  // Subtle wireframe technical metric floor grid (shown only in WIREFRAME mode)
  const wireGrid = new THREE.GridHelper(16, 32, 0x00d8ff, 0x1d3448);
  wireGrid.position.y = 0.004;
  wireGrid.visible = false;
  group.add(wireGrid);

  return { group, cycMesh, cycMat, creamTex, wireGrid };
}

function createLightingRigs() {
  const allLights = new THREE.Group();
  allLights.name = 'ShowcaseLightingRigs';

  // ---- 1. VICE_NEON Hero Magic-Hour Lighting Rig ----
  const viceRig = new THREE.Group();

  // Warm Golden-Hour Sunset Key Light (clearly illuminates Lucia's face & skin)
  const viceKey = new THREE.DirectionalLight('#ffba8a', 2.75);
  viceKey.position.set(-2.6, 3.6, 3.3);
  viceKey.target.position.set(0, 1.0, 0);
  viceKey.castShadow = true;
  viceKey.shadow.mapSize.set(2048, 2048);
  viceKey.shadow.camera.left = -2.2;
  viceKey.shadow.camera.right = 2.2;
  viceKey.shadow.camera.top = 2.4;
  viceKey.shadow.camera.bottom = -0.5;
  viceKey.shadow.camera.near = 0.5;
  viceKey.shadow.camera.far = 14.0;
  viceKey.shadow.bias = -0.0004;
  viceKey.shadow.normalBias = 0.02;
  viceRig.add(viceKey, viceKey.target);

  // Soft warm front-right portrait bounce fill (prevents dark/murky close-ups)
  const viceFrontFill = new THREE.DirectionalLight('#ffe2cc', 0.92);
  viceFrontFill.position.set(1.85, 1.88, 2.95);
  viceFrontFill.target.position.set(0, 1.35, 0);
  viceRig.add(viceFrontFill, viceFrontFill.target);

  // Twilight sky / warm street bounce hemisphere light
  const viceHemi = new THREE.HemisphereLight('#f2c8e8', '#3c2a4d', 0.92);
  viceRig.add(viceHemi);

  // Electric Cyan Neon Rim SpotLight sculpting hair silhouette & right shoulder
  const viceCyanRim = new THREE.SpotLight('#00e5ff', 7.5, 10.0, Math.PI * 0.24, 0.72, 1.4);
  viceCyanRim.position.set(2.15, 2.35, -2.05);
  viceCyanRim.target.position.set(0, 1.18, 0);
  viceRig.add(viceCyanRim, viceCyanRim.target);

  // Subtle Hot-Magenta Art Deco Rim/Fill grazing left silhouette without over-tinting skin
  const viceMagentaFill = new THREE.SpotLight('#ff4ca8', 4.2, 9.5, Math.PI * 0.28, 0.82, 1.5);
  viceMagentaFill.position.set(-2.55, 1.95, -1.35);
  viceMagentaFill.target.position.set(0, 1.05, 0);
  viceRig.add(viceMagentaFill, viceMagentaFill.target);

  // Warm Muscle Car Headlight practical SpotLight strictly onto right-foreground wet asphalt
  const carHeadLight = new THREE.SpotLight('#ffe0a6', 3.4, 6.5, Math.PI * 0.24, 0.78, 1.8);
  carHeadLight.position.set(1.65, 0.62, 1.32);
  carHeadLight.target.position.set(0.85, 0.05, 2.55);
  viceRig.add(carHeadLight, carHeadLight.target);

  allLights.add(viceRig);

  // ---- 2. CREAM_STUDIO Benchmark Studio Lighting Rig ----
  const studioRig = new THREE.Group();
  studioRig.visible = false;

  const studioKey = new THREE.DirectionalLight('#fff2e0', 2.05);
  studioKey.position.set(-2.4, 3.6, 2.8);
  studioKey.target.position.set(0, 0.92, 0);
  studioKey.castShadow = true;
  studioKey.shadow.mapSize.set(2048, 2048);
  studioKey.shadow.camera.left = -2.2;
  studioKey.shadow.camera.right = 2.2;
  studioKey.shadow.camera.top = 2.4;
  studioKey.shadow.camera.bottom = -0.5;
  studioKey.shadow.camera.near = 0.5;
  studioKey.shadow.camera.far = 14.0;
  studioKey.shadow.bias = -0.0004;
  studioKey.shadow.normalBias = 0.02;
  studioRig.add(studioKey, studioKey.target);

  const studioFill = new THREE.DirectionalLight('#dfe8f4', 0.56);
  studioFill.position.set(2.8, 2.1, 2.4);
  studioRig.add(studioFill);

  const studioRim = new THREE.DirectionalLight('#fff6ea', 0.78);
  studioRim.position.set(0.6, 2.7, -3.2);
  studioRig.add(studioRim);

  const studioHemi = new THREE.HemisphereLight('#f7f2ea', '#c7baa6', 0.62);
  studioRig.add(studioHemi);

  allLights.add(studioRig);

  // ---- 3. CLAY & WIREFRAME Sculpt Inspection Lighting Rig ----
  const clayRig = new THREE.Group();
  clayRig.visible = false;

  const clayKey = new THREE.DirectionalLight('#fff4e8', 2.85);
  clayKey.position.set(-3.1, 3.2, 2.2);
  clayKey.castShadow = true;
  clayKey.shadow.mapSize.set(2048, 2048);
  clayKey.shadow.camera.left = -2.2;
  clayKey.shadow.camera.right = 2.2;
  clayKey.shadow.camera.top = 2.4;
  clayKey.shadow.camera.bottom = -0.5;
  clayKey.shadow.bias = -0.0004;
  clayKey.shadow.normalBias = 0.02;
  clayRig.add(clayKey);

  const clayRim = new THREE.DirectionalLight('#9ad2ff', 1.55);
  clayRim.position.set(2.4, 2.4, -2.5);
  clayRig.add(clayRim);

  const clayHemi = new THREE.HemisphereLight('#cfd8e8', '#2a2e38', 0.65);
  clayRig.add(clayHemi);

  allLights.add(clayRig);

  // ---- 4. SSS_INSPECTOR Warm Dermal Backlight Rig ----
  const sssRig = new THREE.Group();
  sssRig.visible = false;

  // Strong warm dermal backlight behind Lucia's ears, neck & shoulders
  const sssBackLight = new THREE.SpotLight('#ff6a33', 14.0, 9.0, Math.PI * 0.28, 0.68, 1.2);
  sssBackLight.position.set(0.18, 1.62, -1.75);
  sssBackLight.target.position.set(0.0, 1.38, 0.0);
  sssRig.add(sssBackLight, sssBackLight.target);

  const sssRimLeft = new THREE.DirectionalLight('#ff925c', 2.4);
  sssRimLeft.position.set(-2.2, 1.9, -1.6);
  sssRig.add(sssRimLeft);

  const sssFrontSoft = new THREE.DirectionalLight('#ffd8c4', 0.72);
  sssFrontSoft.position.set(0.8, 1.8, 2.6);
  sssRig.add(sssFrontSoft);

  const sssHemi = new THREE.HemisphereLight('#5c3848', '#1c1018', 0.45);
  sssRig.add(sssHemi);

  allLights.add(sssRig);

  return {
    allLights,
    viceRig,
    studioRig,
    clayRig,
    sssRig,
    viceCyanRim,
    viceMagentaFill,
  };
}

export function createViceCityWorld(scene, renderer) {
  const root = new THREE.Group();
  root.name = 'ViceCityShowcaseWorld';
  scene.add(root);

  const envMaps = buildViceNeonEnvMap(renderer);
  const asphaltTextures = createAsphaltTextures();
  const sidewalkTexture = createSidewalkTexture();
  const barkTex = createPalmBarkTexture();
  const frondTex = createPalmFrondTexture();
  const tireTreadTex = createTireTreadTexture();
  const contactShadowTex = createContactShadowTexture();
  const headlightPoolTex = createHeadlightPoolTexture();

  // ---- VICE_NEON World Group ----
  const viceCityGroup = new THREE.Group();
  viceCityGroup.name = 'ViceCityNeonWorld';
  root.add(viceCityGroup);

  const skyDome = createSunsetSkyDome();
  viceCityGroup.add(skyDome.mesh);

  const asphalt = createWetAsphaltStreet(asphaltTextures);
  viceCityGroup.add(asphalt.mesh, asphalt.markingsGroup);

  const sidewalk = createSidewalkAndCurb(sidewalkTexture);
  viceCityGroup.add(sidewalk);

  const hotel = createArtDecoHotelFacade();
  viceCityGroup.add(hotel);

  const skyline = createDistantSkyline();
  viceCityGroup.add(skyline);

  // 7 Swaying Tropical Florida Palm Trees framing Ocean Drive
  const barkMat = new THREE.MeshStandardMaterial({
    map: barkTex,
    roughness: 0.88,
    metalness: 0.02,
  });
  const frondMat = new THREE.MeshStandardMaterial({
    map: frondTex,
    alphaTest: 0.35,
    side: THREE.DoubleSide,
    roughness: 0.62,
    metalness: 0.04,
  });
  const frondGeo = createCurvedPalmFrondGeometry(2.15, 0.76);

  // Sculptural tropical palms positioned at Z = -10.5..-16.5 so their swaying silhouetted crowns arc visibly across the sunset sky in FULL_BODY!
  const palmConfigs = [
    { x: -1.45, z: -12.6, height: 4.3, leanX: 0.75, leanZ: 0.25, rotY: 0.6, phase: 0.0 },
    { x: 1.05, z: -14.2, height: 4.8, leanX: -0.68, leanZ: 0.30, rotY: 2.1, phase: 1.2 },
    { x: 3.10, z: -11.8, height: 4.0, leanX: -0.58, leanZ: 0.22, rotY: 3.5, phase: 2.4 },
    { x: 5.45, z: -14.8, height: 5.1, leanX: -0.72, leanZ: 0.35, rotY: 0.9, phase: 3.6 },
    { x: -6.95, z: -12.5, height: 4.9, leanX: 0.65, leanZ: 0.28, rotY: 4.8, phase: 4.7 },
    { x: 2.25, z: -17.8, height: 5.6, leanX: 0.55, leanZ: -0.25, rotY: 2.9, phase: 1.8 },
    // Far-side (+Z) beachfront promenade palms grounding SIDE_REAR_34 & 360° horizon
    { x: -9.20, z: 9.40, height: 5.2, leanX: 0.45, leanZ: -0.35, rotY: 1.2, phase: 0.7 },
    { x: -4.40, z: 9.80, height: 5.4, leanX: -0.38, leanZ: -0.42, rotY: 2.9, phase: 1.9 },
    { x: -0.80, z: 10.60, height: 4.9, leanX: 0.52, leanZ: -0.30, rotY: 4.5, phase: 3.6 },
    { x: 4.20, z: 9.60, height: 5.3, leanX: -0.48, leanZ: -0.32, rotY: 0.6, phase: 2.4 },
    { x: 9.00, z: 10.10, height: 5.1, leanX: -0.42, leanZ: -0.38, rotY: 3.8, phase: 4.8 },
  ];

  const palms = palmConfigs.map((cfg) => {
    const p = createPalmTree(cfg, barkMat, frondMat, frondGeo);
    viceCityGroup.add(p.root);
    return p;
  });

  // Hero Prop: Classic 1970s Leonida Muscle Car Corner (right side)
  const muscleCar = createMuscleCarCorner(tireTreadTex, headlightPoolTex);
  viceCityGroup.add(muscleCar);

  // Sleek Vice City Neon Street Bollard (left midground)
  const bollard = createNeonStreetBollard();
  viceCityGroup.add(bollard);

  // ---- Studio Cyclorama Group (CREAM_STUDIO / CLAY / WIREFRAME / SSS_INSPECTOR) ----
  const studio = createStudioCyclorama();
  studio.group.visible = false;
  root.add(studio.group);

  // Soft grounded contact shadow disk right under Lucia's boots at (0, 0.003, 0)
  const contactShadowMat = new THREE.MeshBasicMaterial({
    map: contactShadowTex,
    transparent: true,
    opacity: 0.62,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const contactShadow = new THREE.Mesh(new THREE.PlaneGeometry(0.95, 0.95), contactShadowMat);
  contactShadow.rotation.x = -Math.PI / 2;
  contactShadow.position.set(0, 0.003, 0.02);
  contactShadow.renderOrder = 2;
  root.add(contactShadow);

  // ---- Lighting Rigs ----
  const lighting = createLightingRigs();
  root.add(lighting.allLights);

  let currentMode = VIEW_MODES.VICE_NEON;

  function setViewMode(mode) {
    currentMode = mode;

    const isVice = mode === VIEW_MODES.VICE_NEON;
    const isCream = mode === VIEW_MODES.CREAM_STUDIO;
    const isClay = mode === VIEW_MODES.CLAY;
    const isWire = mode === VIEW_MODES.WIREFRAME;
    const isSSS = mode === VIEW_MODES.SSS_INSPECTOR;

    viceCityGroup.visible = isVice;
    studio.group.visible = !isVice;
    studio.wireGrid.visible = isWire;

    lighting.viceRig.visible = isVice;
    lighting.studioRig.visible = isCream;
    lighting.clayRig.visible = isClay || isWire;
    lighting.sssRig.visible = isSSS;

    if (isVice) {
      scene.background = new THREE.Color('#1d1136');
      scene.fog = new THREE.FogExp2('#2e1a42', 0.0165);
      scene.environment = envMaps.viceEnv;
      contactShadowMat.opacity = 0.58;
      contactShadow.visible = true;
    } else if (isCream) {
      scene.background = new THREE.Color('#efe8dc');
      scene.fog = new THREE.Fog('#ece4d7', 10.0, 26.0);
      scene.environment = envMaps.studioEnv;
      studio.cycMat.map = studio.creamTex;
      studio.cycMat.color.set('#ffffff');
      studio.cycMat.roughness = 0.90;
      studio.cycMat.needsUpdate = true;
      contactShadowMat.opacity = 0.62;
      contactShadow.visible = true;
    } else if (isClay) {
      scene.background = new THREE.Color('#23262e');
      scene.fog = new THREE.Fog('#23262e', 9.0, 24.0);
      scene.environment = envMaps.darkEnv;
      studio.cycMat.map = null;
      studio.cycMat.color.set('#2a2e37');
      studio.cycMat.roughness = 0.88;
      studio.cycMat.needsUpdate = true;
      contactShadowMat.opacity = 0.55;
      contactShadow.visible = true;
    } else if (isWire) {
      scene.background = new THREE.Color('#0f141e');
      scene.fog = new THREE.Fog('#0f141e', 10.0, 25.0);
      scene.environment = envMaps.darkEnv;
      studio.cycMat.map = null;
      studio.cycMat.color.set('#121925');
      studio.cycMat.roughness = 0.95;
      studio.cycMat.needsUpdate = true;
      contactShadow.visible = false;
    } else if (isSSS) {
      scene.background = new THREE.Color('#0c0810');
      scene.fog = new THREE.Fog('#0c0810', 8.0, 22.0);
      scene.environment = envMaps.darkEnv;
      studio.cycMat.map = null;
      studio.cycMat.color.set('#140d18');
      studio.cycMat.roughness = 0.92;
      studio.cycMat.needsUpdate = true;
      contactShadowMat.opacity = 0.48;
      contactShadow.visible = true;
    }
  }

  function update(elapsedSec, _deltaSec) {
    if (currentMode === VIEW_MODES.VICE_NEON) {
      skyDome.uniforms.uTime.value = elapsedSec;
      asphalt.uniforms.uTime.value = elapsedSec;

      // Gentle coastal breeze swaying palm crowns & individual fronds
      for (const palm of palms) {
        const breeze = Math.sin(elapsedSec * 1.05 + palm.phase) * 0.045;
        const gust = Math.sin(elapsedSec * 2.15 + palm.phase * 1.7) * 0.018;
        palm.crown.rotation.z = breeze + gust;
        palm.crown.rotation.x = Math.cos(elapsedSec * 0.85 + palm.phase) * 0.028;

        for (const f of palm.fronds) {
          f.pivot.rotation.x =
            f.basePitch + Math.sin(elapsedSec * 1.6 + palm.phase + f.offset) * 0.032;
        }
      }

      // Subtle living Vice City neon micro-shimmer
      lighting.viceCyanRim.intensity = 7.35 + Math.sin(elapsedSec * 3.8) * 0.25;
      lighting.viceMagentaFill.intensity = 4.1 + Math.cos(elapsedSec * 2.9 + 0.7) * 0.2;
    }
  }

  // Apply default VICE_NEON state immediately
  setViewMode(VIEW_MODES.VICE_NEON);

  return {
    root,
    setViewMode,
    update,
    dispose() {
      envMaps.dispose();
    },
  };
}
