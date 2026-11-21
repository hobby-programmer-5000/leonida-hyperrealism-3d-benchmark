/**
 * Leonida v2 — Procedural & Baked World Texture Loaders
 * Generates high-craft palm frond alpha cutouts, weathered Miami concrete sidewalks,
 * warm cream cyclorama studio floor, and loads/enhances baked dark wet asphalt + organic puddle masks.
 */

import * as THREE from 'three';

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Load a texture asynchronously (never rejects — falls back cleanly to fallbackCanvasTexture).
 */
function loadImageTexture(url, { colorSpace = THREE.NoColorSpace, wrap = THREE.ClampToEdgeWrapping, repeat = [1, 1], anisotropy = 8 } = {}) {
  return new Promise((resolve) => {
    const loader = new THREE.TextureLoader();
    loader.load(
      url,
      (tex) => {
        tex.colorSpace = colorSpace;
        tex.wrapS = wrap;
        tex.wrapT = wrap;
        tex.repeat.set(repeat[0], repeat[1]);
        tex.anisotropy = anisotropy;
        tex.needsUpdate = true;
        resolve(tex);
      },
      undefined,
      () => resolve(null)
    );
  });
}

/**
 * Fallback procedural wet asphalt albedo (dark charcoal #121218, ZERO pink spots!).
 */
function createFallbackAsphaltAlbedo() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rng = mulberry32(8601);

  ctx.fillStyle = '#14141b';
  ctx.fillRect(0, 0, size, size);

  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const g = 16 + Math.floor(rng() * 18);
    d[i] = g;
    d[i + 1] = g;
    d[i + 2] = Math.min(255, g + 5);
    d[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

/**
 * Fallback procedural puddle mask if PNG isn't available.
 */
function createFallbackPuddleMask() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, size, size);

  const pools = [
    [size * 0.41, size * 0.51, size * 0.14],
    [size * 0.59, size * 0.47, size * 0.16],
    [size * 0.51, size * 0.28, size * 0.18],
  ];
  for (const [x, y, r] of pools) {
    const grd = ctx.createRadialGradient(x, y, r * 0.2, x, y, r);
    grd.addColorStop(0, 'rgba(255,255,255,0.95)');
    grd.addColorStop(0.7, 'rgba(255,255,255,0.65)');
    grd.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grd;
    ctx.fillRect(0, 0, size, size);
  }
  // Keep boots island clear
  const dry = ctx.createRadialGradient(size * 0.5, size * 0.5, 4, size * 0.5, size * 0.5, size * 0.045);
  dry.addColorStop(0, 'rgba(0,0,0,1)');
  dry.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = dry;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.NoColorSpace;
  return tex;
}

/**
 * Load the Pass 5 baked dark wet Ocean Drive asphalt, 2048x2048 tarmac aggregate normal/roughness,
 * organic puddle mask, car metallic flake/tire normals, and coastal Art Deco stucco maps.
 */
export async function createWetAsphaltTextures(maxAnisotropy = 16) {
  const [
    albedoBaked,
    normalBaked,
    roughnessBaked,
    puddleBaked,
    carFlakeNormal,
    tireNormal,
    stuccoNormal,
    stuccoRoughness,
  ] = await Promise.all([
    loadImageTexture('./assets/textures/world_asphalt_albedo.png', {
      colorSpace: THREE.SRGBColorSpace,
      wrap: THREE.ClampToEdgeWrapping,
      anisotropy: maxAnisotropy,
    }),
    loadImageTexture('./assets/textures/world_asphalt_normal.png', {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.RepeatWrapping,
      repeat: [12, 12],
      anisotropy: maxAnisotropy,
    }),
    loadImageTexture('./assets/textures/world_asphalt_roughness.png', {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.ClampToEdgeWrapping,
      anisotropy: maxAnisotropy,
    }),
    loadImageTexture('./assets/textures/world_puddle_mask.png', {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.ClampToEdgeWrapping,
      anisotropy: maxAnisotropy,
    }),
    loadImageTexture('./assets/textures/world_car_flake_normal.png', {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.RepeatWrapping,
      repeat: [22, 22],
      anisotropy: maxAnisotropy,
    }),
    loadImageTexture('./assets/textures/world_tire_normal.png', {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.RepeatWrapping,
      repeat: [1, 1],
      anisotropy: maxAnisotropy,
    }),
    loadImageTexture('./assets/textures/world_stucco_normal.png', {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.RepeatWrapping,
      repeat: [1, 1],
      anisotropy: maxAnisotropy,
    }),
    loadImageTexture('./assets/textures/world_stucco_roughness.png', {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.RepeatWrapping,
      repeat: [1, 1],
      anisotropy: maxAnisotropy,
    }),
  ]);

  // Crisp seamless distant-street dark asphalt texture for outer street continuation
  const outerCanvas = document.createElement('canvas');
  outerCanvas.width = 256;
  outerCanvas.height = 256;
  const octx = outerCanvas.getContext('2d');
  const rng = mulberry32(4419);
  octx.fillStyle = '#101016';
  octx.fillRect(0, 0, 256, 256);
  const oimg = octx.getImageData(0, 0, 256, 256);
  for (let i = 0; i < oimg.data.length; i += 4) {
    const v = 13 + Math.floor(rng() * 14);
    oimg.data[i] = v;
    oimg.data[i + 1] = v;
    oimg.data[i + 2] = v + 4;
    oimg.data[i + 3] = 255;
  }
  octx.putImageData(oimg, 0, 0);
  const outerAsphalt = new THREE.CanvasTexture(outerCanvas);
  outerAsphalt.colorSpace = THREE.SRGBColorSpace;
  outerAsphalt.wrapS = THREE.RepeatWrapping;
  outerAsphalt.wrapT = THREE.RepeatWrapping;
  outerAsphalt.repeat.set(22, 22);
  outerAsphalt.anisotropy = maxAnisotropy;

  return {
    albedoMap: albedoBaked || createFallbackAsphaltAlbedo(),
    normalMap: normalBaked,
    roughnessMap: roughnessBaked,
    puddleMaskMap: puddleBaked || createFallbackPuddleMask(),
    outerAsphaltMap: outerAsphalt,
    carFlakeNormalMap: carFlakeNormal,
    tireNormalMap: tireNormal,
    stuccoNormalMap: stuccoNormal,
    stuccoRoughnessMap: stuccoRoughness,
  };
}

/**
 * Create lush, crisp feathered Florida Palm Frond CanvasTexture (with alpha cutout).
 * Central tapered rachis stem + 38 pairs of naturally arched pointed palm leaflets.
 */
export function createPalmFrondTexture(maxAnisotropy = 8) {
  const w = 512;
  const h = 512;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const rng = mulberry32(19843);

  ctx.clearRect(0, 0, w, h);

  // Draw central tapered rachis stem from base (y=h) to tip (y=12)
  const stemGrad = ctx.createLinearGradient(0, h, 0, 0);
  stemGrad.addColorStop(0.0, '#1e2c15');
  stemGrad.addColorStop(0.6, '#263a1c');
  stemGrad.addColorStop(1.0, '#324822');

  ctx.beginPath();
  ctx.moveTo(w * 0.5 - 6.5, h);
  ctx.lineTo(w * 0.5 + 6.5, h);
  ctx.lineTo(w * 0.5 + 1.5, 16);
  ctx.lineTo(w * 0.5 - 1.5, 16);
  ctx.closePath();
  ctx.fillStyle = stemGrad;
  ctx.fill();

  // Draw 40 pairs of feathered, gracefully curving Florida coconut/queen palm leaflets
  const numPairs = 40;
  for (let i = 0; i < numPairs; i++) {
    const t = i / (numPairs - 1); // 0 = base near trunk, 1 = frond tip
    const yBase = h * (0.94 - t * 0.89);

    // Classic palm frond envelope: narrow at petiole base, widest in lower-mid, tapering smoothly to feathered point
    const env = Math.sin(Math.pow(t, 0.72) * Math.PI);
    const leafletLen = (34 + 198 * env) * (0.90 + 0.18 * rng());
    const leafletWidth = (4.8 + 6.8 * Math.sin(t * Math.PI)) * (0.88 + 0.22 * rng());

    for (const side of [-1, 1]) {
      const sweepUp = (0.14 + 0.58 * t + (rng() - 0.5) * 0.08) * leafletLen;
      const droopTip = (18 + 38 * (1.0 - t * 0.55)) * (0.8 + 0.35 * rng());
      const x0 = w * 0.5 + side * (2.0 * (1.0 - t * 0.6));
      const xMid = x0 + side * leafletLen * 0.56;
      const yMid = yBase - sweepUp * 0.68;
      const xTip = x0 + side * leafletLen;
      const yTip = yBase - sweepUp + droopTip;

      // Subtle deep palm-olive variation catching backlit sunset warmth
      const shade = 24 + Math.floor(rng() * 18);
      const r = Math.floor(shade * 0.85);
      const g = Math.floor(shade * 1.28);
      const b = Math.floor(shade * 0.62);
      ctx.fillStyle = `rgb(${r},${g},${b})`;

      ctx.beginPath();
      ctx.moveTo(x0, yBase - leafletWidth * 0.55);
      ctx.quadraticCurveTo(xMid, yMid - leafletWidth * 0.62, xTip, yTip);
      ctx.quadraticCurveTo(xMid, yMid + leafletWidth * 0.45, x0, yBase + leafletWidth * 0.45);
      ctx.closePath();
      ctx.fill();
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Create weathered Miami Ocean Drive concrete sidewalk paving + expansion joints.
 */
export function createSidewalkTexture(maxAnisotropy = 8) {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rng = mulberry32(7731);

  ctx.fillStyle = '#474348';
  ctx.fillRect(0, 0, size, size);

  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const n = Math.floor((rng() - 0.5) * 20);
    d[i] = Math.max(0, Math.min(255, 76 + n));
    d[i + 1] = Math.max(0, Math.min(255, 71 + n));
    d[i + 2] = Math.max(0, Math.min(255, 75 + n));
    d[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);

  // Subtle concrete paving slab expansion joints
  ctx.strokeStyle = 'rgba(18, 16, 22, 0.55)';
  ctx.lineWidth = 3;
  for (let k = 0; k <= 4; k++) {
    const p = (k * size) / 4;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, p);
    ctx.lineTo(size, p);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.anisotropy = maxAnisotropy;
  return tex;
}

/**
 * Create subtle fibrous trunk bark texture for curved Florida Palm Trees.
 */
export function createPalmBarkTexture(maxAnisotropy = 4) {
  const w = 128;
  const h = 512;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const rng = mulberry32(3197);

  ctx.fillStyle = '#2a221d';
  ctx.fillRect(0, 0, w, h);

  // Horizontal palm trunk growth rings
  for (let y = 0; y < h; y += 10) {
    const shade = 24 + Math.floor(rng() * 18);
    ctx.fillStyle = `rgb(${shade + 12}, ${shade + 6}, ${shade + 2})`;
    ctx.fillRect(0, y, w, 5 + Math.floor(rng() * 3));
    ctx.fillStyle = 'rgba(12, 9, 8, 0.55)';
    ctx.fillRect(0, y + 6, w, 2);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 5);
  tex.anisotropy = maxAnisotropy;
  return tex;
}

/**
 * Create museum-clean Warm Cream Studio floor radial gradient texture matching ref_01_studio_turnaround.png.
 * Fades cleanly to exact #f3ede3 (scene.background) before outer rim for a 100% seamless cyclorama!
 */
export function createStudioFloorTexture() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#f3ede3';
  ctx.fillRect(0, 0, size, size);

  const grd = ctx.createRadialGradient(size * 0.5, size * 0.5, size * 0.03, size * 0.5, size * 0.5, size * 0.44);
  grd.addColorStop(0.0, '#f6f1e8');
  grd.addColorStop(0.45, '#f4eee5');
  grd.addColorStop(0.78, '#f3ede3');
  grd.addColorStop(1.0, '#f3ede3');
  ctx.fillStyle = grd;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
