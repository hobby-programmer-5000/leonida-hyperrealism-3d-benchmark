import * as THREE from 'three';

/**
 * Shared UV landmark coordinates for Lucia's sculpted head mesh (u=0.5 is nose midline,
 * v=1.0 is crown, v=0.0 is lower neck). Keeps facial complexion shading, rosy blush,
 * freckles, eye-socket occlusion, and brow shading aligned to sub-millimeter precision.
 */
export const FACE_UV_LANDMARKS = {
  centerU: 0.5,
  eyeOffsetU: 0.078,
  eyeV: 0.542,
  browV: 0.595,
  noseTipV: 0.440,
  cheekOffsetU: 0.130,
  cheekV: 0.455,
  lipV: 0.324,
  chinV: 0.215,
  earOffsetU: 0.245,
  earV: 0.505,
};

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

function createCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function configureTexture(canvas, { colorSpace = THREE.SRGBColorSpace, repeat = [1, 1], wrap = THREE.RepeatWrapping, anisotropy = 8 } = {}) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = colorSpace;
  tex.wrapS = wrap;
  tex.wrapT = wrap;
  tex.repeat.set(repeat[0], repeat[1]);
  tex.anisotropy = anisotropy;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generate a tangent-space normal map from a 2D height field Float32Array (width * height).
 */
function heightFieldToNormalTexture(heightData, width, height, strength = 2.0, repeat = [1, 1]) {
  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(width, height);
  const d = img.data;

  for (let y = 0; y < height; y++) {
    const ym = (y - 1 + height) % height;
    const yp = (y + 1) % height;
    for (let x = 0; x < width; x++) {
      const xm = (x - 1 + width) % width;
      const xp = (x + 1) % width;

      const hL = heightData[y * width + xm];
      const hR = heightData[y * width + xp];
      const hD = heightData[ym * width + x];
      const hU = heightData[yp * width + x];

      const dx = (hL - hR) * strength;
      const dy = (hD - hU) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.sqrt(dx * dx + dy * dy + dz * dz);

      const idx = (y * width + x) * 4;
      d[idx] = Math.round((dx * invLen * 0.5 + 0.5) * 255);
      d[idx + 1] = Math.round((dy * invLen * 0.5 + 0.5) * 255);
      d[idx + 2] = Math.round((dz * invLen * 0.5 + 0.5) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return configureTexture(canvas, { colorSpace: THREE.NoColorSpace, repeat });
}

/**
 * 1024x1024 Warm Latina olive-tan complexion albedo + subtle facial micro-mottling,
 * rosy dermal blush on cheeks/nose/ears, natural freckles, and subtle eye-socket shading.
 */
function buildSkinTextures() {
  const W = 1024;
  const H = 1024;
  const rand = mulberry32(6061996);

  // Albedo canvas
  const albedoCanvas = createCanvas(W, H);
  const ctx = albedoCanvas.getContext('2d');

  // Rich warm Latina olive-tan base gradient (slightly warmer upper chest/face, grounded neck shadow)
  const baseGrad = ctx.createLinearGradient(0, 0, 0, H);
  baseGrad.addColorStop(0.0, '#b57b58');
  baseGrad.addColorStop(0.28, '#c48a66');
  baseGrad.addColorStop(0.62, '#c88e6a');
  baseGrad.addColorStop(0.86, '#bc8360');
  baseGrad.addColorStop(1.0, '#ab7250');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, W, H);

  // Subtle organic epidermal mottling (melanin + hemoglobin micro-variation)
  for (let i = 0; i < 4200; i++) {
    const x = rand() * W;
    const y = rand() * H;
    const r = 4 + rand() * 24;
    const warm = rand() > 0.45;
    ctx.fillStyle = warm
      ? `rgba(176, 98, 66, ${(0.012 + rand() * 0.022).toFixed(4)})`
      : `rgba(218, 174, 134, ${(0.012 + rand() * 0.020).toFixed(4)})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Helper: convert UV (v=1 top, v=0 bottom) to canvas pixel
  const uvToPx = (u, v) => [u * W, (1.0 - v) * H];
  const radialTint = (u, v, rx, ry, innerColor, outerColor) => {
    const [cx, cy] = uvToPx(u, v);
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    const g = ctx.createRadialGradient(0, 0, 0, 0, 0, rx * W);
    g.addColorStop(0, innerColor);
    g.addColorStop(1, outerColor);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, rx * W, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  const L = FACE_UV_LANDMARKS;

  // Warm capillary cheek blush (natural sun-kissed Miami glow)
  radialTint(L.centerU - L.cheekOffsetU, L.cheekV, 0.085, 0.062, 'rgba(186, 84, 68, 0.20)', 'rgba(186, 84, 68, 0.0)');
  radialTint(L.centerU + L.cheekOffsetU, L.cheekV, 0.085, 0.062, 'rgba(186, 84, 68, 0.20)', 'rgba(186, 84, 68, 0.0)');

  // Warm nose tip & bridge flush
  radialTint(L.centerU, L.noseTipV + 0.01, 0.042, 0.045, 'rgba(184, 88, 66, 0.16)', 'rgba(184, 88, 66, 0.0)');
  // Subtle forehead warmth & chin blush
  radialTint(L.centerU, 0.72, 0.14, 0.075, 'rgba(206, 146, 108, 0.12)', 'rgba(206, 146, 108, 0.0)');
  radialTint(L.centerU, L.chinV + 0.02, 0.048, 0.036, 'rgba(176, 88, 68, 0.12)', 'rgba(176, 88, 68, 0.0)');

  // Warm ear lobe & helix blush
  radialTint(L.centerU - L.earOffsetU, L.earV, 0.055, 0.065, 'rgba(190, 76, 58, 0.22)', 'rgba(190, 76, 58, 0.0)');
  radialTint(L.centerU + L.earOffsetU, L.earV, 0.055, 0.065, 'rgba(190, 76, 58, 0.22)', 'rgba(190, 76, 58, 0.0)');

  // Natural recessed eye-socket, warm tear-trough & lash-line smoky depth
  radialTint(L.centerU - L.eyeOffsetU, L.eyeV + 0.010, 0.056, 0.032, 'rgba(72, 40, 30, 0.30)', 'rgba(72, 40, 30, 0.0)');
  radialTint(L.centerU + L.eyeOffsetU, L.eyeV + 0.010, 0.056, 0.032, 'rgba(72, 40, 30, 0.30)', 'rgba(72, 40, 30, 0.0)');
  // Warm subtle under-eye tear-trough shading (eliminates cool pale lower-lid contrast!)
  radialTint(L.centerU - L.eyeOffsetU, L.eyeV - 0.018, 0.044, 0.018, 'rgba(118, 66, 50, 0.28)', 'rgba(118, 66, 50, 0.0)');
  radialTint(L.centerU + L.eyeOffsetU, L.eyeV - 0.018, 0.044, 0.018, 'rgba(118, 66, 50, 0.28)', 'rgba(118, 66, 50, 0.0)');
  // Subtle natural eyeliner rim
  radialTint(L.centerU - L.eyeOffsetU, L.eyeV, 0.034, 0.014, 'rgba(32, 18, 14, 0.34)', 'rgba(32, 18, 14, 0.0)');
  radialTint(L.centerU + L.eyeOffsetU, L.eyeV, 0.034, 0.014, 'rgba(32, 18, 14, 0.34)', 'rgba(32, 18, 14, 0.0)');

  // Delicate nasal sidewall contour shading so slender nose bridge & tip pop dimensionally
  radialTint(L.centerU - 0.024, L.noseTipV + 0.046, 0.014, 0.048, 'rgba(104, 62, 44, 0.20)', 'rgba(104, 62, 44, 0.0)');
  radialTint(L.centerU + 0.024, L.noseTipV + 0.046, 0.014, 0.048, 'rgba(104, 62, 44, 0.20)', 'rgba(104, 62, 44, 0.0)');
  // Nostril underside soft occlusion & philtrum/lip contour shading
  radialTint(L.centerU - 0.015, L.noseTipV - 0.020, 0.014, 0.010, 'rgba(58, 30, 22, 0.44)', 'rgba(58, 30, 22, 0.0)');
  radialTint(L.centerU + 0.015, L.noseTipV - 0.020, 0.014, 0.010, 'rgba(58, 30, 22, 0.44)', 'rgba(58, 30, 22, 0.0)');
  // Subtle rose lip base under-tint + soft modiolus corner dimples
  radialTint(L.centerU, L.lipV, 0.058, 0.028, 'rgba(156, 76, 68, 0.44)', 'rgba(156, 76, 68, 0.0)');
  radialTint(L.centerU - 0.068, L.lipV - 0.002, 0.018, 0.014, 'rgba(108, 62, 46, 0.16)', 'rgba(108, 62, 46, 0.0)');
  radialTint(L.centerU + 0.068, L.lipV - 0.002, 0.018, 0.014, 'rgba(108, 62, 46, 0.16)', 'rgba(108, 62, 46, 0.0)');
  // Gentle mentolabial fold & soft under-jaw ambient shadow
  radialTint(L.centerU, L.lipV - 0.036, 0.042, 0.015, 'rgba(92, 52, 38, 0.24)', 'rgba(92, 52, 38, 0.0)');
  radialTint(L.centerU, 0.12, 0.28, 0.09, 'rgba(84, 48, 34, 0.30)', 'rgba(84, 48, 34, 0.0)');

  // Lucia's delicate sun-kissed natural freckles across nose bridge & upper cheekbones (soft & refined!)
  for (let i = 0; i < 65; i++) {
    const spreadU = (rand() - 0.5) * 0.24;
    const spreadV = (rand() - 0.5) * 0.065;
    const fu = L.centerU + spreadU;
    const fv = L.noseTipV + 0.024 + spreadV - Math.abs(spreadU) * 0.16;
    const [px, py] = uvToPx(fu, fv);
    const fr = 0.7 + rand() * 1.2;
    ctx.fillStyle = `rgba(112, 66, 44, ${(0.07 + rand() * 0.11).toFixed(3)})`;
    ctx.beginPath();
    ctx.arc(px, py, fr, 0, Math.PI * 2);
    ctx.fill();
  }
  // Subtle beauty mark on right lower cheekbone
  {
    const [mx, my] = uvToPx(L.centerU - 0.104, L.cheekV - 0.036);
    ctx.fillStyle = 'rgba(78, 44, 30, 0.36)';
    ctx.beginPath();
    ctx.arc(mx, my, 1.7, 0, Math.PI * 2);
    ctx.fill();
  }

  // Fine micro-pore speckle in albedo (very delicate so it adds realism at 0.78m portrait)
  for (let i = 0; i < 7000; i++) {
    const x = rand() * W;
    const y = rand() * H;
    ctx.fillStyle = rand() > 0.5 ? 'rgba(96, 58, 40, 0.055)' : 'rgba(232, 188, 152, 0.045)';
    ctx.fillRect(x, y, 1.5, 1.5);
  }

  // Controlled Non-Plastic Skin Roughness Map (512x512): matte-satin 0.48-0.54 baseline,
  // gently refined T-zone (nose/forehead/cheek highlights ~0.39-0.43) so skin NEVER looks waxy!
  const RW = 512;
  const RH = 512;
  const roughCanvas = createCanvas(RW, RH);
  const rctx = roughCanvas.getContext('2d');
  rctx.fillStyle = 'rgb(132, 132, 132)'; // ~0.518 roughness baseline
  rctx.fillRect(0, 0, RW, RH);

  const roughZone = (u, v, rx, ry, val) => {
    const cx = u * RW;
    const cy = (1.0 - v) * RH;
    rctx.save();
    rctx.translate(cx, cy);
    rctx.scale(1, ry / rx);
    const g = rctx.createRadialGradient(0, 0, 0, 0, 0, rx * RW);
    g.addColorStop(0, `rgba(${val}, ${val}, ${val}, 0.75)`);
    g.addColorStop(1, `rgba(${val}, ${val}, ${val}, 0.0)`);
    rctx.fillStyle = g;
    rctx.beginPath();
    rctx.arc(0, 0, rx * RW, 0, Math.PI * 2);
    rctx.fill();
    rctx.restore();
  };

  // Natural subtle sebum satin on nose bridge, forehead center, cheekbones, eyelids
  roughZone(L.centerU, L.noseTipV + 0.02, 0.036, 0.085, 102); // ~0.40
  roughZone(L.centerU, 0.70, 0.11, 0.06, 110); // ~0.43
  roughZone(L.centerU - L.cheekOffsetU, L.cheekV + 0.015, 0.065, 0.045, 108);
  roughZone(L.centerU + L.cheekOffsetU, L.cheekV + 0.015, 0.065, 0.045, 108);
  roughZone(L.centerU, L.chinV + 0.015, 0.042, 0.032, 112);

  // Subtle pore roughness breakup
  for (let i = 0; i < 4000; i++) {
    const x = rand() * RW;
    const y = rand() * RH;
    const v = 114 + Math.floor(rand() * 34);
    rctx.fillStyle = `rgba(${v},${v},${v},0.35)`;
    rctx.fillRect(x, y, 2, 2);
  }

  // Smooth procedural tangent-space micro-pore normal map (mipmap + 8x anisotropy filtered -> ZERO static noise!)
  const NW = 512;
  const NH = 512;
  const poreHeight = new Float32Array(NW * NH);
  for (let y = 0; y < NH; y++) {
    const ny = (y / NH) * Math.PI * 2;
    for (let x = 0; x < NW; x++) {
      const nx = (x / NW) * Math.PI * 2;
      // Smooth tileable multi-frequency cellular micro-skin relief
      const w1 = Math.sin(nx * 24.0 + Math.cos(ny * 18.0) * 0.8) * Math.cos(ny * 24.0);
      const w2 = Math.sin(nx * 52.0 - ny * 46.0) * 0.55;
      const w3 = Math.cos(nx * 88.0 + ny * 92.0) * 0.30;
      poreHeight[y * NW + x] = (w1 * 0.5 + w2 * 0.32 + w3 * 0.18);
    }
  }
  const normalMap = heightFieldToNormalTexture(poreHeight, NW, NH, 0.55, [3, 3]);

  // Clean uniform warm Latina body/neck/hand skin albedo (ZERO facial nostril/eye/freckle marks!)
  // Includes soft anatomical submental jaw shadow at top (y=0 -> v=1) so neck joins head naturally!
  const BW = 512;
  const BH = 512;
  const bodyCanvas = createCanvas(BW, BH);
  const bctx = bodyCanvas.getContext('2d');
  const bGrad = bctx.createLinearGradient(0, 0, 0, BH);
  bGrad.addColorStop(0.0, '#966144'); // gentle warm submental jaw shadow under chin
  bGrad.addColorStop(0.22, '#bd8462');
  bGrad.addColorStop(0.65, '#c68c68');
  bGrad.addColorStop(1.0, '#bd8360');
  bctx.fillStyle = bGrad;
  bctx.fillRect(0, 0, BW, BH);

  for (let i = 0; i < 1600; i++) {
    const x = rand() * BW;
    const y = rand() * BH;
    const r = 4 + rand() * 18;
    bctx.fillStyle = rand() > 0.48
      ? `rgba(176, 98, 66, ${(0.012 + rand() * 0.018).toFixed(4)})`
      : `rgba(218, 174, 134, ${(0.012 + rand() * 0.016).toFixed(4)})`;
    bctx.beginPath();
    bctx.arc(x, y, r, 0, Math.PI * 2);
    bctx.fill();
  }

  return {
    map: configureTexture(albedoCanvas, { colorSpace: THREE.SRGBColorSpace, wrap: THREE.ClampToEdgeWrapping }),
    bodyMap: configureTexture(bodyCanvas, { colorSpace: THREE.SRGBColorSpace, wrap: THREE.ClampToEdgeWrapping }),
    roughnessMap: configureTexture(roughCanvas, { colorSpace: THREE.NoColorSpace, wrap: THREE.ClampToEdgeWrapping }),
    normalMap,
  };
}

/**
 * Lip micro-crease normal & warm natural rose-terracotta albedo with soft skin-blended outer border.
 */
function buildLipTextures() {
  const W = 512;
  const H = 256;
  const rand = mulberry32(4211);

  const albedoCanvas = createCanvas(W, H);
  const ctx = albedoCanvas.getContext('2d');
  // Base matches surrounding olive-tan lip border so corners never look boxy
  ctx.fillStyle = '#b47c5d';
  ctx.fillRect(0, 0, W, H);

  // Soft anatomical almond lip mask gradient
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0.0, 'rgba(176, 118, 92, 0.0)');
  g.addColorStop(0.18, 'rgba(156, 86, 76, 0.88)');
  g.addColorStop(0.36, 'rgba(168, 94, 84, 0.96)');
  g.addColorStop(0.50, 'rgba(104, 48, 44, 0.98)'); // natural oral parting shadow
  g.addColorStop(0.68, 'rgba(174, 100, 88, 0.96)');
  g.addColorStop(0.86, 'rgba(154, 86, 76, 0.82)');
  g.addColorStop(1.0, 'rgba(176, 118, 92, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);

  // Feather mouth corners horizontally into natural skin tone
  const hFadeL = ctx.createLinearGradient(0, 0, W * 0.22, 0);
  hFadeL.addColorStop(0.0, 'rgba(182, 124, 94, 0.95)');
  hFadeL.addColorStop(1.0, 'rgba(182, 124, 94, 0.0)');
  ctx.fillStyle = hFadeL;
  ctx.fillRect(0, 0, W * 0.22, H);

  const hFadeR = ctx.createLinearGradient(W * 0.78, 0, W, 0);
  hFadeR.addColorStop(0.0, 'rgba(182, 124, 94, 0.0)');
  hFadeR.addColorStop(1.0, 'rgba(182, 124, 94, 0.95)');
  ctx.fillStyle = hFadeR;
  ctx.fillRect(W * 0.78, 0, W * 0.22, H);

  const heightData = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const ny = y / H;
    const centerEnvelope = Math.sin(ny * Math.PI);
    for (let x = 0; x < W; x++) {
      const nx = x / W;
      // Vertical micro-creases characteristic of natural lips
      const ridge =
        Math.sin(nx * 190.0 + Math.sin(ny * 12.0) * 1.4) * 0.5 +
        Math.sin(nx * 370.0 + ny * 9.0) * 0.25 +
        (rand() - 0.5) * 0.15;
      heightData[y * W + x] = ridge * centerEnvelope * 0.45;
    }
  }

  return {
    map: configureTexture(albedoCanvas, { colorSpace: THREE.SRGBColorSpace, wrap: THREE.ClampToEdgeWrapping }),
    normalMap: heightFieldToNormalTexture(heightData, W, H, 1.05),
  };
}

/**
 * Procedural sclera texture (subtle warm ivory with organic corner capillary redness).
 */
function buildScleraTexture() {
  const S = 512;
  const rand = mulberry32(8831);
  const canvas = createCanvas(S, S);
  const ctx = canvas.getContext('2d');

  // Warm natural ivory sclera (pure #ffffff looks uncanny/fake!)
  const rad = ctx.createRadialGradient(S * 0.5, S * 0.5, S * 0.08, S * 0.5, S * 0.5, S * 0.5);
  rad.addColorStop(0.0, '#f3ece4');
  rad.addColorStop(0.55, '#ece2d8');
  rad.addColorStop(0.85, '#dfc8be');
  rad.addColorStop(1.0, '#cfa89c');
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, S, S);

  // Subtle organic corner capillary venules around outer sclera periphery
  ctx.lineCap = 'round';
  for (let i = 0; i < 42; i++) {
    const angle = rand() * Math.PI * 2;
    const startR = S * (0.28 + rand() * 0.18);
    let px = S * 0.5 + Math.cos(angle) * startR;
    let py = S * 0.5 + Math.sin(angle) * startR;
    ctx.strokeStyle = `rgba(178, 72, 64, ${(0.08 + rand() * 0.12).toFixed(3)})`;
    ctx.lineWidth = 0.7 + rand() * 1.1;
    ctx.beginPath();
    ctx.moveTo(px, py);
    for (let s = 0; s < 5; s++) {
      const a2 = angle + (rand() - 0.5) * 1.1;
      px -= Math.cos(a2) * (6 + rand() * 9);
      py -= Math.sin(a2) * (6 + rand() * 9);
      ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  return configureTexture(canvas, { colorSpace: THREE.SRGBColorSpace, wrap: THREE.ClampToEdgeWrapping });
}

/**
 * High-res radial-fibrous dark brown Latina iris + limbal ring + deep black pupil.
 */
function buildIrisTexture() {
  const S = 512;
  const cx = S * 0.5;
  const cy = S * 0.5;
  const maxR = S * 0.48;
  const rand = mulberry32(9917);

  const canvas = createCanvas(S, S);
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#0c0705';
  ctx.fillRect(0, 0, S, S);

  // Deep rich espresso-brown Latina iris with dark charcoal limbal ring & warm amber stromal crypts
  const baseGrad = ctx.createRadialGradient(cx, cy, maxR * 0.24, cx, cy, maxR);
  baseGrad.addColorStop(0.0, '#040202');
  baseGrad.addColorStop(0.32, '#241108');
  baseGrad.addColorStop(0.52, '#43210e'); // rich warm espresso-chestnut collarette
  baseGrad.addColorStop(0.76, '#231007');
  baseGrad.addColorStop(0.88, '#0c0604'); // crisp dark limbal outer ring
  baseGrad.addColorStop(1.0, '#070403');
  ctx.fillStyle = baseGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, maxR, 0, Math.PI * 2);
  ctx.fill();

  // Radial iris stromal fibers (hundreds of layered fine amber, mahogany, and espresso filaments)
  for (let i = 0; i < 420; i++) {
    const a = (i / 420) * Math.PI * 2 + (rand() - 0.5) * 0.025;
    const r0 = maxR * (0.30 + rand() * 0.08);
    const r1 = maxR * (0.74 + rand() * 0.15);
    const bright = rand();
    if (bright > 0.76) {
      ctx.strokeStyle = `rgba(124, 70, 32, ${(0.20 + rand() * 0.22).toFixed(3)})`;
    } else if (bright > 0.35) {
      ctx.strokeStyle = `rgba(68, 34, 15, ${(0.24 + rand() * 0.25).toFixed(3)})`;
    } else {
      ctx.strokeStyle = `rgba(16, 7, 4, ${(0.35 + rand() * 0.32).toFixed(3)})`;
    }
    ctx.lineWidth = 0.8 + rand() * 1.8;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
    const midA = a + (rand() - 0.5) * 0.05;
    const midR = (r0 + r1) * 0.52;
    ctx.quadraticCurveTo(
      cx + Math.cos(midA) * midR,
      cy + Math.sin(midA) * midR,
      cx + Math.cos(a) * r1,
      cy + Math.sin(a) * r1
    );
    ctx.stroke();
  }

  // Subtle warm chestnut inner collarette ring
  ctx.strokeStyle = 'rgba(116, 66, 28, 0.26)';
  ctx.lineWidth = 4.0;
  ctx.beginPath();
  ctx.arc(cx, cy, maxR * 0.44, 0, Math.PI * 2);
  ctx.stroke();

  // Crisp deep jet-black pupil
  const pupilR = maxR * 0.34;
  const pupilGrad = ctx.createRadialGradient(cx, cy, pupilR * 0.82, cx, cy, pupilR * 1.06);
  pupilGrad.addColorStop(0.0, '#010101');
  pupilGrad.addColorStop(0.86, '#020202');
  pupilGrad.addColorStop(1.0, 'rgba(12, 6, 3, 0.0)');
  ctx.fillStyle = pupilGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, pupilR * 1.06, 0, Math.PI * 2);
  ctx.fill();

  return configureTexture(canvas, { colorSpace: THREE.SRGBColorSpace, wrap: THREE.ClampToEdgeWrapping });
}

/**
 * Rich deep espresso-brunette hair strand texture (#110906 -> #22130b) with subtle warm chestnut fibers
 * + strand-aligned bump/normal map. V runs from root (0) to tip (1).
 */
function buildHairTextures() {
  const W = 512;
  const H = 512;
  const rand = mulberry32(7733);

  const albedoCanvas = createCanvas(W, H);
  const ctx = albedoCanvas.getContext('2d');

  // Deep brunette roots -> rich dark espresso mid -> subtle warm chestnut tips (never pale/blonde!)
  const rootTipGrad = ctx.createLinearGradient(0, 0, 0, H);
  rootTipGrad.addColorStop(0.0, '#090504');
  rootTipGrad.addColorStop(0.28, '#130b07');
  rootTipGrad.addColorStop(0.72, '#1c100a');
  rootTipGrad.addColorStop(1.0, '#29170e');
  ctx.fillStyle = rootTipGrad;
  ctx.fillRect(0, 0, W, H);

  const heightData = new Float32Array(W * H);

  // Fine longitudinal hair fibers along V (canvas Y)
  for (let i = 0; i < 420; i++) {
    const x = rand() * W;
    const width = 0.8 + rand() * 2.2;
    const tone = rand();
    if (tone > 0.85) {
      ctx.strokeStyle = `rgba(68, 38, 22, ${(0.18 + rand() * 0.18).toFixed(3)})`; // subtle chestnut highlight
    } else if (tone > 0.45) {
      ctx.strokeStyle = `rgba(34, 19, 12, ${(0.22 + rand() * 0.22).toFixed(3)})`;
    } else {
      ctx.strokeStyle = `rgba(8, 4, 3, ${(0.35 + rand() * 0.30).toFixed(3)})`;
    }
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    const waveAmp = (rand() - 0.5) * 4.0;
    ctx.bezierCurveTo(x + waveAmp, H * 0.33, x - waveAmp, H * 0.66, x, H);
    ctx.stroke();
  }

  for (let y = 0; y < H; y++) {
    const ny = y / H;
    for (let x = 0; x < W; x++) {
      const nx = x / W;
      const strand =
        Math.sin(nx * 240.0 + Math.sin(ny * 8.0) * 1.2) * 0.55 +
        Math.sin(nx * 520.0 + ny * 4.0) * 0.30 +
        Math.sin(nx * 96.0) * 0.25;
      heightData[y * W + x] = strand;
    }
  }

  return {
    map: configureTexture(albedoCanvas, { colorSpace: THREE.SRGBColorSpace, repeat: [1, 1] }),
    normalMap: heightFieldToNormalTexture(heightData, W, H, 1.45),
  };
}

/**
 * Pebbled dark charcoal-burgundy biker leather jacket textures (1024x1024).
 */
function buildLeatherTextures(baseHex = '#23161a', accentHex = '#381e25', repeat = [3, 3], seed = 2026) {
  const S = 512;
  const rand = mulberry32(seed);

  const albedoCanvas = createCanvas(S, S);
  const ctx = albedoCanvas.getContext('2d');
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, S, S);

  // Subtle oxblood/charcoal distressed wear patches
  for (let i = 0; i < 240; i++) {
    const x = rand() * S;
    const y = rand() * S;
    const r = 10 + rand() * 38;
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, accentHex);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.globalAlpha = 0.08 + rand() * 0.12;
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1.0;

  // Voronoi-like organic pebbled leather grain heightfield + roughness variation
  const cells = 34;
  const ptsX = new Float32Array(cells * cells);
  const ptsY = new Float32Array(cells * cells);
  for (let cy = 0; cy < cells; cy++) {
    for (let cx = 0; cx < cells; cx++) {
      ptsX[cy * cells + cx] = cx + 0.15 + rand() * 0.7;
      ptsY[cy * cells + cx] = cy + 0.15 + rand() * 0.7;
    }
  }

  const heightData = new Float32Array(S * S);
  const roughCanvas = createCanvas(S, S);
  const rctx = roughCanvas.getContext('2d');
  const rImg = rctx.createImageData(S, S);

  for (let y = 0; y < S; y++) {
    const gy = (y / S) * cells;
    const iy = Math.floor(gy);
    for (let x = 0; x < S; x++) {
      const gx = (x / S) * cells;
      const ix = Math.floor(gx);
      let d1 = 99;
      let d2 = 99;
      for (let oy = -1; oy <= 1; oy++) {
        const ny = (iy + oy + cells) % cells;
        for (let ox = -1; ox <= 1; ox++) {
          const nx = (ix + ox + cells) % cells;
          let dx = ptsX[ny * cells + nx] - (gx - (ix + ox) + nx);
          let dy = ptsY[ny * cells + nx] - (gy - (iy + oy) + ny);
          // Simpler direct toroidal delta
          dx = (ptsX[ny * cells + nx] - gx);
          if (dx > cells * 0.5) dx -= cells;
          if (dx < -cells * 0.5) dx += cells;
          dy = (ptsY[ny * cells + nx] - gy);
          if (dy > cells * 0.5) dy -= cells;
          if (dy < -cells * 0.5) dy += cells;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < d1) {
            d2 = d1;
            d1 = dist;
          } else if (dist < d2) {
            d2 = dist;
          }
        }
      }
      const crease = Math.min(1.0, (d2 - d1) * 2.4);
      const pebble = Math.sqrt(crease) * 0.75 + Math.sin(x * 0.08 + y * 0.05) * 0.08;
      heightData[y * S + x] = pebble;

      // Creases slightly rougher, pebble crowns satin
      const rVal = Math.round((0.40 + (1.0 - crease) * 0.24) * 255);
      const idx = (y * S + x) * 4;
      rImg.data[idx] = rVal;
      rImg.data[idx + 1] = rVal;
      rImg.data[idx + 2] = rVal;
      rImg.data[idx + 3] = 255;
    }
  }
  rctx.putImageData(rImg, 0, 0);

  return {
    map: configureTexture(albedoCanvas, { colorSpace: THREE.SRGBColorSpace, repeat }),
    normalMap: heightFieldToNormalTexture(heightData, S, S, 1.9, repeat),
    roughnessMap: configureTexture(roughCanvas, { colorSpace: THREE.NoColorSpace, repeat }),
  };
}

/**
 * Off-white ribbed athletic tank top (vertical rib knit weave normal + subtle ivory albedo).
 */
function buildRibbedTankTextures() {
  const S = 512;
  const rand = mulberry32(5501);

  const albedoCanvas = createCanvas(S, S);
  const ctx = albedoCanvas.getContext('2d');
  // Warm off-white oat cotton (calibrated cleanly below Vice City bloom threshold!)
  ctx.fillStyle = '#c8bfb2';
  ctx.fillRect(0, 0, S, S);

  const heightData = new Float32Array(S * S);
  const ribs = 44;

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const ribPhase = (x / S) * ribs * Math.PI * 2;
      const rib = Math.cos(ribPhase) * 0.5 + 0.5;
      const knit = Math.sin((y / S) * 180 * Math.PI * 2 + (x % 2) * 1.5) * 0.14;
      heightData[y * S + x] = rib * 0.85 + knit;
    }
  }

  // Subtle vertical rib shading in albedo (muted warm cream so it never blooms!)
  for (let x = 0; x < S; x++) {
    const rib = Math.cos((x / S) * ribs * Math.PI * 2) * 0.5 + 0.5;
    const shade = Math.round(180 + rib * 22);
    ctx.fillStyle = `rgb(${shade}, ${shade - 4}, ${shade - 10})`;
    ctx.fillRect(x, 0, 1, S);
  }
  for (let i = 0; i < 3000; i++) {
    ctx.fillStyle = rand() > 0.5 ? 'rgba(255,250,244,0.08)' : 'rgba(130,120,110,0.08)';
    ctx.fillRect(rand() * S, rand() * S, 2, 2);
  }

  return {
    map: configureTexture(albedoCanvas, { colorSpace: THREE.SRGBColorSpace, repeat: [2.5, 2.0] }),
    normalMap: heightFieldToNormalTexture(heightData, S, S, 2.4, [2.5, 2.0]),
  };
}

/**
 * Authentic 45-degree diagonal indigo denim twill micro-weave + smooth soft vertical thigh/knee fade.
 * Zero orthogonal plaid/checkered grid artifacts!
 */
function buildDenimTextures() {
  const S = 512;
  const rand = mulberry32(31415);

  const albedoCanvas = createCanvas(S, S);
  const ctx = albedoCanvas.getContext('2d');
  ctx.fillStyle = '#223652';
  ctx.fillRect(0, 0, S, S);

  const heightData = new Float32Array(S * S);
  const img = ctx.getImageData(0, 0, S, S);
  const d = img.data;

  // Per-row & per-column soft random yarn variation (non-periodic so NO grid/plaid bands ever form!)
  const diagNoise = new Float32Array(S);
  for (let i = 0; i < S; i++) {
    diagNoise[i] = (rand() - 0.5) * 6.0;
  }

  for (let y = 0; y < S; y++) {
    const vf = y / S;
    // Soft vertical indigo wash fade (gently brighter mid-thigh/knee, deeper raw indigo at waist/cuff)
    const verticalFade = Math.sin(vf * Math.PI) * 14.0;
    for (let x = 0; x < S; x++) {
      // Fine 45-degree 3x1 diagonal twill ridge
      const diagIdx = (x + y) & 3;
      const twill = diagIdx === 0 ? 1.0 : diagIdx === 1 ? 0.55 : 0.18;
      const fineGrain = (rand() - 0.5) * 7.0;
      const dSlub = diagNoise[(x + y) % S];

      heightData[y * S + x] = twill * 0.78 + fineGrain * 0.03;

      const idx = (y * S + x) * 4;
      const weftWhite = diagIdx === 0 ? 11 : 0;
      const lift = verticalFade + dSlub * 0.45 + fineGrain;
      d[idx] = Math.max(16, Math.min(255, Math.round(31 + weftWhite + lift * 0.65)));
      d[idx + 1] = Math.max(24, Math.min(255, Math.round(50 + weftWhite + lift * 0.85)));
      d[idx + 2] = Math.max(40, Math.min(255, Math.round(78 + weftWhite + lift * 1.10)));
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  // Ultra-soft subtle vertical denim fade sheen (zero horizontal/vertical plaid stripes)
  const softGrad = ctx.createRadialGradient(S * 0.5, S * 0.48, S * 0.06, S * 0.5, S * 0.48, S * 0.48);
  softGrad.addColorStop(0.0, 'rgba(92, 122, 162, 0.14)');
  softGrad.addColorStop(1.0, 'rgba(18, 28, 44, 0.10)');
  ctx.fillStyle = softGrad;
  ctx.fillRect(0, 0, S, S);

  return {
    map: configureTexture(albedoCanvas, { colorSpace: THREE.SRGBColorSpace, repeat: [2.2, 1.8] }),
    normalMap: heightFieldToNormalTexture(heightData, S, S, 1.15, [5.0, 5.0]),
  };
}

/**
 * Vice City illuminated smartphone UI screen (Leonida mini-map, sunset neon theme,
 * incoming message from Jason).
 */
function buildPhoneScreenTexture() {
  const W = 256;
  const H = 512;
  const canvas = createCanvas(W, H);
  const ctx = canvas.getContext('2d');

  // Deep Vice City twilight wallpaper gradient
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0.0, '#071428');
  bg.addColorStop(0.45, '#0c2c4a');
  bg.addColorStop(0.75, '#1d3c64');
  bg.addColorStop(1.0, '#2a183b');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Glowing cyan/magenta horizon stripe
  const glow = ctx.createRadialGradient(W * 0.5, H * 0.58, 8, W * 0.5, H * 0.58, W * 0.65);
  glow.addColorStop(0, 'rgba(0, 240, 255, 0.55)');
  glow.addColorStop(0.55, 'rgba(255, 58, 152, 0.28)');
  glow.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, W, H);

  // Status bar
  ctx.fillStyle = '#9cf6ff';
  ctx.font = 'bold 16px sans-serif';
  ctx.fillText('19:42', 18, 28);
  ctx.fillText('5G  94%', 174, 28);

  // Large clock lock-screen styling
  ctx.fillStyle = '#e8fbff';
  ctx.font = 'bold 62px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('19:42', W * 0.5, 118);
  ctx.fillStyle = '#6cf2ff';
  ctx.font = '600 15px sans-serif';
  ctx.fillText('OCEAN DRIVE • VICE CITY', W * 0.5, 144);

  // Leonida GPS Mini-Map card
  ctx.fillStyle = 'rgba(8, 22, 38, 0.78)';
  ctx.strokeStyle = 'rgba(0, 240, 255, 0.75)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(18, 174, W - 36, 148, 14);
  ctx.fill();
  ctx.stroke();

  // Map grid streets & coastline
  ctx.strokeStyle = 'rgba(0, 232, 255, 0.42)';
  ctx.lineWidth = 2;
  for (let i = 0; i < 5; i++) {
    ctx.beginPath();
    ctx.moveTo(28 + i * 44, 184);
    ctx.lineTo(44 + i * 40, 312);
    ctx.stroke();
  }
  for (let j = 0; j < 4; j++) {
    ctx.beginPath();
    ctx.moveTo(26, 200 + j * 32);
    ctx.lineTo(W - 26, 196 + j * 32);
    ctx.stroke();
  }
  // Route line in hot magenta
  ctx.strokeStyle = '#ff3b9a';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(64, 298);
  ctx.lineTo(118, 260);
  ctx.lineTo(176, 212);
  ctx.stroke();
  // Active GPS pin
  ctx.fillStyle = '#00f6ff';
  ctx.beginPath();
  ctx.arc(176, 212, 7, 0, Math.PI * 2);
  ctx.fill();

  // Notification card
  ctx.fillStyle = 'rgba(18, 28, 48, 0.88)';
  ctx.strokeStyle = 'rgba(255, 92, 168, 0.75)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(18, 344, W - 36, 86, 14);
  ctx.fill();
  ctx.stroke();

  ctx.textAlign = 'left';
  ctx.fillStyle = '#ff72b6';
  ctx.font = 'bold 15px sans-serif';
  ctx.fillText('JASON • NOW', 32, 370);
  ctx.fillStyle = '#eaf8ff';
  ctx.font = '14px sans-serif';
  ctx.fillText('Pulled up by Ocean View.', 32, 394);
  ctx.fillText('Engine running. Ready?', 32, 414);

  // Bottom quick action dock icons
  const dockColors = ['#00e5ff', '#ff3b9a', '#ffb84d', '#58ff9a'];
  for (let i = 0; i < 4; i++) {
    ctx.fillStyle = dockColors[i];
    ctx.beginPath();
    ctx.arc(46 + i * 54, 468, 16, 0, Math.PI * 2);
    ctx.fill();
  }

  return configureTexture(canvas, { colorSpace: THREE.SRGBColorSpace, wrap: THREE.ClampToEdgeWrapping });
}

/**
 * Custom GLSL Subsurface Scattering (SSS) & Procedural Micro-Pore Skin Shader injection.
 * Verified strictly against installed Three.js 0.187.0 meshphysical & lights_physical_pars_fragment chunks.
 */
function attachSkinSSSShader(material, sharedUniforms, cacheKey, { poreScale = 1.0, wrapBoost = 0.0 } = {}) {
  material.customProgramCacheKey = () => cacheKey;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uSssIntensity = sharedUniforms.uSssIntensity;
    shader.uniforms.uSssWrap = sharedUniforms.uSssWrap;
    shader.uniforms.uSssDebug = sharedUniforms.uSssDebug;
    shader.uniforms.uPoreStrength = sharedUniforms.uPoreStrength;
    shader.uniforms.uSssColor = sharedUniforms.uSssColor;
    shader.uniforms.uPoreLocalScale = { value: poreScale };
    shader.uniforms.uWrapExtra = { value: wrapBoost };

    // Vertex injection: pass per-vertex dermal aThickness and object-space position for seam-free pores
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
attribute float aThickness;
varying float vThickness;
varying vec3 vSssLocalPos;
`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vThickness = aThickness;
vSssLocalPos = position;
`
      );

    // Fragment injection: procedural 3D micro-pore normal perturbation + wrapped Lambertian & dermal back-scatter SSS
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform float uSssIntensity;
uniform float uSssWrap;
uniform float uSssDebug;
uniform float uPoreStrength;
uniform vec3 uSssColor;
uniform float uPoreLocalScale;
uniform float uWrapExtra;

varying float vThickness;
varying vec3 vSssLocalPos;

vec3 gSssDebugAccum;

float sssHash31( vec3 p ) {
  p = fract( p * 0.1031 );
  p += dot( p, p.yzx + 33.33 );
  return fract( ( p.x + p.y ) * p.z );
}

float sssValueNoise( vec3 p ) {
  vec3 i = floor( p );
  vec3 f = fract( p );
  f = f * f * ( 3.0 - 2.0 * f );
  float n000 = sssHash31( i + vec3( 0.0, 0.0, 0.0 ) );
  float n100 = sssHash31( i + vec3( 1.0, 0.0, 0.0 ) );
  float n010 = sssHash31( i + vec3( 0.0, 1.0, 0.0 ) );
  float n110 = sssHash31( i + vec3( 1.0, 1.0, 0.0 ) );
  float n001 = sssHash31( i + vec3( 0.0, 0.0, 1.0 ) );
  float n101 = sssHash31( i + vec3( 1.0, 0.0, 1.0 ) );
  float n011 = sssHash31( i + vec3( 0.0, 1.0, 1.0 ) );
  float n111 = sssHash31( i + vec3( 1.0, 1.0, 1.0 ) );
  float nx00 = mix( n000, n100, f.x );
  float nx10 = mix( n010, n110, f.x );
  float nx01 = mix( n001, n101, f.x );
  float nx11 = mix( n011, n111, f.x );
  float nxy0 = mix( nx00, nx10, f.y );
  float nxy1 = mix( nx01, nx11, f.y );
  return mix( nxy0, nxy1, f.z );
}

float sssPoreHeight( vec3 p ) {
  float n1 = sssValueNoise( p * 230.0 );
  float n2 = sssValueNoise( p * 520.0 + vec3( 17.3, 9.1, 4.7 ) );
  return ( n1 * 0.65 + n2 * 0.35 );
}
`
      )
      .replace(
        '#include <lights_physical_pars_fragment>',
        `#include <lights_physical_pars_fragment>

void RE_Direct_SkinSSS(
  const in IncidentLight directLight,
  const in vec3 geometryPosition,
  const in vec3 geometryNormal,
  const in vec3 geometryViewDir,
  const in vec3 geometryClearcoatNormal,
  const in PhysicalMaterial material,
  inout ReflectedLight reflectedLight
) {
  RE_Direct_Physical(
    directLight,
    geometryPosition,
    geometryNormal,
    geometryViewDir,
    geometryClearcoatNormal,
    material,
    reflectedLight
  );

  float rawDotNL = dot( geometryNormal, directLight.direction );
  float stdDotNL = saturate( rawDotNL );
  float wrapParam = uSssWrap + uWrapExtra;
  float wrapDotNL = saturate( ( rawDotNL + wrapParam ) / ( 1.0 + wrapParam ) );
  float wrapDelta = max( 0.0, wrapDotNL - stdDotNL );

  // Pre-integrated dermal terminator hemoglobin warmth band
  float terminatorBand = exp( -pow( ( rawDotNL + 0.09 ) * 2.4, 2.0 ) );
  float thick = clamp( vThickness, 0.14, 1.0 );

  vec3 sssTint = mix( vec3( 1.0 ), uSssColor, 0.74 );
  vec3 wrapScatter = directLight.color * material.diffuseContribution * RECIPROCAL_PI
    * ( wrapDelta * 0.90 + terminatorBand * 0.15 )
    * sssTint * ( 0.42 + 0.58 * thick ) * uSssIntensity;

  // View-dependent dermal back-scatter translucency (ears, nostrils, lips, fingers)
  vec3 backDir = normalize( directLight.direction + geometryNormal * 0.36 );
  float backLobe = pow( saturate( dot( geometryViewDir, -backDir ) ), 2.8 );
  float rimFresnel = pow( 1.0 - saturate( dot( geometryNormal, geometryViewDir ) ), 2.6 );
  vec3 backScatter = directLight.color * uSssColor
    * ( backLobe * 0.72 + rimFresnel * saturate( -rawDotNL + 0.48 ) * 0.25 )
    * thick * uSssIntensity;

  reflectedLight.directDiffuse += wrapScatter + backScatter;
  gSssDebugAccum += ( wrapScatter * 2.8 + backScatter * 3.6 );
}

#undef RE_Direct
#define RE_Direct RE_Direct_SkinSSS
`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
{
  // Silky artifact-free procedural 3D micro-pore roughness & micro-cavity variation
  // (replaces raw dFdx/dFdy screen-space normal perturbation that caused 2x2 quad static!)
  float poreAmp = uPoreStrength * uPoreLocalScale;
  if ( poreAmp > 0.0001 ) {
    float poreMicro = sssPoreHeight( vSssLocalPos ) - 0.5;
    roughnessFactor = clamp( roughnessFactor + poreMicro * poreAmp * 1.15, 0.28, 0.78 );
    diffuseColor.rgb *= ( 1.0 + poreMicro * poreAmp * 0.42 );
  }
}
`
      )
      .replace(
        '#include <lights_fragment_begin>',
        `gSssDebugAccum = vec3( 0.0 );
#include <lights_fragment_begin>`
      )
      .replace(
        '#include <opaque_fragment>',
        `if ( uSssDebug > 0.5 ) {
  float thickVis = clamp( vThickness, 0.0, 1.0 );
  float viewRim = pow( 1.0 - saturate( dot( normal, normalize( vViewPosition ) ) ), 2.2 );
  float scatterMag = clamp( length( gSssDebugAccum ) * 1.15, 0.0, 1.8 );
  vec3 deepBase = vec3( 0.07, 0.09, 0.16 ) + vec3( 0.14, 0.06, 0.12 ) * thickVis;
  vec3 midRed = vec3( 0.92, 0.18, 0.06 );
  vec3 hotAmber = vec3( 1.0, 0.62, 0.14 );
  vec3 dermalGlow = mix( midRed, hotAmber, saturate( scatterMag * 0.65 ) ) * ( scatterMag * 0.85 + thickVis * viewRim * 0.95 );
  vec3 thinMap = vec3( 0.85, 0.14, 0.08 ) * pow( thickVis, 2.0 ) * 0.42;
  outgoingLight = deepBase + dermalGlow + thinMap;
}
#include <opaque_fragment>`
      );
  };
}

/**
 * Custom Kajiya-Kay Dual-Lobe Anisotropic Hair Shader via onBeforeCompile (Three.js 0.187.0).
 * Produces realistic silk-like primary + warm chestnut secondary hair bands without metallic/plastic sheen.
 */
function attachHairAnisotropicShader(material) {
  material.customProgramCacheKey = () => 'lucia-hair-kajiya-v1';
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
attribute vec3 aHairTangent;
varying vec3 vHairTangentView;
varying vec2 vHairStrandUv;
`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vHairTangentView = normalize( normalMatrix * aHairTangent );
vHairStrandUv = uv;
`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vHairTangentView;
varying vec2 vHairStrandUv;
`
      )
      .replace(
        '#include <lights_physical_pars_fragment>',
        `#include <lights_physical_pars_fragment>

void RE_Direct_HairAniso(
  const in IncidentLight directLight,
  const in vec3 geometryPosition,
  const in vec3 geometryNormal,
  const in vec3 geometryViewDir,
  const in vec3 geometryClearcoatNormal,
  const in PhysicalMaterial material,
  inout ReflectedLight reflectedLight
) {
  vec3 N = normalize( geometryNormal );
  vec3 rawT = vHairTangentView - N * dot( vHairTangentView, N );
  float tLen = length( rawT );
  vec3 T = ( tLen > 1e-4 ) ? ( rawT / tLen ) : normalize( cross( N, vec3( 1.0, 0.0, 0.0 ) ) );

  // Subtle high-frequency strand shift variation along hair width (u)
  float strandShift = sin( vHairStrandUv.x * 48.0 + sin( vHairStrandUv.y * 10.0 ) * 1.4 ) * 0.045;

  vec3 H = normalize( directLight.direction + geometryViewDir );

  // Primary cuticle lobe (tight controlled neutral sheen shifted toward root, physically energy-scaled)
  vec3 T1 = normalize( T + N * ( -0.05 + strandShift ) );
  float dotTH1 = dot( T1, H );
  float sinTH1 = sqrt( max( 0.0, 1.0 - dotTH1 * dotTH1 ) );
  float atten1 = smoothstep( -1.0, 0.0, dotTH1 );
  float spec1 = atten1 * pow( sinTH1, 108.0 ) * 0.14 * RECIPROCAL_PI;

  // Secondary internal-scatter lobe (refined warm chestnut brunette band, never blonde or neon cyan)
  vec3 T2 = normalize( T + N * ( 0.12 + strandShift * 1.3 ) );
  float dotTH2 = dot( T2, H );
  float sinTH2 = sqrt( max( 0.0, 1.0 - dotTH2 * dotTH2 ) );
  float atten2 = smoothstep( -1.0, 0.0, dotTH2 );
  float spec2 = atten2 * pow( sinTH2, 42.0 ) * 0.16 * RECIPROCAL_PI;

  float rawDotNL = dot( N, directLight.direction );
  float wrapDotNL = saturate( ( rawDotNL + 0.22 ) / 1.22 );
  float specMask = saturate( rawDotNL + 0.12 );

  // Clamp and softly desaturate incoming specular light so vivid neon rim lights give a tasteful edge glint
  // without turning dark espresso-brown hair blonde or glowing neon cyan
  float luma = dot( directLight.color, vec3( 0.299, 0.587, 0.114 ) );
  vec3 clampedSpecLight = min( mix( vec3( luma ), directLight.color, 0.32 ), vec3( 1.85 ) );

  reflectedLight.directDiffuse += directLight.color * wrapDotNL * BRDF_Lambert( material.diffuseContribution );
  reflectedLight.directSpecular += clampedSpecLight * specMask * (
    vec3( 0.58, 0.48, 0.40 ) * spec1 +
    vec3( 0.44, 0.23, 0.12 ) * spec2
  );
}

#undef RE_Direct
#define RE_Direct RE_Direct_HairAniso
`
      );
  };
}

/**
 * Create all hyper-realistic PBR + custom GLSL materials for Lucia Caminos.
 */
export function createLuciaMaterials() {
  const skinTex = buildSkinTextures();
  const lipTex = buildLipTextures();
  const scleraTex = buildScleraTexture();
  const irisTex = buildIrisTexture();
  const hairTex = buildHairTextures();
  const jacketTex = buildLeatherTextures('#22161b', '#3e1e28', [3.0, 3.0], 2026);
  const bootTex = buildLeatherTextures('#1a191d', '#2b2830', [2.2, 2.2], 7171);
  const beltTex = buildLeatherTextures('#1b1412', '#32221b', [2.0, 1.0], 8181);
  const tankTex = buildRibbedTankTextures();
  const denimTex = buildDenimTextures();
  const phoneScreenTex = buildPhoneScreenTexture();

  const sharedSssUniforms = {
    uSssIntensity: { value: 0.78 },
    uSssWrap: { value: 0.35 },
    uSssDebug: { value: 0.0 },
    uPoreStrength: { value: 0.045 },
    uSssColor: { value: new THREE.Color(1.0, 0.24, 0.08) },
  };

  // 1. Face Skin — Silky controlled non-plastic Latina olive-tan + smooth tangent micro-pore normalMap + GLSL SSS
  const skin = new THREE.MeshPhysicalMaterial({
    map: skinTex.map,
    normalMap: skinTex.normalMap,
    normalScale: new THREE.Vector2(0.11, 0.11),
    roughnessMap: skinTex.roughnessMap,
    roughness: 1.0, // Driven by roughnessMap (~0.40 T-zone to 0.54 cheeks/body)
    metalness: 0.0,
    specularIntensity: 0.38,
    ior: 1.40,
    clearcoat: 0.08,
    clearcoatRoughness: 0.34,
    sheen: 0.12,
    sheenRoughness: 0.74,
    sheenColor: new THREE.Color(0xdba88c),
    envMapIntensity: 0.64,
  });
  attachSkinSSSShader(skin, sharedSssUniforms, 'lucia-skin-sss-v2', { poreScale: 1.0, wrapBoost: 0.0 });

  // 1b. Body / Neck / Hands Skin — Clean uniform olive-tan SSS skin (ZERO stray facial dots on throat!)
  const bodySkin = new THREE.MeshPhysicalMaterial({
    map: skinTex.bodyMap,
    normalMap: skinTex.normalMap,
    normalScale: new THREE.Vector2(0.10, 0.10),
    roughness: 0.52,
    metalness: 0.0,
    specularIntensity: 0.34,
    ior: 1.40,
    clearcoat: 0.06,
    clearcoatRoughness: 0.38,
    sheen: 0.12,
    sheenRoughness: 0.76,
    sheenColor: new THREE.Color(0xdba88c),
    envMapIntensity: 0.58,
  });
  attachSkinSSSShader(bodySkin, sharedSssUniforms, 'lucia-skin-sss-v2', { poreScale: 0.9, wrapBoost: 0.0 });

  // 1c. Warm Velvety Orbital Eyelid Skin — ZERO clearcoat & low specular (eliminates cool cyan lower-lid rim!)
  const eyelidSkin = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#b2775a'),
    normalMap: skinTex.normalMap,
    normalScale: new THREE.Vector2(0.06, 0.06),
    roughness: 0.74,
    metalness: 0.0,
    specularIntensity: 0.12,
    ior: 1.38,
    clearcoat: 0.0,
    sheen: 0.08,
    sheenRoughness: 0.85,
    sheenColor: new THREE.Color(0xc8886c),
    envMapIntensity: 0.22,
  });
  attachSkinSSSShader(eyelidSkin, sharedSssUniforms, 'lucia-eyelid-sss-v2', { poreScale: 0.4, wrapBoost: 0.04 });

  // 2. Lips — Warm satin rose-terracotta with lip crease normal map & extra SSS translucency
  const lips = new THREE.MeshPhysicalMaterial({
    map: lipTex.map,
    normalMap: lipTex.normalMap,
    normalScale: new THREE.Vector2(0.42, 0.42),
    roughness: 0.36,
    metalness: 0.0,
    specularIntensity: 0.50,
    ior: 1.42,
    clearcoat: 0.18,
    clearcoatRoughness: 0.28,
    envMapIntensity: 0.75,
  });
  attachSkinSSSShader(lips, sharedSssUniforms, 'lucia-lips-sss-v2', { poreScale: 0.20, wrapBoost: 0.10 });

  // 3. Hair — Rich deep espresso-brunette with subtle warm chestnut Kajiya-Kay dual-lobe specular
  const hair = new THREE.MeshPhysicalMaterial({
    map: hairTex.map,
    normalMap: hairTex.normalMap,
    normalScale: new THREE.Vector2(0.58, 0.58),
    color: new THREE.Color('#8e7a70'),
    roughness: 0.66,
    metalness: 0.0,
    specularIntensity: 0.14,
    side: THREE.DoubleSide,
    envMapIntensity: 0.22,
  });
  attachHairAnisotropicShader(hair);

  // 4. Cropped Biker/Bomber Leather Jacket
  const jacket = new THREE.MeshPhysicalMaterial({
    map: jacketTex.map,
    normalMap: jacketTex.normalMap,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughnessMap: jacketTex.roughnessMap,
    roughness: 1.0,
    metalness: 0.04,
    clearcoat: 0.10,
    clearcoatRoughness: 0.48,
    sheen: 0.18,
    sheenRoughness: 0.65,
    sheenColor: new THREE.Color('#5a2c38'),
    side: THREE.DoubleSide,
    envMapIntensity: 0.85,
  });

  // 5. Ribbed Off-White Tank Top (matte oat-cream cotton with crisp vertical rib normals, zero bloom blow-out)
  const tankTop = new THREE.MeshPhysicalMaterial({
    map: tankTex.map,
    normalMap: tankTex.normalMap,
    normalScale: new THREE.Vector2(1.15, 1.15),
    color: new THREE.Color('#d2c9bd'),
    roughness: 0.90,
    metalness: 0.0,
    sheen: 0.18,
    sheenRoughness: 0.82,
    sheenColor: new THREE.Color('#ddd4c8'),
    envMapIntensity: 0.32,
  });

  // 6. High-Waisted Distressed Indigo Denim Jeans
  const denim = new THREE.MeshPhysicalMaterial({
    map: denimTex.map,
    normalMap: denimTex.normalMap,
    normalScale: new THREE.Vector2(1.05, 1.05),
    roughness: 0.88,
    metalness: 0.0,
    sheen: 0.20,
    sheenRoughness: 0.82,
    sheenColor: new THREE.Color('#6a82a6'),
    envMapIntensity: 0.40,
  });

  // 7. Street Combat Boots
  const boots = new THREE.MeshPhysicalMaterial({
    map: bootTex.map,
    normalMap: bootTex.normalMap,
    normalScale: new THREE.Vector2(0.80, 0.80),
    roughnessMap: bootTex.roughnessMap,
    roughness: 0.92,
    metalness: 0.05,
    envMapIntensity: 0.75,
  });

  // 8. Brushed 18k Gold (hoop earrings, layered chain necklace, watch accents)
  const gold = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8be62'),
    metalness: 1.0,
    roughness: 0.14,
    clearcoat: 0.15,
    clearcoatRoughness: 0.12,
    envMapIntensity: 1.45,
  });

  // Brushed Gunmetal / Silver hardware (jacket zippers, belt buckle, watch bezel)
  const hardware = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#aeb3bc'),
    metalness: 0.92,
    roughness: 0.26,
    envMapIntensity: 1.2,
  });

  // Belt dark leather
  const beltLeather = new THREE.MeshStandardMaterial({
    map: beltTex.map,
    normalMap: beltTex.normalMap,
    normalScale: new THREE.Vector2(0.7, 0.7),
    roughness: 0.56,
    metalness: 0.04,
  });

  // Boot rugged rubber sole
  const bootSole = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#131316'),
    roughness: 0.84,
    metalness: 0.02,
  });

  // 9. Multi-Layer Eyes: Warm Sclera, Deep Espresso-Brown Iris, and Specular-Only Domed Cornea (zero milky haze!)
  const sclera = new THREE.MeshPhysicalMaterial({
    map: scleraTex,
    roughness: 0.22,
    metalness: 0.0,
    clearcoat: 0.22,
    clearcoatRoughness: 0.10,
    envMapIntensity: 0.45,
  });

  const iris = new THREE.MeshPhysicalMaterial({
    map: irisTex,
    roughness: 0.28,
    metalness: 0.0,
    specularIntensity: 0.18,
    clearcoat: 0.0,
    envMapIntensity: 0.28,
  });

  const cornea = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#000000'),
    transparent: true,
    opacity: 0.04,
    depthWrite: false,
    roughness: 0.015,
    metalness: 0.0,
    ior: 1.44,
    specularIntensity: 1.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.015,
    envMapIntensity: 0.88,
  });

  // 10. Smartphone Screen & Body
  const phoneScreen = new THREE.MeshStandardMaterial({
    map: phoneScreenTex,
    emissive: new THREE.Color('#66ecff'),
    emissiveMap: phoneScreenTex,
    emissiveIntensity: 1.25,
    roughness: 0.12,
    metalness: 0.05,
  });

  const phoneBody = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#191b22'),
    metalness: 0.82,
    roughness: 0.24,
  });

  // 11. Leonida GPS Ankle Monitor & Pulsing LED
  const ankleMonitor = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#1c1e24'),
    roughness: 0.58,
    metalness: 0.14,
  });

  const ankleLed = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#ff341a'),
    emissive: new THREE.Color('#ff2b12'),
    emissiveIntensity: 2.4,
    roughness: 0.15,
    metalness: 0.0,
  });

  // Diagnostic / View-Mode Override Materials
  const clayMaterial = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#cfc7be'),
    roughness: 0.68,
    metalness: 0.0,
    envMapIntensity: 0.55,
  });

  const wireframeMaterial = new THREE.MeshBasicMaterial({
    color: new THREE.Color('#00e5ff'),
    wireframe: true,
    transparent: true,
    opacity: 0.85,
  });

  const wireframeBaseMaterial = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#121620'),
    roughness: 0.9,
    metalness: 0.0,
    polygonOffset: true,
    polygonOffsetFactor: 1.5,
    polygonOffsetUnits: 1.5,
  });

  const sssMutedMaterial = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#3c4048'),
    roughness: 0.86,
    metalness: 0.0,
    envMapIntensity: 0.35,
  });

  return {
    skin,
    lips,
    hair,
    jacket,
    tankTop,
    denim,
    boots,
    gold,
    cornea,
    iris,
    sclera,
    phoneScreen,
    ankleMonitor,
    ankleLed,
    // Auxiliary materials used by geometry modules & view mode switcher
    bodySkin,
    eyelidSkin,
    hardware,
    beltLeather,
    bootSole,
    phoneBody,
    clayMaterial,
    wireframeMaterial,
    wireframeBaseMaterial,
    sssMutedMaterial,
    sssUniforms: sharedSssUniforms,
  };
}
