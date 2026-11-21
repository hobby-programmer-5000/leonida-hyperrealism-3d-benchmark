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

export function createAsphaltTextures() {
  const size = 1024;
  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const ctx = colorCanvas.getContext('2d');

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bctx = bumpCanvas.getContext('2d');

  // Deep warm-tinted wet charcoal asphalt base
  ctx.fillStyle = '#24252c';
  ctx.fillRect(0, 0, size, size);

  bctx.fillStyle = '#7f7f7f';
  bctx.fillRect(0, 0, size, size);

  const rand = mulberry32(3051986);

  // Broad subtle aggregate patches & tire wear tracks
  for (let i = 0; i < 420; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 18 + rand() * 75;
    const lum = Math.floor(26 + rand() * 24);
    ctx.fillStyle = `rgba(${lum}, ${lum + 1}, ${lum + 6}, 0.14)`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();

    const bl = Math.floor(110 + rand() * 40);
    bctx.fillStyle = `rgba(${bl}, ${bl}, ${bl}, 0.12)`;
    bctx.beginPath();
    bctx.arc(x, y, r * 0.7, 0, Math.PI * 2);
    bctx.fill();
  }

  // Fine mineral asphalt aggregate speckles
  for (let i = 0; i < 42000; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const s = rand() < 0.78 ? 1.3 : 2.4;
    const v = Math.floor(22 + rand() * 68);
    const warm = rand() > 0.6 ? 5 : 0;
    ctx.fillStyle = `rgba(${v + warm}, ${v}, ${v + 4}, ${0.28 + rand() * 0.4})`;
    ctx.fillRect(x, y, s, s);

    const bv = Math.floor(75 + rand() * 140);
    bctx.fillStyle = `rgba(${bv}, ${bv}, ${bv}, 0.45)`;
    bctx.fillRect(x, y, s, s);
  }

  // Hairline weathered tar cracks
  ctx.strokeStyle = 'rgba(12, 12, 16, 0.42)';
  bctx.strokeStyle = 'rgba(30, 30, 30, 0.55)';
  for (let c = 0; c < 9; c++) {
    let x = rand() * size;
    let y = rand() * size;
    ctx.lineWidth = 1.0 + rand() * 1.2;
    bctx.lineWidth = ctx.lineWidth;
    ctx.beginPath();
    bctx.beginPath();
    ctx.moveTo(x, y);
    bctx.moveTo(x, y);
    for (let seg = 0; seg < 14; seg++) {
      x += (rand() - 0.5) * 65;
      y += (rand() - 0.5) * 65;
      ctx.lineTo(x, y);
      bctx.lineTo(x, y);
    }
    ctx.stroke();
    bctx.stroke();
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(6, 6);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(6, 6);
  bumpMap.anisotropy = 8;

  return { map, bumpMap };
}

export function createSidewalkTexture() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rand = mulberry32(90210);

  // Miami Art Deco warm pastel concrete terrazzo
  ctx.fillStyle = '#c8bdb4';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 8000; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const tone = 165 + Math.floor(rand() * 55);
    const coral = rand() > 0.72 ? 12 : 0;
    ctx.fillStyle = `rgba(${tone + coral}, ${tone}, ${tone - 6}, 0.24)`;
    ctx.fillRect(x, y, 2, 2);
  }

  // Expansion joint grid lines
  ctx.strokeStyle = 'rgba(65, 58, 62, 0.42)';
  ctx.lineWidth = 3;
  const step = 128;
  for (let i = 0; i <= size; i += step) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(size, i);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(16, 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

export function createNeonSignTexture({
  text,
  subtext = '',
  primaryColor = '#ff2a85',
  secondaryColor = '#00f0ff',
  bgColor = '#180c24',
  width = 1024,
  height = 384,
  vertical = false,
}) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  // Dark Art Deco metal housing plate
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, bgColor);
  grad.addColorStop(1, '#0d0718');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Art Deco double neon border frame
  ctx.save();
  ctx.strokeStyle = secondaryColor;
  ctx.lineWidth = 7;
  ctx.shadowColor = secondaryColor;
  ctx.shadowBlur = 24;
  ctx.strokeRect(18, 18, width - 36, height - 36);

  ctx.strokeStyle = primaryColor;
  ctx.lineWidth = 3;
  ctx.shadowColor = primaryColor;
  ctx.shadowBlur = 16;
  ctx.strokeRect(32, 32, width - 64, height - 64);
  ctx.restore();

  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  if (vertical) {
    const chars = text.split('');
    const fontSize = Math.floor((height - 100) / Math.max(chars.length, 1) * 0.84);
    ctx.font = `900 ${fontSize}px "Arial Black", "Impact", "Segoe UI", sans-serif`;
    chars.forEach((ch, idx) => {
      const y = 76 + ((height - 152) / Math.max(chars.length - 1, 1)) * idx;
      ctx.save();
      ctx.shadowColor = primaryColor;
      ctx.shadowBlur = 34;
      ctx.fillStyle = primaryColor;
      ctx.fillText(ch, width * 0.5, y);
      ctx.shadowBlur = 12;
      ctx.fillStyle = '#fff5fb';
      ctx.fillText(ch, width * 0.5, y);
      ctx.restore();
    });
  } else {
    const mainFontSize = subtext ? Math.floor(height * 0.42) : Math.floor(height * 0.54);
    const mainY = subtext ? height * 0.41 : height * 0.52;

    // Outer neon bloom pass
    ctx.save();
    ctx.font = `900 ${mainFontSize}px "Arial Black", "Segoe UI", sans-serif`;
    ctx.shadowColor = primaryColor;
    ctx.shadowBlur = 38;
    ctx.fillStyle = primaryColor;
    ctx.fillText(text, width * 0.5, mainY);

    // Bright glass neon core pass
    ctx.shadowBlur = 12;
    ctx.fillStyle = '#fff6fa';
    ctx.fillText(text, width * 0.5, mainY);
    ctx.restore();

    if (subtext) {
      ctx.save();
      ctx.font = `700 ${Math.floor(height * 0.16)}px "Segoe UI", "Trebuchet MS", sans-serif`;
      ctx.shadowColor = secondaryColor;
      ctx.shadowBlur = 22;
      ctx.fillStyle = secondaryColor;
      ctx.fillText(subtext, width * 0.5, height * 0.74);
      ctx.shadowBlur = 6;
      ctx.fillStyle = '#eaffff';
      ctx.fillText(subtext, width * 0.5, height * 0.74);
      ctx.restore();
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

export function createPalmBarkTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  const rand = mulberry32(44123);

  ctx.fillStyle = '#5a4a42';
  ctx.fillRect(0, 0, 256, 512);

  // Horizontal palm trunk growth rings
  for (let y = 0; y < 512; y += 16) {
    const shade = 64 + Math.floor(rand() * 24);
    ctx.fillStyle = `rgb(${shade + 12}, ${shade}, ${shade - 8})`;
    ctx.fillRect(0, y, 256, 11);
    ctx.fillStyle = 'rgba(26, 20, 18, 0.65)';
    ctx.fillRect(0, y + 11, 256, 5);
  }

  for (let i = 0; i < 2000; i++) {
    ctx.fillStyle = `rgba(30, 22, 18, ${rand() * 0.25})`;
    ctx.fillRect(rand() * 256, rand() * 512, 3, 2);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createPalmFrondTexture() {
  const width = 256;
  const height = 512;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  ctx.clearRect(0, 0, width, height);

  // Central woody frond stem (rachis)
  const stemGrad = ctx.createLinearGradient(0, height, 0, 0);
  stemGrad.addColorStop(0, '#3a4a24');
  stemGrad.addColorStop(0.5, '#2b4a26');
  stemGrad.addColorStop(1, '#1d361d');
  ctx.fillStyle = stemGrad;
  ctx.beginPath();
  ctx.moveTo(width * 0.5 - 5, height);
  ctx.lineTo(width * 0.5 + 5, height);
  ctx.lineTo(width * 0.5 + 1.2, 8);
  ctx.lineTo(width * 0.5 - 1.2, 8);
  ctx.closePath();
  ctx.fill();

  // Individual swept Florida palm leaflets
  const pairs = 28;
  for (let i = 0; i < pairs; i++) {
    const t = i / (pairs - 1);
    const y = height - 26 - t * (height - 46);
    const span = Math.sin(Math.pow(t, 0.72) * Math.PI) * (width * 0.46) + 12;
    const sweepUp = 28 + t * 18;
    const leafletW = 7.5 * (1 - t * 0.42);

    const gVal = Math.floor(62 + (1 - t) * 28);
    const rVal = Math.floor(32 + (1 - t) * 16);
    const bVal = Math.floor(28 + (1 - t) * 12);

    for (const side of [-1, 1]) {
      ctx.fillStyle = `rgb(${rVal}, ${gVal}, ${bVal})`;
      ctx.beginPath();
      ctx.moveTo(width * 0.5, y + leafletW * 0.45);
      ctx.quadraticCurveTo(
        width * 0.5 + side * span * 0.58,
        y - sweepUp * 0.48,
        width * 0.5 + side * span,
        y - sweepUp * 0.12
      );
      ctx.quadraticCurveTo(
        width * 0.5 + side * span * 0.52,
        y - sweepUp * 0.12 + leafletW * 0.65,
        width * 0.5,
        y - leafletW * 0.45
      );
      ctx.closePath();
      ctx.fill();
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export function createTireTreadTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#18181b';
  ctx.fillRect(0, 0, 256, 512);

  // Longitudinal tire channels
  ctx.fillStyle = '#0c0c0e';
  ctx.fillRect(58, 0, 14, 512);
  ctx.fillRect(121, 0, 14, 512);
  ctx.fillRect(184, 0, 14, 512);

  // Angled tread sipes
  ctx.strokeStyle = '#09090b';
  ctx.lineWidth = 6;
  for (let y = 0; y < 512; y += 26) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(58, y + 10);
    ctx.moveTo(72, y + 8);
    ctx.lineTo(121, y);
    ctx.moveTo(135, y);
    ctx.lineTo(184, y + 8);
    ctx.moveTo(198, y + 10);
    ctx.lineTo(256, y);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createContactShadowTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  const grad = ctx.createRadialGradient(
    size * 0.5,
    size * 0.5,
    size * 0.04,
    size * 0.5,
    size * 0.5,
    size * 0.5
  );
  grad.addColorStop(0.0, 'rgba(6, 5, 10, 0.72)');
  grad.addColorStop(0.42, 'rgba(8, 6, 12, 0.36)');
  grad.addColorStop(0.75, 'rgba(8, 6, 12, 0.09)');
  grad.addColorStop(1.0, 'rgba(8, 6, 12, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  return tex;
}

export function createHeadlightPoolTexture() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  const grad = ctx.createRadialGradient(
    size * 0.5,
    size * 0.82,
    size * 0.02,
    size * 0.5,
    size * 0.45,
    size * 0.52
  );
  grad.addColorStop(0.0, 'rgba(255, 240, 200, 0.75)');
  grad.addColorStop(0.35, 'rgba(255, 202, 130, 0.32)');
  grad.addColorStop(0.72, 'rgba(255, 154, 92, 0.08)');
  grad.addColorStop(1.0, 'rgba(255, 140, 80, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
