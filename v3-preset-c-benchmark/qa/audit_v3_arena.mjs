#!/usr/bin/env node
/**
 * Leonida V3 — Gate 5.5 Independent Automated 6-View 360° Live WebGL2 QA & Benchmark Audit
 * Exclusive Owner: v3-qa-director
 *
 * Launches real GPU-accelerated Chromium (ANGLE D3D11 + WebGL2) against http://127.0.0.1:8767/,
 * enforces strict 0-tolerance for console.error / console.warn / pageerror / HTTP >= 400,
 * measures steady-state 1440x900 telemetry, captures standardized 1920x1280 6-view 360° sheets,
 * captures 1440x900 MIAMI_DUSK hero shots, audits 700x900 narrow split-pane HUD overlap,
 * and exports reviews/v3_benchmark_metrics.json.
 *
 * Usage:
 *   node qa/audit_v3_arena.mjs [--tracks track1,track2,track3] [--url http://127.0.0.1:8767/] [--cache-bust 1]
 */

import fs from 'node:fs/promises';
import { existsSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

const DEFAULT_TRACKS = ['track1', 'track2', 'track3'];

const TRACK_DIR_HINTS = {
  track1: path.join(PROJECT_ROOT, 'tracks', 'track1-carbon'),
  track2: path.join(PROJECT_ROOT, 'tracks', 'track2-argon'),
  track3: path.join(PROJECT_ROOT, 'tracks', 'track3-neon'),
};

const SIX_VIEW_SPECS = [
  { preset: 'FRONT_FULL', label: '[1] FRONT FULL (0°)', col: 0, row: 0 },
  { preset: 'FRONT_34', label: '[2] 3/4 FRONT (35°)', col: 1, row: 0 },
  { preset: 'PORTRAIT_MACRO', label: '[3] PORTRAIT MACRO (0°)', col: 2, row: 0 },
  { preset: 'SIDE_90', label: '[4] SIDE PROFILE (90°)', col: 0, row: 1 },
  { preset: 'BACK_UPPER', label: '[5] 180° BACK UPPER', col: 1, row: 1 },
  { preset: 'BACK_LOWER', label: '[6] 180° BACK LOWER', col: 2, row: 1 },
];

function parseArgs(argv) {
  const opts = {
    url: 'http://127.0.0.1:8767/',
    tracks: null,
    outDir: path.join(PROJECT_ROOT, 'reviews'),
    cacheBust: null,
    executablePath: null,
    warmupFrames: 40,
    fpsWindowMs: 2000,
    settleFrames: 8,
    timeoutMs: 45000,
    failOnDefect: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--tracks' && argv[i + 1]) {
      const raw = argv[++i].trim();
      opts.tracks = raw.toLowerCase() === 'none' ? [] : raw.split(',').map((s) => s.trim()).filter(Boolean);
    } else if (arg.startsWith('--tracks=')) {
      const raw = arg.slice('--tracks='.length).trim();
      opts.tracks = raw.toLowerCase() === 'none' ? [] : raw.split(',').map((s) => s.trim()).filter(Boolean);
    } else if (arg === '--url' && argv[i + 1]) {
      opts.url = argv[++i];
    } else if (arg.startsWith('--url=')) {
      opts.url = arg.slice('--url='.length);
    } else if (arg === '--out-dir' && argv[i + 1]) {
      opts.outDir = path.resolve(argv[++i]);
    } else if (arg.startsWith('--out-dir=')) {
      opts.outDir = path.resolve(arg.slice('--out-dir='.length));
    } else if (arg === '--cache-bust' && argv[i + 1]) {
      opts.cacheBust = argv[++i];
    } else if (arg.startsWith('--cache-bust=')) {
      opts.cacheBust = arg.slice('--cache-bust='.length);
    } else if (arg === '--executable-path' && argv[i + 1]) {
      opts.executablePath = argv[++i];
    } else if (arg.startsWith('--executable-path=')) {
      opts.executablePath = arg.slice('--executable-path='.length);
    } else if (arg === '--warmup-frames' && argv[i + 1]) {
      opts.warmupFrames = Math.max(5, Number(argv[++i]) || 40);
    } else if (arg === '--fps-ms' && argv[i + 1]) {
      opts.fpsWindowMs = Math.max(500, Number(argv[++i]) || 2000);
    } else if (arg === '--settle-frames' && argv[i + 1]) {
      opts.settleFrames = Math.max(2, Number(argv[++i]) || 8);
    } else if (arg === '--timeout-ms' && argv[i + 1]) {
      opts.timeoutMs = Math.max(5000, Number(argv[++i]) || 45000);
    } else if (arg === '--fail-on-defect') {
      opts.failOnDefect = true;
    } else if (arg === '--help' || arg === '-h') {
      console.log(
        'Usage: node qa/audit_v3_arena.mjs [--tracks track1,track2,track3|none] [--url http://127.0.0.1:8767/] [--out-dir reviews] [--cache-bust <id>] [--executable-path <chrome.exe>] [--fail-on-defect]'
      );
      process.exit(0);
    }
  }
  return opts;
}

function resolveChromiumExecutable(explicitPath) {
  if (explicitPath) {
    if (existsSync(explicitPath)) return explicitPath;
    throw new Error(`Provided --executable-path does not exist: ${explicitPath}`);
  }
  try {
    const defaultPath = chromium.executablePath();
    if (defaultPath && existsSync(defaultPath)) {
      return defaultPath;
    }
  } catch {
    // Fall through to ms-playwright cache discovery
  }

  const cacheRoots = [
    process.env.PLAYWRIGHT_BROWSERS_PATH,
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'ms-playwright') : null,
  ].filter(Boolean);

  for (const root of cacheRoots) {
    if (!existsSync(root)) continue;
    let entries = [];
    try {
      entries = readdirSync(root);
    } catch {
      continue;
    }
    const chromiumDirs = entries
      .filter((name) => /^chromium-\d+$/.test(name))
      .sort((a, b) => Number(b.split('-')[1]) - Number(a.split('-')[1]));

    for (const dir of chromiumDirs) {
      const candidates = [
        path.join(root, dir, 'chrome-win64', 'chrome.exe'),
        path.join(root, dir, 'chrome-win', 'chrome.exe'),
        path.join(root, dir, 'chrome-linux', 'chrome'),
      ];
      for (const candidate of candidates) {
        if (existsSync(candidate)) {
          return candidate;
        }
      }
    }
  }
  return undefined;
}

function buildTargetUrl(baseUrl, cacheBust) {
  const u = new URL(baseUrl);
  if (!u.searchParams.has('track')) {
    u.searchParams.set('track', 'none');
  }
  if (cacheBust) {
    u.searchParams.set('v', String(cacheBust));
  }
  return u.toString();
}

function readPngDimensions(buf) {
  if (!buf || buf.length < 24) return { width: 0, height: 0 };
  const sig = buf.subarray(0, 8);
  const pngSig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  if (!sig.equals(pngSig)) return { width: 0, height: 0 };
  return {
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20),
  };
}

async function resolveGlbDiskSize(trackId, trackMeta) {
  const candidates = [];
  if (trackMeta && typeof trackMeta.glbPath === 'string' && trackMeta.glbPath.trim()) {
    const cleanRel = trackMeta.glbPath.split('?')[0].replace(/^\.?\/+/, '');
    candidates.push(path.resolve(PROJECT_ROOT, cleanRel));
    if (TRACK_DIR_HINTS[trackId]) {
      candidates.push(path.resolve(TRACK_DIR_HINTS[trackId], path.basename(cleanRel)));
    }
  }
  if (TRACK_DIR_HINTS[trackId]) {
    try {
      const entries = await fs.readdir(TRACK_DIR_HINTS[trackId]);
      for (const name of entries) {
        if (name.toLowerCase().endsWith('.glb')) {
          candidates.push(path.join(TRACK_DIR_HINTS[trackId], name));
        }
      }
    } catch {
      // Directory may not exist yet
    }
  }
  for (const p of candidates) {
    try {
      const st = await fs.stat(p);
      if (st.isFile()) {
        return {
          path: path.relative(PROJECT_ROOT, p).replace(/\\/g, '/'),
          bytes: st.size,
          mb: Number((st.size / (1024 * 1024)).toFixed(2)),
        };
      }
    } catch {
      // Try next candidate
    }
  }
  return { path: null, bytes: null, mb: null };
}

async function waitAnimationFrames(page, count = 6) {
  await page.evaluate(
    (n) =>
      new Promise((resolve) => {
        let rem = n;
        const tick = () => {
          rem -= 1;
          if (rem <= 0) resolve();
          else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      }),
    count
  );
}

async function waitArenaApiReady(page, timeoutMs) {
  await page.waitForFunction(
    () => Boolean(window.__LEONIDA_V3__ && typeof window.__LEONIDA_V3__.switchTrack === 'function'),
    { timeout: timeoutMs }
  );
  await page.evaluate(async (ms) => {
    const api = window.__LEONIDA_V3__;
    if (typeof api.waitReady === 'function') {
      await Promise.race([
        Promise.resolve(api.waitReady()),
        new Promise((_, reject) =>
          setTimeout(() => reject(new Error(`Initial waitReady() timed out after ${ms}ms`)), ms)
        ),
      ]);
    }
  }, timeoutMs);
}

async function probeWebGLInfo(page) {
  return page.evaluate(() => {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) {
      return {
        webglVersion: 'NONE',
        vendor: 'NONE',
        renderer: 'NONE',
        isHardwareAccelerated: false,
      };
    }
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const vendor = ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
    const renderer = ext
      ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)
      : gl.getParameter(gl.RENDERER);
    const version = gl.getParameter(gl.VERSION);
    const isSoftware = /swiftshader|llvmpipe|software|basic render/i.test(String(renderer));
    return {
      webglVersion: String(version),
      vendor: String(vendor),
      renderer: String(renderer),
      isHardwareAccelerated: !isSoftware,
    };
  });
}

async function measureSteadyStateFps(page, warmupFrames, windowMs) {
  return page.evaluate(
    ({ warmup, durationMs }) =>
      new Promise((resolve) => {
        let w = 0;
        const deltas = [];
        let startTs = 0;
        let lastTs = 0;

        const step = (now) => {
          if (w < warmup) {
            w += 1;
            requestAnimationFrame(step);
            return;
          }
          if (startTs === 0) {
            startTs = now;
            lastTs = now;
            requestAnimationFrame(step);
            return;
          }
          const dt = now - lastTs;
          lastTs = now;
          if (dt > 0 && dt < 2000) {
            deltas.push(dt);
          }
          const elapsed = now - startTs;
          if ((elapsed >= durationMs && deltas.length >= 20) || elapsed >= durationMs + 1500) {
            const sorted = [...deltas].sort((a, b) => a - b);
            const sum = deltas.reduce((acc, v) => acc + v, 0);
            const avgMs = sum / Math.max(1, deltas.length);
            const medianMs = sorted[Math.floor(sorted.length / 2)] || avgMs;
            const p95Ms = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] || avgMs;
            const maxMs = sorted[sorted.length - 1] || avgMs;
            resolve({
              framesSampled: deltas.length,
              elapsedMs: Number(elapsed.toFixed(1)),
              fpsAvg: Number((1000 / Math.max(0.1, avgMs)).toFixed(2)),
              fpsMedian: Number((1000 / Math.max(0.1, medianMs)).toFixed(2)),
              fpsP5: Number((1000 / Math.max(0.1, p95Ms)).toFixed(2)),
              frameMsAvg: Number(avgMs.toFixed(2)),
              frameMsP95: Number(p95Ms.toFixed(2)),
              frameMsMax: Number(maxMs.toFixed(2)),
            });
            return;
          }
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      }),
    { warmup: warmupFrames, durationMs: windowMs }
  );
}

async function composeSixViewSheet(context, tiles, stampText, outPath) {
  const compPage = await context.newPage();
  try {
    await compPage.setViewportSize({ width: 1920, height: 1280 });
    const payload = {
      stampText,
      tiles: tiles.map((t) => ({
        label: t.label,
        col: t.col,
        row: t.row,
        dataUrl: `data:image/png;base64,${t.buffer.toString('base64')}`,
      })),
    };

    const result = await compPage.evaluate(async ({ stampText: stamp, tiles: items }) => {
      const TILE = 640;
      const W = TILE * 3;
      const H = TILE * 2;
      const canvas = document.createElement('canvas');
      canvas.width = W;
      canvas.height = H;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#EFE7DC';
      ctx.fillRect(0, 0, W, H);

      const loadImage = (src) =>
        new Promise((resolve, reject) => {
          const img = new Image();
          img.onload = () => resolve(img);
          img.onerror = (err) => reject(err);
          img.src = src;
        });

      const tileStats = [];

      for (const item of items) {
        const img = await loadImage(item.dataUrl);
        const ox = item.col * TILE;
        const oy = item.row * TILE;
        ctx.drawImage(img, ox, oy, TILE, TILE);

        // Compute luminance variance on tile center to detect blank/solid frames
        const sample = ctx.getImageData(ox + 64, oy + 64, TILE - 128, TILE - 128).data;
        let n = 0;
        let sum = 0;
        let sumSq = 0;
        for (let i = 0; i < sample.length; i += 16) {
          const lum = 0.2126 * sample[i] + 0.7152 * sample[i + 1] + 0.0722 * sample[i + 2];
          sum += lum;
          sumSq += lum * lum;
          n += 1;
        }
        const mean = sum / Math.max(1, n);
        const std = Math.sqrt(Math.max(0, sumSq / Math.max(1, n) - mean * mean));
        tileStats.push({
          label: item.label,
          lumaMean: Number(mean.toFixed(1)),
          lumaStd: Number(std.toFixed(1)),
          nonBlank: std > 2.5,
        });

        // Subtle translucent angle label pill in top-left of each tile
        ctx.font = '600 13px "Segoe UI", system-ui, -apple-system, sans-serif';
        const textWidth = ctx.measureText(item.label).width;
        const padX = 10;
        const pillW = Math.ceil(textWidth + padX * 2);
        const pillH = 24;
        const px = ox + 12;
        const py = oy + 12;

        ctx.fillStyle = 'rgba(15, 17, 23, 0.74)';
        ctx.beginPath();
        ctx.roundRect(px, py, pillW, pillH, 6);
        ctx.fill();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = '#F8FAFC';
        ctx.textBaseline = 'middle';
        ctx.fillText(item.label, px + padX, py + pillH / 2 + 0.5);
      }

      // Crisp 1px hairline grid dividers
      ctx.strokeStyle = 'rgba(20, 22, 28, 0.35)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(TILE, 0);
      ctx.lineTo(TILE, H);
      ctx.moveTo(TILE * 2, 0);
      ctx.lineTo(TILE * 2, H);
      ctx.moveTo(0, TILE);
      ctx.lineTo(W, TILE);
      ctx.stroke();

      // Subtle track telemetry stamp in bottom-left of tile 1 (row 0, col 0) or bottom-right of sheet
      if (stamp) {
        ctx.font = '600 12px "Segoe UI", system-ui, -apple-system, sans-serif';
        const tw = ctx.measureText(stamp).width;
        const sw = Math.ceil(tw + 20);
        const sh = 24;
        const sx = W - sw - 12;
        const sy = H - sh - 12;
        ctx.fillStyle = 'rgba(15, 17, 23, 0.78)';
        ctx.beginPath();
        ctx.roundRect(sx, sy, sw, sh, 6);
        ctx.fill();
        ctx.fillStyle = '#E2E8F0';
        ctx.textBaseline = 'middle';
        ctx.fillText(stamp, sx + 10, sy + sh / 2 + 0.5);
      }

      return {
        pngBase64: canvas.toDataURL('image/png').replace(/^data:image\/png;base64,/, ''),
        tileStats,
      };
    }, payload);

    const pngBuf = Buffer.from(result.pngBase64, 'base64');
    await fs.writeFile(outPath, pngBuf);
    const dims = readPngDimensions(pngBuf);
    return {
      path: outPath,
      bytes: pngBuf.length,
      width: dims.width,
      height: dims.height,
      tileStats: result.tileStats,
      allTilesNonBlank: result.tileStats.every((t) => t.nonBlank),
    };
  } finally {
    await compPage.close();
  }
}

async function auditNarrowHudLayout(page) {
  return page.evaluate(() => {
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    const isVisible = (el) => {
      const style = window.getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden') return false;
      if (parseFloat(style.opacity || '1') < 0.05) return false;
      const r = el.getBoundingClientRect();
      return r.width > 4 && r.height > 4;
    };

    const hasVisibleChrome = (el) => {
      const style = window.getComputedStyle(el);
      const bg = style.backgroundColor || '';
      const hasBg = bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent';
      const hasBlur = (style.backdropFilter || style.webkitBackdropFilter || 'none') !== 'none';
      const hasBorder =
        parseFloat(style.borderTopWidth || '0') > 0 &&
        style.borderTopColor !== 'rgba(0, 0, 0, 0)' &&
        style.borderTopStyle !== 'none';
      return hasBg || hasBlur || hasBorder;
    };

    const describeEl = (el) => {
      const tag = el.tagName.toLowerCase();
      const id = el.id ? `#${el.id}` : '';
      const cls =
        typeof el.className === 'string' && el.className.trim()
          ? '.' + el.className.trim().split(/\s+/).slice(0, 3).join('.')
          : '';
      const txt = (el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 32);
      return `${tag}${id}${cls}${txt ? `("${txt}")` : ''}`;
    };

    const toBox = (el) => {
      const r = el.getBoundingClientRect();
      return {
        el,
        label: describeEl(el),
        left: Number(r.left.toFixed(1)),
        top: Number(r.top.toFixed(1)),
        right: Number(r.right.toFixed(1)),
        bottom: Number(r.bottom.toFixed(1)),
        width: Number(r.width.toFixed(1)),
        height: Number(r.height.toFixed(1)),
      };
    };

    const allEls = Array.from(document.querySelectorAll('body *')).filter((el) => {
      const tag = el.tagName;
      if (tag === 'CANVAS' || tag === 'SCRIPT' || tag === 'STYLE' || tag === 'LINK' || tag === 'SVG' || tag === 'PATH') {
        return false;
      }
      return isVisible(el);
    });

    // Collect top-level visible HUD panels/docks (with glass/bg chrome, excluding full-screen wrappers & descendants of already-picked panels)
    const panelCandidates = allEls.filter((el) => {
      if (!hasVisibleChrome(el)) return false;
      const r = el.getBoundingClientRect();
      // Ignore full-viewport wrappers
      if (r.width >= vw - 4 && r.height >= vh - 4) return false;
      // Exclude small inline buttons/badges inside a parent chrome container
      const tag = el.tagName;
      if (tag === 'BUTTON' || tag === 'SPAN' || tag === 'A' || tag === 'CODE' || tag === 'SMALL') {
        return false;
      }
      return true;
    });

    // Keep outermost distinct panels that don't wrap multiple separate docks
    // Specifically: if a panel contains child panels that are laid out side-by-side or stacked, keep leaf chrome containers
    // (i.e. elements with visible chrome that do NOT contain another panelCandidate).
    const leafPanels = panelCandidates.filter(
      (el) => !panelCandidates.some((other) => other !== el && el.contains(other))
    );

    const panelBoxes = leafPanels.map(toBox);
    const buttonBoxes = allEls.filter((el) => el.tagName === 'BUTTON').map(toBox);

    const intersectArea = (a, b) => {
      const ix = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
      const iy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
      return { ix: Number(ix.toFixed(1)), iy: Number(iy.toFixed(1)), area: Number((ix * iy).toFixed(1)) };
    };

    const findOverlaps = (boxes) => {
      const overlaps = [];
      for (let i = 0; i < boxes.length; i += 1) {
        for (let j = i + 1; j < boxes.length; j += 1) {
          const a = boxes[i];
          const b = boxes[j];
          if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
          const hit = intersectArea(a, b);
          // Tolerance: > 1.5px in both axes to ignore subpixel border touching
          if (hit.ix > 1.5 && hit.iy > 1.5) {
            overlaps.push({
              a: a.label,
              b: b.label,
              overlapPx: { x: hit.ix, y: hit.iy, area: hit.area },
              rectA: { left: a.left, top: a.top, right: a.right, bottom: a.bottom },
              rectB: { left: b.left, top: b.top, right: b.right, bottom: b.bottom },
            });
          }
        }
      }
      return overlaps;
    };

    const panelOverlaps = findOverlaps(panelBoxes);
    const buttonOverlaps = findOverlaps(buttonBoxes);

    const clippedElements = [];
    for (const box of [...panelBoxes, ...buttonBoxes]) {
      const issues = [];
      if (box.left < -1.5) issues.push(`left=${box.left}`);
      if (box.top < -1.5) issues.push(`top=${box.top}`);
      if (box.right > vw + 1.5) issues.push(`right=${box.right}>${vw}`);
      if (box.bottom > vh + 1.5) issues.push(`bottom=${box.bottom}>${vh}`);
      if (issues.length > 0) {
        clippedElements.push({
          label: box.label,
          issues,
          rect: { left: box.left, top: box.top, right: box.right, bottom: box.bottom },
        });
      }
    }

    return {
      viewport: `${vw}x${vh}`,
      panelCount: panelBoxes.length,
      buttonCount: buttonBoxes.length,
      panelOverlaps,
      buttonOverlaps,
      clippedElements,
      passed:
        panelBoxes.length > 0 &&
        panelOverlaps.length === 0 &&
        buttonOverlaps.length === 0 &&
        clippedElements.length === 0,
      panels: panelBoxes.map(({ el: _el, ...rest }) => rest),
    };
  });
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  await fs.mkdir(opts.outDir, { recursive: true });

  const targetUrl = buildTargetUrl(opts.url, opts.cacheBust);
  const executablePath = resolveChromiumExecutable(opts.executablePath);
  console.log(`[V3 QA] Launching GPU Chromium against ${targetUrl}`);
  if (executablePath) {
    console.log(`[V3 QA] Browser binary: ${executablePath}`);
  }

  const browser = await chromium.launch({
    headless: true,
    executablePath,
    args: [
      '--use-gl=angle',
      '--use-angle=d3d11',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--disable-backgrounding-occluded-windows',
    ],
  });

  const defects = {
    consoleErrors: [],
    consoleWarnings: [],
    pageErrors: [],
    networkFailures: [],
  };

  let activePhase = 'boot';
  let activeTrackLabel = 'arena';

  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
  });

  const page = await context.newPage();

  page.on('console', (msg) => {
    const type = msg.type();
    if (type === 'error' || type === 'warning') {
      const entry = {
        phase: activePhase,
        track: activeTrackLabel,
        type,
        text: msg.text(),
        location: msg.location(),
        timestamp: new Date().toISOString(),
      };
      if (type === 'error') defects.consoleErrors.push(entry);
      else defects.consoleWarnings.push(entry);
    }
  });

  page.on('pageerror', (err) => {
    defects.pageErrors.push({
      phase: activePhase,
      track: activeTrackLabel,
      message: err?.message || String(err),
      stack: err?.stack || null,
      timestamp: new Date().toISOString(),
    });
  });

  page.on('response', (res) => {
    const status = res.status();
    if (status >= 400) {
      defects.networkFailures.push({
        phase: activePhase,
        track: activeTrackLabel,
        kind: 'http_status',
        status,
        statusText: res.statusText(),
        method: res.request().method(),
        url: res.url(),
        timestamp: new Date().toISOString(),
      });
    }
  });

  page.on('requestfailed', (req) => {
    defects.networkFailures.push({
      phase: activePhase,
      track: activeTrackLabel,
      kind: 'request_failed',
      status: null,
      statusText: req.failure()?.errorText || 'unknown',
      method: req.method(),
      url: req.url(),
      timestamp: new Date().toISOString(),
    });
  });

  let gpuInfo = null;
  const trackReports = {};
  let narrowHudResult = null;
  let lastReadyTrack = null;

  try {
    await page.goto(targetUrl, { waitUntil: 'domcontentloaded', timeout: opts.timeoutMs });
    await waitArenaApiReady(page, opts.timeoutMs);
    gpuInfo = await probeWebGLInfo(page);
    console.log(
      `[V3 QA] GPU: ${gpuInfo.renderer} (${gpuInfo.webglVersion}) | HW Accelerated: ${gpuInfo.isHardwareAccelerated}`
    );

    // Determine tracks to audit
    let tracksToAudit = opts.tracks;
    if (tracksToAudit === null) {
      const discovered = await page.evaluate(() => {
        const api = window.__LEONIDA_V3__;
        if (typeof api.getAvailableTracks === 'function') return api.getAvailableTracks();
        if (typeof api.getTracks === 'function') return api.getTracks();
        if (Array.isArray(api.tracks)) return api.tracks;
        return null;
      });
      if (Array.isArray(discovered) && discovered.length > 0) {
        tracksToAudit = discovered.map((item) => (typeof item === 'string' ? item : item?.id)).filter(Boolean);
      } else {
        tracksToAudit = [...DEFAULT_TRACKS];
      }
    }

    console.log(`[V3 QA] Auditing tracks: ${tracksToAudit.length > 0 ? tracksToAudit.join(', ') : '(none — arena smoke only)'}`);

    for (const trackId of tracksToAudit) {
      activePhase = `track:${trackId}`;
      activeTrackLabel = trackId;

      const errCursor = {
        ce: defects.consoleErrors.length,
        cw: defects.consoleWarnings.length,
        pe: defects.pageErrors.length,
        nf: defects.networkFailures.length,
      };

      console.log(`\n[V3 QA] === Auditing ${trackId} ===`);
      await page.setViewportSize({ width: 1440, height: 900 });
      await waitAnimationFrames(page, 4);

      const loadStart = performance.now();
      let switchError = null;

      try {
        await page.evaluate(
          async ({ id, timeoutMs }) => {
            const api = window.__LEONIDA_V3__;
            await Promise.race([
              (async () => {
                await Promise.resolve(api.switchTrack(id));
                if (typeof api.waitReady === 'function') {
                  await Promise.resolve(api.waitReady());
                }
              })(),
              new Promise((_, reject) =>
                setTimeout(() => reject(new Error(`switchTrack('${id}') timed out after ${timeoutMs}ms`)), timeoutMs)
              ),
            ]);
          },
          { id: trackId, timeoutMs: opts.timeoutMs }
        );
      } catch (err) {
        switchError = err?.message || String(err);
      }

      const loadTimeMs = Number((performance.now() - loadStart).toFixed(1));

      // Configure 1440x900 steady-state measurement pose (CREAM_STUDIO, FRONT_34, HUD=true, FX=true)
      await page.evaluate(async () => {
        const api = window.__LEONIDA_V3__;
        if (typeof api.setLookdevFx === 'function') await Promise.resolve(api.setLookdevFx(true));
        if (typeof api.setLookdevMode === 'function') await Promise.resolve(api.setLookdevMode('CREAM_STUDIO'));
        if (typeof api.setHudVisible === 'function') await Promise.resolve(api.setHudVisible(true));
        if (typeof api.setCameraPreset === 'function') {
          await Promise.resolve(api.setCameraPreset('FRONT_34', { instant: true }));
        }
      });

      const fpsMetrics = await measureSteadyStateFps(page, opts.warmupFrames, opts.fpsWindowMs);

      const stats = await page.evaluate(() => {
        const api = window.__LEONIDA_V3__;
        return typeof api.getStats === 'function' ? api.getStats() : {};
      });

      const triangles = Number(stats?.triangles ?? 0);
      const vertices = Number(stats?.vertices ?? 0);
      const drawCalls = Number(stats?.drawCalls ?? 0);
      const meshes = Number(stats?.meshes ?? 0);
      const materials = Number(stats?.materials ?? 0);
      const trackStatus = stats?.trackStatus ?? 'unknown';
      const arenaLoadTimeMs = typeof stats?.loadTimeMs === 'number' ? stats.loadTimeMs : null;
      const trackMeta = stats?.trackMeta ?? null;
      const arenaErrors = Array.isArray(stats?.errors) ? stats.errors : [];
      const glbDisk = await resolveGlbDiskSize(trackId, trackMeta);

      // 1) Hero Lookdev Shot: 1440x900, MIAMI_DUSK, FRONT_34, HUD=true
      await page.evaluate(async () => {
        const api = window.__LEONIDA_V3__;
        if (typeof api.setLookdevMode === 'function') await Promise.resolve(api.setLookdevMode('MIAMI_DUSK'));
        if (typeof api.setHudVisible === 'function') await Promise.resolve(api.setHudVisible(true));
        if (typeof api.setCameraPreset === 'function') {
          await Promise.resolve(api.setCameraPreset('FRONT_34', { instant: true }));
        }
      });
      await waitAnimationFrames(page, Math.max(opts.settleFrames, 12));

      const duskHeroPath = path.join(opts.outDir, `${trackId}_dusk_hero.png`);
      const duskHeroBuf = await page.screenshot({ path: duskHeroPath, type: 'png' });
      const duskHeroDims = readPngDimensions(duskHeroBuf);

      // 2) Standardized 6-View 360° Live WebGL2 Audit Sheet: 640x640 per tile -> 1920x1280 3x2 grid
      //    CREAM_STUDIO, HUD=false
      await page.setViewportSize({ width: 640, height: 640 });
      await page.evaluate(async () => {
        const api = window.__LEONIDA_V3__;
        if (typeof api.setLookdevMode === 'function') await Promise.resolve(api.setLookdevMode('CREAM_STUDIO'));
        if (typeof api.setHudVisible === 'function') await Promise.resolve(api.setHudVisible(false));
      });
      await waitAnimationFrames(page, opts.settleFrames);

      const capturedTiles = [];
      for (const view of SIX_VIEW_SPECS) {
        await page.evaluate(async (preset) => {
          const api = window.__LEONIDA_V3__;
          if (typeof api.setCameraPreset === 'function') {
            await Promise.resolve(api.setCameraPreset(preset, { instant: true }));
          }
        }, view.preset);
        await waitAnimationFrames(page, opts.settleFrames);
        const buf = await page.screenshot({ type: 'png' });
        capturedTiles.push({ ...view, buffer: buf });
      }

      const sixViewPath = path.join(opts.outDir, `${trackId}_webgl_6view.png`);
      const stampText = `${trackId.toUpperCase()} (${trackMeta?.shortLabel || trackMeta?.name || 'V3'}) | ${fpsMetrics.fpsAvg.toFixed(1)} FPS @1440x900 | ${triangles.toLocaleString()} tris | ${drawCalls} DC`;
      const sixViewInfo = await composeSixViewSheet(context, capturedTiles, stampText, sixViewPath);

      const scopedDefects = {
        consoleErrors: defects.consoleErrors.slice(errCursor.ce),
        consoleWarnings: defects.consoleWarnings.slice(errCursor.cw),
        pageErrors: defects.pageErrors.slice(errCursor.pe),
        networkFailures: defects.networkFailures.slice(errCursor.nf),
      };

      const trackDefectCount =
        scopedDefects.consoleErrors.length +
        scopedDefects.consoleWarnings.length +
        scopedDefects.pageErrors.length +
        scopedDefects.networkFailures.length +
        arenaErrors.length +
        (switchError ? 1 : 0);

      const isReady =
        !switchError &&
        (trackStatus === 'ready' || trackStatus === 'unknown') &&
        triangles > 0 &&
        sixViewInfo.allTilesNonBlank;
      if (isReady) lastReadyTrack = trackId;

      const passTechnical =
        isReady &&
        trackDefectCount === 0 &&
        fpsMetrics.fpsAvg >= 55 &&
        (glbDisk.mb === null || glbDisk.mb < 35);

      trackReports[trackId] = {
        id: trackId,
        ready: isReady,
        trackStatus,
        switchError,
        loadTimeMs,
        arenaLoadTimeMs,
        fps: fpsMetrics.fpsAvg,
        fpsMedian: fpsMetrics.fpsMedian,
        fpsP5: fpsMetrics.fpsP5,
        fpsFromArena: typeof stats?.fps === 'number' ? Number(stats.fps.toFixed(2)) : null,
        frameMsAvg: fpsMetrics.frameMsAvg,
        frameMsP95: fpsMetrics.frameMsP95,
        frameMsMax: fpsMetrics.frameMsMax,
        triangles,
        vertices,
        drawCalls,
        meshes,
        materials,
        activeTrackReported: stats?.activeTrack ?? null,
        trackMeta,
        glbDisk,
        arenaErrors,
        scopedDefectCounts: {
          consoleErrors: scopedDefects.consoleErrors.length,
          consoleWarnings: scopedDefects.consoleWarnings.length,
          pageErrors: scopedDefects.pageErrors.length,
          networkFailures: scopedDefects.networkFailures.length,
        },
        screenshots: {
          webgl6View: {
            path: path.relative(PROJECT_ROOT, sixViewPath).replace(/\\/g, '/'),
            absolutePath: sixViewPath,
            width: sixViewInfo.width,
            height: sixViewInfo.height,
            bytes: sixViewInfo.bytes,
            allTilesNonBlank: sixViewInfo.allTilesNonBlank,
            tileStats: sixViewInfo.tileStats,
          },
          duskHero: {
            path: path.relative(PROJECT_ROOT, duskHeroPath).replace(/\\/g, '/'),
            absolutePath: duskHeroPath,
            width: duskHeroDims.width,
            height: duskHeroDims.height,
            bytes: duskHeroBuf.length,
          },
        },
        passGate55Technical: passTechnical,
      };

      console.log(
        `[V3 QA] ${trackId}: ready=${isReady} | load=${loadTimeMs}ms | FPS=${fpsMetrics.fpsAvg} (p5=${fpsMetrics.fpsP5}) | tris=${triangles.toLocaleString()} | verts=${vertices.toLocaleString()} | DC=${drawCalls} | meshes=${meshes} | glb=${glbDisk.mb ?? 'N/A'}MB | defects=${trackDefectCount}`
      );
    }

    // 3) Narrow Split-Pane HUD Check: 700x900, HUD=true
    activePhase = 'narrow_hud_700x900';
    activeTrackLabel = lastReadyTrack || tracksToAudit[tracksToAudit.length - 1] || 'arena';
    console.log('\n[V3 QA] === Auditing Narrow Split-Pane HUD (700x900) ===');

    await page.setViewportSize({ width: 700, height: 900 });
    await page.evaluate(async () => {
      const api = window.__LEONIDA_V3__;
      if (typeof api.setLookdevMode === 'function') await Promise.resolve(api.setLookdevMode('CREAM_STUDIO'));
      if (typeof api.setHudVisible === 'function') await Promise.resolve(api.setHudVisible(true));
      if (typeof api.setCameraPreset === 'function') {
        await Promise.resolve(api.setCameraPreset('FRONT_FULL', { instant: true }));
      }
    });
    await waitAnimationFrames(page, Math.max(opts.settleFrames, 10));

    const narrowHudPath = path.join(opts.outDir, 'arena_narrow_700x900.png');
    const narrowBuf = await page.screenshot({ path: narrowHudPath, type: 'png' });
    const narrowDims = readPngDimensions(narrowBuf);
    const layoutAudit = await auditNarrowHudLayout(page);

    narrowHudResult = {
      ...layoutAudit,
      screenshot: {
        path: path.relative(PROJECT_ROOT, narrowHudPath).replace(/\\/g, '/'),
        absolutePath: narrowHudPath,
        width: narrowDims.width,
        height: narrowDims.height,
        bytes: narrowBuf.length,
      },
    };

    console.log(
      `[V3 QA] Narrow 700x900 HUD: passed=${narrowHudResult.passed} | panels=${narrowHudResult.panelCount} | buttons=${narrowHudResult.buttonCount} | panelOverlaps=${narrowHudResult.panelOverlaps.length} | buttonOverlaps=${narrowHudResult.buttonOverlaps.length} | clipped=${narrowHudResult.clippedElements.length}`
    );
  } finally {
    await browser.close();
  }

  const totalDefectCount =
    defects.consoleErrors.length +
    defects.consoleWarnings.length +
    defects.pageErrors.length +
    defects.networkFailures.length;

  const summary = {
    timestamp: new Date().toISOString(),
    url: targetUrl,
    gpu: gpuInfo,
    strictZeroDefect: {
      passed: totalDefectCount === 0,
      consoleErrorCount: defects.consoleErrors.length,
      consoleWarningCount: defects.consoleWarnings.length,
      pageErrorCount: defects.pageErrors.length,
      networkFailureCount: defects.networkFailures.length,
      totalDefectCount,
    },
    narrowHudCheck: narrowHudResult,
    tracks: trackReports,
    defects,
  };

  const metricsPath = path.join(opts.outDir, 'v3_benchmark_metrics.json');
  await fs.writeFile(metricsPath, `${JSON.stringify(summary, null, 2)}\n`, 'utf8');

  console.log('\n================ LEONIDA V3 GATE 5.5 TELEMETRY SUMMARY ================');
  console.log(
    `Strict Zero-Defect: ${summary.strictZeroDefect.passed ? 'PASS' : 'FAIL'} ` +
      `(errors=${summary.strictZeroDefect.consoleErrorCount}, warnings=${summary.strictZeroDefect.consoleWarningCount}, ` +
      `pageErrors=${summary.strictZeroDefect.pageErrorCount}, http>=400/netFail=${summary.strictZeroDefect.networkFailureCount})`
  );
  console.log(
    `Narrow HUD (700x900): ${narrowHudResult?.passed ? 'PASS' : 'FAIL'} ` +
      `(overlaps=${(narrowHudResult?.panelOverlaps?.length ?? 0) + (narrowHudResult?.buttonOverlaps?.length ?? 0)}, ` +
      `clipped=${narrowHudResult?.clippedElements?.length ?? 0})`
  );
  for (const [id, r] of Object.entries(trackReports)) {
    console.log(
      `  - ${id.padEnd(7)} | ${r.passGate55Technical ? 'PASS' : 'FAIL'} | ` +
        `${String(r.fps).padStart(5)} FPS (p5 ${String(r.fpsP5).padStart(5)}) | ` +
        `${String(r.triangles.toLocaleString()).padStart(10)} tris | ` +
        `${String(r.vertices.toLocaleString()).padStart(10)} verts | ` +
        `${String(r.drawCalls).padStart(3)} DC | ` +
        `${String(r.meshes).padStart(3)} meshes | ` +
        `load ${String(r.loadTimeMs).padStart(6)}ms | ` +
        `glb ${r.glbDisk?.mb ?? 'N/A'}MB`
    );
  }
  console.log(`Metrics JSON: ${metricsPath}`);
  console.log('=======================================================================');

  if (opts.failOnDefect && (!summary.strictZeroDefect.passed || !narrowHudResult?.passed)) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error('[V3 QA] FATAL:', err);
  process.exit(1);
});
