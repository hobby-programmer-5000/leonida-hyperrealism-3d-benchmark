/**
 * Leonida V3 — Deterministic 20.0s (480 exact frames @ 24fps, 1280x720, 0 HUD, 0 audio)
 * WebGL2 Showcase Guide Video Capture for Champion Track 1 (`T1 · Carbon`, `MIAMI_DUSK`).
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { chromium } from 'playwright';

const ROOT = 'C:\\Users\\ckstn\\.gemini\\antigravity\\scratch\\leonida-v3-benchmark';
const CHROME_EXE = 'C:\\Users\\ckstn\\AppData\\Local\\ms-playwright\\chromium-1248\\chrome-win64\\chrome.exe';
const FFMPEG = 'C:\\ffmpeg\\bin\\ffmpeg.exe';
const FFPROBE = 'C:\\ffmpeg\\bin\\ffprobe.exe';

const OUT_DIR = path.join(ROOT, 'media', 'webgl_capture');
const FRAMES_DIR = path.join(OUT_DIR, '_frames_v3_20s');
const OUT_MP4 = path.join(OUT_DIR, 'leonida_v3_t1_carbon_20s_guide.mp4');
const OUT_SHEET = path.join(OUT_DIR, 'leonida_v3_t1_guide_6frames.png');

const FPS = 24;
const DURATION_SEC = 20.0;
const TOTAL_FRAMES = Math.round(FPS * DURATION_SEC); // 480 frames

fs.rmSync(FRAMES_DIR, { recursive: true, force: true });
fs.mkdirSync(FRAMES_DIR, { recursive: true });

const launchOpts = {
  headless: true,
  args: [
    '--use-gl=angle',
    '--use-angle=d3d11',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    '--window-size=1280,720',
  ],
};
if (fs.existsSync(CHROME_EXE)) launchOpts.executablePath = CHROME_EXE;

console.log(`[capture] Launching Chromium 1280x720 for T1 · Carbon 20.0s (${TOTAL_FRAMES} frames @ ${FPS}fps)...`);
const browser = await chromium.launch(launchOpts);
const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });

const errors = [];
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
page.on('pageerror', (e) => errors.push(String(e)));

await page.goto('http://127.0.0.1:8767/?track=track1&mode=MIAMI_DUSK&hud=0&v=omni', { waitUntil: 'networkidle' });
await page.evaluate(async () => {
  const api = window.__LEONIDA_V3__;
  if (!api) throw new Error('window.__LEONIDA_V3__ missing');
  await api.waitReady();
  api.setLookdevMode('MIAMI_DUSK');
  api.setLookdevFx(true);
  api.setHudVisible(false);
  api.setTurntableTime(0.0, { showcaseCut: true });
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
});

const t0 = Date.now();
for (let i = 0; i < TOTAL_FRAMES; i++) {
  const sec = i / FPS;
  await page.evaluate((t) => {
    window.__LEONIDA_V3__.setTurntableTime(t, { showcaseCut: true });
  }, sec);
  const framePath = path.join(FRAMES_DIR, `frame_${String(i).padStart(4, '0')}.jpg`);
  await page.screenshot({ path: framePath, type: 'jpeg', quality: 95 });
  if ((i + 1) % 80 === 0 || i === TOTAL_FRAMES - 1) {
    const dt = ((Date.now() - t0) / 1000).toFixed(1);
    console.log(`[capture] Frame ${i + 1}/${TOTAL_FRAMES} (t=${sec.toFixed(2)}s) | ${dt}s elapsed`);
  }
}

await browser.close();
if (errors.length) {
  console.error('[capture] Page errors:', errors);
  process.exit(1);
}

console.log('[encode] Encoding 1280x720 @ 24fps H.264 guide video (0 audio)...');
execFileSync(FFMPEG, [
  '-y',
  '-framerate', String(FPS),
  '-i', path.join(FRAMES_DIR, 'frame_%04d.jpg'),
  '-c:v', 'libx264',
  '-preset', 'medium',
  '-crf', '16',
  '-pix_fmt', 'yuv420p',
  '-movflags', '+faststart',
  '-an',
  OUT_MP4,
], { stdio: 'inherit' });

// Clean up temporary frame directory
fs.rmSync(FRAMES_DIR, { recursive: true, force: true });

// Extract 3x2 audit contact sheet (at ~1.5s, 5.0s, 8.5s, 12.0s, 14.5s, 18.5s)
execFileSync(FFMPEG, [
  '-y',
  '-i', OUT_MP4,
  '-vf', "select='isnan(prev_selected_t)+gte(t-prev_selected_t,3.2)',scale=640:360,tile=3x2",
  '-frames:v', '1',
  OUT_SHEET,
], { stdio: 'inherit' });

const probeJson = execFileSync(FFPROBE, [
  '-v', 'error', '-show_format', '-show_streams', '-of', 'json', OUT_MP4,
], { encoding: 'utf8' });
const p = JSON.parse(probeJson);
const vs = p.streams.find((s) => s.codec_type === 'video');
const as = p.streams.filter((s) => s.codec_type === 'audio');
console.log('[verify] Guide MP4:', JSON.stringify({
  path: OUT_MP4,
  width: vs.width,
  height: vs.height,
  fps: vs.r_frame_rate,
  nb_frames: vs.nb_frames,
  duration: Number(p.format.duration).toFixed(3),
  audio_streams: as.length,
  size_mb: Number((fs.statSync(OUT_MP4).size / (1024 * 1024)).toFixed(2)),
  contact_sheet: OUT_SHEET,
}));
