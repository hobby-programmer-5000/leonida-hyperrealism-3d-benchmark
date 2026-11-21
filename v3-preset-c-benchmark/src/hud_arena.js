/**
 * Leonida V3 — Responsive Frosted-Glass Benchmark Arena HUD
 * Guaranteed non-overlapping layout at 1440x900 desktop AND 700x900 narrow split-pane.
 */

import {
  TRACKS,
  LOOKDEV_MODES,
  CAMERA_PRESETS,
  CAMERA_PRESET_ORDER,
  REFERENCE_IMAGES,
  ACADEMIC_PAPERS,
  ARENA_VERSION,
} from './config_v3.js';

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function formatCompact(n) {
  const v = Number(n) || 0;
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 10_000) return `${(v / 1_000).toFixed(1)}k`;
  return v.toLocaleString('en-US');
}

export function createArenaHud(container, callbacks) {
  container.innerHTML = '';

  // ---------- 1. Top Header (Track Badge + Utility Buttons) ----------
  const topBar = document.createElement('header');
  topBar.className = 'hud-top-bar';

  const badge = document.createElement('section');
  badge.className = 'hud-card hud-badge';
  badge.setAttribute('aria-label', 'Active Track Telemetry');
  badge.innerHTML = `
    <div class="hud-badge-kicker">
      <span>LEONIDA V3 · PRESET C</span>
      <span class="hud-status-pill" id="v3-status-pill" data-status="loading">
        <span class="hud-status-dot"></span>
        <span id="v3-status-text">BOOTING</span>
      </span>
    </div>
    <h1 class="hud-track-title">
      <span class="hud-track-accent-bar" id="v3-track-accent"></span>
      <span id="v3-track-name">Leonida V3 Studio Arena</span>
    </h1>
    <div class="hud-track-meta">
      <span class="hud-chip">Paradigm: <strong id="v3-track-paradigm">—</strong></span>
      <span class="hud-chip">Model: <strong id="v3-track-model">—</strong></span>
    </div>
    <div class="hud-technique" id="v3-track-tech">Clean-room 3-way paradigm × technique benchmark</div>
    <div class="hud-telemetry">
      <div class="hud-stat">
        <span class="hud-stat-label">FPS</span>
        <span class="hud-stat-val fps-good" id="v3-stat-fps">60</span>
      </div>
      <div class="hud-stat">
        <span class="hud-stat-label">TRIS</span>
        <span class="hud-stat-val" id="v3-stat-tris">0</span>
      </div>
      <div class="hud-stat">
        <span class="hud-stat-label">VERTS</span>
        <span class="hud-stat-val" id="v3-stat-verts">0</span>
      </div>
      <div class="hud-stat">
        <span class="hud-stat-label">CALLS</span>
        <span class="hud-stat-val" id="v3-stat-calls">0</span>
      </div>
      <div class="hud-stat">
        <span class="hud-stat-label">MATS</span>
        <span class="hud-stat-val" id="v3-stat-mats">0</span>
      </div>
    </div>
  `;

  const utils = document.createElement('nav');
  utils.className = 'hud-card hud-utils';
  utils.setAttribute('aria-label', 'Arena Utilities');

  const btnFx = document.createElement('button');
  btnFx.type = 'button';
  btnFx.className = 'hud-btn active';
  btnFx.textContent = 'FX ON';
  btnFx.title = 'Toggle Multi-Bounce GTAO + Filmic Finish (X)';
  btnFx.addEventListener('click', () => callbacks.onToggleFx());

  const btnRefs = document.createElement('button');
  btnRefs.type = 'button';
  btnRefs.className = 'hud-btn';
  btnRefs.textContent = 'REFS';
  btnRefs.title = 'Inspect V3 Clean-Room Lookdev Reference Ground Truth';
  btnRefs.addEventListener('click', () => openModal('refs'));

  const btnSpecs = document.createElement('button');
  btnSpecs.type = 'button';
  btnSpecs.className = 'hud-btn';
  btnSpecs.textContent = 'PAPERS';
  btnSpecs.title = 'Verified Academic Graphics Papers & Shader Registry';
  btnSpecs.addEventListener('click', () => openModal('papers'));

  const btnHudCollapse = document.createElement('button');
  btnHudCollapse.type = 'button';
  btnHudCollapse.className = 'hud-btn';
  btnHudCollapse.textContent = 'HUD';
  btnHudCollapse.title = 'Hide / Show HUD Chrome (H)';
  btnHudCollapse.addEventListener('click', () => toggleChromeCollapsed());

  utils.append(btnFx, btnRefs, btnSpecs, btnHudCollapse);
  topBar.append(badge, utils);

  // Corner restore pill (only shown when user clicks HUD / presses H interactively)
  const restorePill = document.createElement('button');
  restorePill.type = 'button';
  restorePill.className = 'hud-card hud-btn hud-restore-pill';
  restorePill.textContent = 'Show HUD (H)';
  restorePill.addEventListener('click', () => toggleChromeCollapsed(false));

  // ---------- 2. Standby / Pending Track Banner ----------
  const standby = document.createElement('aside');
  standby.className = 'hud-card hud-standby-banner';
  standby.innerHTML = `
    <h2 class="hud-standby-title" id="v3-standby-title">Track Build Pending</h2>
    <p class="hud-standby-text" id="v3-standby-text">
      This track module has not been published yet. Click reload once its build completes.
    </p>
    <div class="hud-standby-actions">
      <button type="button" class="hud-btn active" id="v3-standby-retry">Reload Track (?v=)</button>
      <button type="button" class="hud-btn" id="v3-standby-refs">Inspect V3 Refs</button>
    </div>
  `;

  // ---------- 3. Bottom Control Dock (Tracks + Lookdev + 6-View Cameras) ----------
  const bottomDock = document.createElement('footer');
  bottomDock.className = 'hud-bottom-dock';

  const rowTop = document.createElement('div');
  rowTop.className = 'hud-dock-row';

  // Tracks Group
  const trackGroup = document.createElement('div');
  trackGroup.className = 'hud-card hud-dock-group';
  const trackLabel = document.createElement('span');
  trackLabel.className = 'hud-dock-label';
  trackLabel.textContent = 'Tracks';
  trackGroup.appendChild(trackLabel);

  const trackButtons = new Map();
  TRACKS.forEach((t, idx) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'hud-btn';
    b.dataset.trackId = t.id;
    b.title = `${t.name} — ${t.paradigm} (${idx + 1})`;
    b.innerHTML = `<span class="hud-track-dot" style="background:${t.accent}"></span>${escapeHtml(t.shortLabel)}`;
    b.addEventListener('click', () => callbacks.onSelectTrack(t.id, { forceReload: false }));
    trackGroup.appendChild(b);
    trackButtons.set(t.id, b);
  });

  const btnReloadTrack = document.createElement('button');
  btnReloadTrack.type = 'button';
  btnReloadTrack.className = 'hud-btn hud-btn-icon';
  btnReloadTrack.textContent = '↻';
  btnReloadTrack.title = 'Reload Active Track with Cache Bust (?v=)';
  btnReloadTrack.addEventListener('click', () => callbacks.onReloadTrack());
  trackGroup.appendChild(btnReloadTrack);

  // Lookdev Group
  const lookdevGroup = document.createElement('div');
  lookdevGroup.className = 'hud-card hud-dock-group';
  const lookdevLabel = document.createElement('span');
  lookdevLabel.className = 'hud-dock-label';
  lookdevLabel.textContent = 'Lookdev';
  lookdevGroup.appendChild(lookdevLabel);

  const lookdevButtons = new Map();
  LOOKDEV_MODES.forEach((m) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'hud-btn';
    b.dataset.modeId = m.id;
    b.textContent = m.shortLabel;
    b.title = `${m.label} (${m.hotkey}) — ${m.description}`;
    b.addEventListener('click', () => callbacks.onSelectLookdev(m.id));
    lookdevGroup.appendChild(b);
    lookdevButtons.set(m.id, b);
  });

  rowTop.append(trackGroup, lookdevGroup);

  // Camera Presets Row
  const rowBottom = document.createElement('div');
  rowBottom.className = 'hud-dock-row';

  const camGroup = document.createElement('div');
  camGroup.className = 'hud-card hud-dock-group';
  const camLabel = document.createElement('span');
  camLabel.className = 'hud-dock-label';
  camLabel.textContent = '6-View';
  camGroup.appendChild(camLabel);

  const camButtons = new Map();
  CAMERA_PRESET_ORDER.forEach((presetKey) => {
    const preset = CAMERA_PRESETS[presetKey];
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'hud-btn';
    b.dataset.camId = preset.id;
    b.innerHTML = `<span class="lbl-full">${escapeHtml(preset.label)}</span><span class="lbl-short">${escapeHtml(preset.shortLabel)}</span>`;
    b.title = `Camera Preset: ${preset.label}`;
    b.addEventListener('click', () => callbacks.onSelectCamera(preset.id, false));
    camGroup.appendChild(b);
    camButtons.set(preset.id, b);
  });

  const btnShowcase = document.createElement('button');
  btnShowcase.type = 'button';
  btnShowcase.className = 'hud-btn';
  btnShowcase.textContent = '20s Cut';
  btnShowcase.title = '20-Second Cinematic Showcase Camera Cut (for Omni V2V Capture)';
  btnShowcase.addEventListener('click', () => callbacks.onToggleShowcaseCut());
  camGroup.appendChild(btnShowcase);

  rowBottom.append(camGroup);
  bottomDock.append(rowTop, rowBottom);

  // ---------- 4. Modals (REFS + SPECS/PAPERS) ----------
  const modalBackdrop = document.createElement('div');
  modalBackdrop.className = 'hud-modal-backdrop';
  modalBackdrop.innerHTML = `
    <div class="hud-modal" role="dialog" aria-modal="true" aria-labelledby="v3-modal-title">
      <div class="hud-modal-header">
        <h2 id="v3-modal-title">Reference</h2>
        <button type="button" class="hud-btn" id="v3-modal-close">Close (Esc)</button>
      </div>
      <div class="hud-modal-body" id="v3-modal-body"></div>
    </div>
  `;

  container.append(topBar, restorePill, standby, bottomDock, modalBackdrop);

  // Wire internal modal & standby elements
  const elStatusPill = badge.querySelector('#v3-status-pill');
  const elStatusText = badge.querySelector('#v3-status-text');
  const elTrackAccent = badge.querySelector('#v3-track-accent');
  const elTrackName = badge.querySelector('#v3-track-name');
  const elTrackParadigm = badge.querySelector('#v3-track-paradigm');
  const elTrackModel = badge.querySelector('#v3-track-model');
  const elTrackTech = badge.querySelector('#v3-track-tech');

  const elStatFps = badge.querySelector('#v3-stat-fps');
  const elStatTris = badge.querySelector('#v3-stat-tris');
  const elStatVerts = badge.querySelector('#v3-stat-verts');
  const elStatCalls = badge.querySelector('#v3-stat-calls');
  const elStatMats = badge.querySelector('#v3-stat-mats');

  const elStandbyTitle = standby.querySelector('#v3-standby-title');
  const elStandbyText = standby.querySelector('#v3-standby-text');
  standby.querySelector('#v3-standby-retry').addEventListener('click', () => callbacks.onReloadTrack());
  standby.querySelector('#v3-standby-refs').addEventListener('click', () => openModal('refs'));

  const elModalTitle = modalBackdrop.querySelector('#v3-modal-title');
  const elModalBody = modalBackdrop.querySelector('#v3-modal-body');
  modalBackdrop.querySelector('#v3-modal-close').addEventListener('click', closeModal);
  modalBackdrop.addEventListener('click', (e) => {
    if (e.target === modalBackdrop) closeModal();
  });

  let activeModal = null;

  function openModal(kind) {
    if (activeModal === kind) {
      closeModal();
      return;
    }
    activeModal = kind;
    btnRefs.classList.toggle('active', kind === 'refs');
    btnSpecs.classList.toggle('active', kind === 'papers');

    if (kind === 'refs') {
      elModalTitle.textContent = 'Leonida V3 — Shared Clean-Room Lookdev Ground Truth';
      elModalBody.innerHTML = `
        <div class="specs-banner">
          All 3 Preset C benchmark tracks target the exact same clean-room V3 reference images below.
          Character ground-truth coordinates: <code>Y = [0.000m .. 1.680m]</code>, facing <code>+Z</code>, zero neck grafting.
        </div>
        <div class="refs-grid">
          ${REFERENCE_IMAGES.map(
            (r) => `
              <article class="ref-card">
                <img src="${escapeHtml(r.path)}" alt="${escapeHtml(r.title)}" loading="lazy" />
                <div class="ref-card-info">
                  <div class="ref-card-title">${escapeHtml(r.title)}</div>
                  <div class="ref-card-meta">${escapeHtml(r.meta)}</div>
                </div>
              </article>
            `
          ).join('')}
        </div>
      `;
    } else {
      elModalTitle.textContent = `Leonida V3 — Academic Shader Suite & Benchmark Specs (v${ARENA_VERSION})`;
      elModalBody.innerHTML = `
        <div class="specs-banner">
          <strong>Pipeline:</strong> WebGL2 · Three.js r174 · <code>AgXToneMapping</code> · 4× MSAA HDR Composer ·
          16× Anisotropy · Procedural HDR Softbox PMREM · Deterministic QA API <code>window.__LEONIDA_V3__</code><br />
          <strong>Hotkeys:</strong> <code>1–3</code> Tracks · <code>Q/W/E/R/T/Y</code> Lookdev · <code>X</code> Toggle FX ·
          <code>Space</code> Turntable · <code>H</code> Hide HUD
        </div>
        <div class="papers-list">
          ${ACADEMIC_PAPERS.map(
            (p) => `
              <article class="paper-item">
                <div class="paper-tag">${escapeHtml(p.tag)}</div>
                <div class="paper-cite">${escapeHtml(p.citation)}</div>
                <div class="paper-impl">${escapeHtml(p.impl)}</div>
              </article>
            `
          ).join('')}
        </div>
      `;
    }
    modalBackdrop.classList.add('open');
  }

  function closeModal() {
    activeModal = null;
    modalBackdrop.classList.remove('open');
    btnRefs.classList.remove('active');
    btnSpecs.classList.remove('active');
  }

  let chromeCollapsed = false;
  function toggleChromeCollapsed(forceState) {
    chromeCollapsed = typeof forceState === 'boolean' ? forceState : !chromeCollapsed;
    container.classList.toggle('hud-chrome-collapsed', chromeCollapsed);
    if (chromeCollapsed) closeModal();
  }

  function setVisible(visible) {
    container.classList.toggle('hud-hidden', !visible);
    if (!visible) closeModal();
  }

  function updateState(state) {
    const cfg = TRACKS.find((t) => t.id === state.activeTrack) || TRACKS[0];
    const meta = state.trackMeta || {};

    elTrackAccent.style.background = cfg?.accent || '#22d3ee';
    elTrackName.textContent = meta.name || cfg?.name || 'Leonida V3 Studio Arena';
    elTrackParadigm.textContent = meta.paradigm || cfg?.paradigm || '—';
    elTrackModel.textContent = meta.model || cfg?.model || '—';
    elTrackTech.textContent = meta.technique || cfg?.technique || '—';

    const status = state.trackStatus || 'pending';
    elStatusPill.dataset.status = status;
    elStatusText.textContent =
      status === 'ready'
        ? 'READY'
        : status === 'loading'
          ? 'LOADING'
          : status === 'standby'
            ? 'STUDIO'
            : status === 'error'
              ? 'ERROR'
              : 'PENDING';

    // Standby banner visibility
    const showStandby = status === 'pending' || status === 'error';
    standby.classList.toggle('visible', showStandby);
    if (showStandby) {
      elStandbyTitle.textContent =
        status === 'error' ? `${cfg?.name || 'Track'} — Load Error` : `${cfg?.name || 'Track'} — Awaiting Build`;
      elStandbyText.textContent =
        state.standbyMessage ||
        `Module ${cfg?.modulePath || ''} is not available yet. Once the track finishes building, press Reload Track (?v=) to mount it live.`;
    }

    // Active button states
    trackButtons.forEach((btn, id) => {
      btn.classList.toggle('active', id === state.activeTrack);
    });
    lookdevButtons.forEach((btn, id) => {
      btn.classList.toggle('active', id === state.lookdevMode);
    });
    camButtons.forEach((btn, id) => {
      btn.classList.toggle('active', id === state.cameraPreset && !state.showcaseCut);
    });
    btnShowcase.classList.toggle('active-warm', Boolean(state.showcaseCut));

    btnFx.classList.toggle('active', Boolean(state.fxEnabled));
    btnFx.textContent = state.fxEnabled ? 'FX ON' : 'FX OFF';
  }

  function updateTelemetry(stats) {
    const fps = Math.round(stats.fps || 0);
    elStatFps.textContent = String(fps);
    elStatFps.classList.toggle('fps-good', fps >= 55);
    elStatFps.classList.toggle('fps-mid', fps > 0 && fps < 55);

    elStatTris.textContent = formatCompact(stats.triangles);
    elStatVerts.textContent = formatCompact(stats.vertices);
    elStatCalls.textContent = String(stats.drawCalls || 0);
    elStatMats.textContent = String(stats.materials || 0);
  }

  return {
    updateState,
    updateTelemetry,
    setVisible,
    toggleChromeCollapsed,
    openModal,
    closeModal,
    isModalOpen: () => activeModal !== null,
  };
}
