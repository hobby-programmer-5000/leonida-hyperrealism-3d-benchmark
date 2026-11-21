/**
 * Leonida v2 — Locked Shared Anatomical, View Mode & Camera Configuration
 * Single source of truth imported by character, shaders, world, cinema, and main modules.
 */

export const ANATOMY_CONFIG = {
  totalHeight: 1.68,
  groundY: 0.0,
  ankleY: 0.11,
  kneeY: 0.47,
  crotchY: 0.79,
  pelvisY: 0.89,
  waistY: 1.04,
  chestY: 1.24,
  shoulderY: 1.375,
  neckBaseY: 1.415,
  neckSeamY: 1.465,
  neckSeamCenter: [0.0, 1.465, -0.006],
  neckSeamRx: 0.0475,
  neckSeamRz: 0.0505,
  headPivot: [0.0, 1.485, -0.006],
  headCenterY: 1.560,
  eyeY: 1.576,
  crownY: 1.680,
  eyeLookTargetDefault: [0.0, 1.56, 2.5],
  bounds: { minY: 0.0, maxY: 1.72, radius: 0.45 },
};

export const VIEW_MODES = {
  VICE_NEON: 'VICE_NEON',
  CREAM_STUDIO: 'CREAM_STUDIO',
  CLAY: 'CLAY',
  WIREFRAME: 'WIREFRAME',
  SSS_INSPECTOR: 'SSS_INSPECTOR',
};

export const VIEW_MODE_META = {
  VICE_NEON: {
    id: 'VICE_NEON',
    label: 'Vice Dusk',
    shortLabel: 'Vice',
    lightTheme: false,
    bloomStrength: 0.22,
    bloomThreshold: 1.04,
    bloomRadius: 0.40,
    exposure: 1.04,
    gtaoEnabled: true,
    gtaoBlendIntensity: 0.68,
    filmic: {
      sharpen: 0.14,
      contrast: 1.035,
      grain: 0.010,
      vignette: 0.16,
      chroma: 0.00038,
    },
  },
  CREAM_STUDIO: {
    id: 'CREAM_STUDIO',
    label: 'Cream Studio',
    shortLabel: 'Studio',
    lightTheme: true,
    bloomStrength: 0.0,
    bloomThreshold: 1.2,
    bloomRadius: 0.2,
    exposure: 1.02,
    gtaoEnabled: true,
    gtaoBlendIntensity: 0.58,
    filmic: {
      sharpen: 0.14,
      contrast: 1.015,
      grain: 0.004,
      vignette: 0.02,
      chroma: 0.0,
    },
  },
  CLAY: {
    id: 'CLAY',
    label: 'Sculpt Clay',
    shortLabel: 'Clay',
    lightTheme: false,
    bloomStrength: 0.0,
    bloomThreshold: 1.2,
    bloomRadius: 0.2,
    exposure: 1.02,
    gtaoEnabled: true,
    gtaoBlendIntensity: 0.85,
    filmic: {
      sharpen: 0.14,
      contrast: 1.03,
      grain: 0.004,
      vignette: 0.08,
      chroma: 0.0,
    },
  },
  WIREFRAME: {
    id: 'WIREFRAME',
    label: 'Topology',
    shortLabel: 'Wire',
    lightTheme: false,
    bloomStrength: 0.14,
    bloomThreshold: 0.98,
    bloomRadius: 0.30,
    exposure: 1.0,
    gtaoEnabled: false,
    gtaoBlendIntensity: 0.0,
    filmic: {
      sharpen: 0.10,
      contrast: 1.0,
      grain: 0.0,
      vignette: 0.0,
      chroma: 0.0,
    },
  },
  SSS_INSPECTOR: {
    id: 'SSS_INSPECTOR',
    label: 'Skin SSS',
    shortLabel: 'SSS',
    lightTheme: false,
    bloomStrength: 0.12,
    bloomThreshold: 0.98,
    bloomRadius: 0.35,
    exposure: 1.0,
    gtaoEnabled: false,
    gtaoBlendIntensity: 0.0,
    filmic: {
      sharpen: 0.12,
      contrast: 1.02,
      grain: 0.003,
      vignette: 0.06,
      chroma: 0.0,
    },
  },
};

export const CHARACTER_MODELS = {
  procedural:   { id: 'procedural',   label: 'v2 Procedural',         shortLabel: 'v2 Proc',    url: null },
  hunyuan:      { id: 'hunyuan',      label: 'Hunyuan3D Omni PBR',    shortLabel: 'Hunyuan',    url: './assets/models/leonida_hunyuan_blender_pbr.glb?v=10' },
  mpfb2_photo:  { id: 'mpfb2_photo',  label: 'MPFB2 Photo (A)',       shortLabel: 'MPFB2 A',    url: './assets/models/leonida_mpfb2_photoreal.glb?v=7' },
  super_hybrid: { id: 'super_hybrid', label: 'Omni-Baked Hybrid (B)', shortLabel: 'Hybrid B ★', url: './assets/models/leonida_super_hybrid_blender.glb?v=10' },
  mpfb2:        { id: 'mpfb2',        label: 'MPFB2 CC0',             shortLabel: 'MPFB2',      url: './assets/models/leonida_mpfb2_blender.glb?v=7' },
};

export const CAMERA_PRESETS = {
  FULL_BODY:    { id: 'FULL_BODY',    label: 'Full Body',         position: [0.14, 0.96, 3.05],  target: [0.0, 0.86, 0.0],   fov: 36 },
  PORTRAIT:     { id: 'PORTRAIT',     label: 'Portrait Front',    position: [0.0, 1.56, 0.68],   target: [0.0, 1.545, 0.01], fov: 30 },
  PORTRAIT_34:  { id: 'PORTRAIT_34',  label: 'Portrait 3/4',      position: [0.42, 1.56, 0.56],  target: [0.0, 1.545, 0.01], fov: 30 },
  LOW_ANGLE:    { id: 'LOW_ANGLE',    label: 'Ocean Drive Hero',  position: [-0.86, 0.56, 2.92], target: [0.16, 0.92, -0.2], fov: 40 },
  SIDE_REAR_34: { id: 'SIDE_REAR_34', label: '3/4 Turnaround',    position: [2.10, 1.04, -1.95], target: [0.0, 0.88, 0.0],   fov: 36 },
  TURNTABLE:    { id: 'TURNTABLE',    label: '360° Turntable',    position: [0.0, 0.96, 3.05],   target: [0.0, 0.86, 0.0],   fov: 36 },
  CINEMATIC_26S:{ id: 'CINEMATIC_26S',label: '26s Trailer Cut',   position: [0.45, 0.95, 3.25],  target: [0.0, 0.90, 0.0],   fov: 36 },
};

export const REFERENCE_SHEETS = [
  {
    id: 'ref_01',
    label: '01 Studio Turnaround',
    shortLabel: '01 Turnaround',
    src: './assets/refs/ref_01_studio_turnaround.png',
    recommendedMode: VIEW_MODES.CREAM_STUDIO,
    recommendedPreset: 'FULL_BODY',
  },
  {
    id: 'ref_02',
    label: '02 Portrait Study',
    shortLabel: '02 Portrait',
    src: './assets/refs/ref_02_portrait_closeup.png',
    recommendedMode: VIEW_MODES.CREAM_STUDIO,
    recommendedPreset: 'PORTRAIT_34',
  },
  {
    id: 'ref_03',
    label: '03 Ocean Drive Dusk',
    shortLabel: '03 Vice Dusk',
    src: './assets/refs/ref_03_miami_dusk_scene.png',
    recommendedMode: VIEW_MODES.VICE_NEON,
    recommendedPreset: 'FULL_BODY',
  },
];

export const SHOWCASE_DURATION_SEC = 26.0;
