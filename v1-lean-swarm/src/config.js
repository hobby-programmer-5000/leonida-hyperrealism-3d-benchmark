export const ANATOMY_CONFIG = {
  totalHeight: 1.68,
  groundY: 0.0,
  pelvisY: 0.90,
  waistY: 1.05,
  chestY: 1.24,
  shoulderY: 1.38,
  neckBaseY: 1.43,
  headCenterY: 1.56,
  eyeY: 1.575,
  eyeLookTargetDefault: [0.0, 1.55, 2.5],
  bounds: { minY: 0.0, maxY: 1.72, radius: 0.42 },
};

export const VIEW_MODES = {
  VICE_NEON: 'VICE_NEON',
  CREAM_STUDIO: 'CREAM_STUDIO',
  CLAY: 'CLAY',
  WIREFRAME: 'WIREFRAME',
  SSS_INSPECTOR: 'SSS_INSPECTOR',
};

export const CAMERA_PRESETS = {
  FULL_BODY: {
    id: 'FULL_BODY',
    label: 'Full Body',
    position: [0.20, 0.94, 3.12],
    target: [0.0, 0.85, 0.0],
    fov: 38,
  },
  PORTRAIT: {
    id: 'PORTRAIT',
    label: 'Portrait Close-Up',
    position: [0.18, 1.54, 0.78],
    target: [0.0, 1.52, 0.02],
    fov: 32,
  },
  LOW_ANGLE: {
    id: 'LOW_ANGLE',
    label: 'Vice City Hero',
    position: [-0.85, 0.48, 2.45],
    target: [0.05, 0.96, 0.0],
    fov: 42,
  },
  SIDE_REAR_34: {
    id: 'SIDE_REAR_34',
    label: '3/4 Turnaround',
    position: [2.18, 1.06, -1.98],
    target: [0.0, 0.80, 0.0],
    fov: 38,
  },
  TURNTABLE: {
    id: 'TURNTABLE',
    label: '360° Turntable',
    position: [0.0, 1.00, 3.08],
    target: [0.0, 0.80, 0.0],
    fov: 38,
  },
  CINEMATIC_26S: {
    id: 'CINEMATIC_26S',
    label: '26s Trailer Cut',
    position: [0.45, 0.95, 3.2],
    target: [0.0, 0.95, 0.0],
    fov: 38,
  },
};

export const SHOWCASE_DURATION_SEC = 26.0;
