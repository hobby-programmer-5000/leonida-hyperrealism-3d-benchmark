/**
 * Leonida V3 — Preset C Benchmark Configuration, Camera Presets, Lookdev Registry & Academic Citations
 * Strict Gate 0 Clean-Room Compliance — Original Fictional Character "Leonida"
 */

export const ARENA_VERSION = '3.0.0';

export const CHARACTER_METRICS = Object.freeze({
  height: 1.68,
  groundY: 0.0,
  pelvisY: 0.89,
  waistY: 1.035,
  neckBaseY: 1.40,
  eyeLineY: 1.568,
  facingAxis: '+Z',
});

export const TRACKS = Object.freeze([
  {
    id: 'track1',
    aliases: ['track1', 'track1-carbon', 'carbon'],
    dir: 'tracks/track1-carbon',
    modulePath: './tracks/track1-carbon/index.js',
    baseUrl: './tracks/track1-carbon',
    shortLabel: 'T1 · Carbon',
    name: 'Track 1: One-Shot Carbon',
    paradigm: 'One-Shot Frontier',
    model: 'Gemini 4 Carbon (High)',
    technique: 'Zero-Shot Master Prompt · Watertight Procedural/Sculpt + PBR',
    accent: '#f59e0b',
  },
  {
    id: 'track2',
    aliases: ['track2', 'track2-argon', 'argon'],
    dir: 'tracks/track2-argon',
    modulePath: './tracks/track2-argon/index.js',
    baseUrl: './tracks/track2-argon',
    shortLabel: 'T2 · Argon',
    name: 'Track 2: Orchestration Argon',
    paradigm: 'Orchestrated Pipeline',
    model: 'Gemini 4 Argon (High)',
    technique: 'Staged Orchestration · Multi-View Projection & Texture Baking',
    accent: '#a855f7',
  },
  {
    id: 'track3',
    aliases: ['track3', 'track3-neon', 'neon'],
    dir: 'tracks/track3-neon',
    modulePath: './tracks/track3-neon/index.js',
    baseUrl: './tracks/track3-neon',
    shortLabel: 'T3 · Neon',
    name: 'Track 3: Clean-Room Swarm Neon',
    paradigm: 'Clean-Room Multi-Agent Swarm',
    model: 'Gemini 4 Neon',
    technique: 'MPFB2 CC0 Watertight Base + Sculpted Braids/Wardrobe + 3-View PBR',
    accent: '#22d3ee',
  },
]);

export function resolveTrackConfig(idOrAlias) {
  if (!idOrAlias) return null;
  const key = String(idOrAlias).trim().toLowerCase();
  return TRACKS.find((t) => t.id === key || t.aliases.includes(key)) || null;
}

export const LOOKDEV_MODES = Object.freeze([
  {
    id: 'CREAM_STUDIO',
    label: 'Cream Studio',
    shortLabel: 'Cream',
    hotkey: 'Q',
    description: 'Warm #EFE7DC seamless cyclorama matching v3_ref_01 & v3_ref_02 with neutral 3-point softbox key/fill + crisp rear rim.',
  },
  {
    id: 'NEUTRAL_GREY',
    label: 'Neutral Grey',
    shortLabel: 'Neutral',
    hotkey: 'W',
    description: '50% mid-grey Macbeth-style D65 calibration cyclorama for unbiased albedo and roughness evaluation.',
  },
  {
    id: 'MIAMI_DUSK',
    label: 'Miami Dusk',
    shortLabel: 'Dusk',
    hotkey: 'E',
    description: 'Golden-amber coastal sunset key with magenta/cyan twilight HDR softbox IBL matching v3_ref_03.',
  },
  {
    id: 'CLAY',
    label: 'Sculpt Clay',
    shortLabel: 'Clay',
    hotkey: 'R',
    description: 'Matte neutral sculpt clay with raking directional key light preserving micro-normal relief for pure 3D anatomy & fold inspection.',
  },
  {
    id: 'WIREFRAME',
    label: 'Wireframe',
    shortLabel: 'Wire',
    hotkey: 'T',
    description: 'Clean silhouette-occluded topology wireframe overlay over matte charcoal surface.',
  },
  {
    id: 'SSS_INSPECTOR',
    label: 'SSS Inspector',
    shortLabel: 'SSS',
    hotkey: 'Y',
    description: 'High-contrast backlit rim studio exposing Penner/Jimenez skin translucency and Marschner/Chiang hair TT/TRT transmission.',
  },
]);

export const CAMERA_PRESETS = Object.freeze({
  FRONT_FULL: {
    id: 'FRONT_FULL',
    label: 'Front 0°',
    shortLabel: 'Front',
    pos: [0.0, 0.94, 3.05],
    target: [0.0, 0.86, 0.0],
    fov: 36,
    turntable: false,
  },
  FRONT_34: {
    id: 'FRONT_34',
    label: '3/4 Front',
    shortLabel: '3/4',
    pos: [1.45, 0.96, 2.65],
    target: [0.0, 0.86, 0.0],
    fov: 36,
    turntable: false,
  },
  SIDE_90: {
    id: 'SIDE_90',
    label: 'Side 90°',
    shortLabel: 'Side',
    pos: [2.95, 0.94, 0.0],
    target: [0.0, 0.86, 0.0],
    fov: 36,
    turntable: false,
  },
  BACK_UPPER: {
    id: 'BACK_UPPER',
    label: '180° Back Neck',
    shortLabel: 'Back Top',
    pos: [0.0, 1.44, -1.00],
    target: [0.0, 1.42, 0.0],
    fov: 34,
    turntable: false,
  },
  BACK_LOWER: {
    id: 'BACK_LOWER',
    label: '180° Back Hips',
    shortLabel: 'Back Hips',
    pos: [0.0, 0.92, -1.28],
    target: [0.0, 0.90, 0.0],
    fov: 36,
    turntable: false,
  },
  PORTRAIT_MACRO: {
    id: 'PORTRAIT_MACRO',
    label: 'Portrait Macro',
    shortLabel: 'Macro',
    pos: [0.0, 1.54, 0.72],
    target: [0.0, 1.53, 0.0],
    fov: 30,
    turntable: false,
  },
  TURNTABLE: {
    id: 'TURNTABLE',
    label: '360° Turntable',
    shortLabel: '360°',
    pos: [0.0, 0.96, 2.95],
    target: [0.0, 0.88, 0.0],
    fov: 36,
    turntable: true,
    durationSec: 20.0,
  },
});

export const CAMERA_PRESET_ORDER = Object.freeze([
  'FRONT_FULL',
  'FRONT_34',
  'SIDE_90',
  'BACK_UPPER',
  'BACK_LOWER',
  'PORTRAIT_MACRO',
  'TURNTABLE',
]);

export const REFERENCE_IMAGES = Object.freeze([
  {
    id: 'ref01',
    title: 'v3_ref_01 — 3-Panel Studio Turnaround (0° / 90° / 180°)',
    path: './assets/refs_v3/v3_ref_01_turnaround_front_back.png',
    meta: '1376×768 · Warm Cream #EFE7DC Cyclorama · Symmetrical A-Pose · 1.680m Scale Ground Truth',
  },
  {
    id: 'ref02',
    title: 'v3_ref_02 — Shadowless Beauty Portrait Macro (0°)',
    path: './assets/refs_v3/v3_ref_02_portrait_macro.png',
    meta: '1024×1024 · IPD 175px · Neutral Albedo (<0.008 L/R Delta) · Pores, Freckles, Braids & Hoops',
  },
  {
    id: 'ref03',
    title: 'v3_ref_03 — Coastal Dusk Hero Lookdev Target',
    path: './assets/refs_v3/v3_ref_03_dusk_hero_lookdev.png',
    meta: '1376×768 · Golden-Amber Key + Magenta/Cyan Twilight Rim · Miami Dusk IBL & Showcase Target',
  },
]);

export const ACADEMIC_PAPERS = Object.freeze([
  {
    tag: 'Skin SSS LUT',
    citation: 'Penner, E., & Borshukov, G. (2011/2018). Pre-integrated skin shading. GPU Pro 2 / GPU Pro 360. CRC Press.',
    doi: '10.1201/9781351261524-5',
    impl: '256×256 curvature-indexed 6-Gaussian skin diffusion LUT + screen-space curvature estimation in shaders_v3.js.',
  },
  {
    tag: 'Multi-Gaussian SSS',
    citation: 'Jimenez, J., Zsolnai, K., Jarabo, A., et al. (2015). Separable subsurface scattering. Computer Graphics Forum, 34(6), 188–197.',
    doi: '10.1111/cgf.12529',
    impl: 'Multi-Gaussian skin diffusion weights & thin-tissue backlit hemoglobin transmission profile.',
  },
  {
    tag: 'Micro-Detail RNM',
    citation: 'Barré-Brisebois, C., & Hill, S. (2012). Blending in detail. Self Shadow.',
    doi: 'blog.selfshadow.com/publications/blending-in-detail/',
    impl: 'Exact Reoriented Normal Mapping (RNM) combining base baked normals with procedural pores, pebble leather, denim twill & cotton ribs.',
  },
  {
    tag: 'Anisotropic Hair',
    citation: 'Marschner, S. R., Jensen, H. W., et al. (2003). Light scattering from human hair fibers. ACM TOG, 22(3), 780–791.',
    doi: '10.1145/882262.882345',
    impl: 'Dual-lobe shifted R primary specular + TRT warm internal reflection + TT forward rim transmission.',
  },
  {
    tag: 'Production Hair',
    citation: 'Chiang, M. J.-Y., Bitterli, B., Tappan, C., & Burley, B. (2016). A practical and controllable hair and fur model for production path tracing. CGF, 35(2), 275–283.',
    doi: '10.1111/cgf.12830',
    impl: 'Artist-friendly albedo-driven melanin absorption tinting for espresso TRT & TT lobes with energy conservation.',
  },
  {
    tag: 'Multi-Scatter GGX',
    citation: 'Heitz, E., Hanika, J., d\'Eon, E., & Dachsbacher, C. (2016). Multiple-scattering microfacet BSDFs with the Smith model. ACM TOG, 35(4), 1–14.',
    doi: '10.1145/2897824.2925943',
    impl: 'Direct specular multiple-scattering compensation via directional albedo (1 + F0*(1/Ess - 1)) on leather, boots, skin & metals.',
  },
  {
    tag: 'Charlie Sheen BRDF',
    citation: 'Conty Estevez, A., & Kulla, C. (2017). Production friendly microfacet sheen BRDF. SIGGRAPH 2017 PBS Course.',
    doi: 'blog.selfshadow.com/publications/s2017-shading-course/',
    impl: 'Cylindrical-microfiber D_Charlie sheen with energy compensation for indigo denim twill & ribbed ivory cotton tank.',
  },
  {
    tag: 'Multi-Bounce GTAO',
    citation: 'Jimenez, J., Wu, X.-C., Pesce, A., & Jarabo, A. (2016). Practical realtime strategies for accurate indirect occlusion. SIGGRAPH 2016 PBS Course.',
    doi: 'activision.com/cdn/research/Practical_Real_Time_Strategies...',
    impl: 'CleanGTAOPass with alpha/cornea depth-halo exclusion, scene clip box, Poisson denoise & cubic albedo multi-bounce indirect occlusion.',
  },
]);
