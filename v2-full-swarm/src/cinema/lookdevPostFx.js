/**
 * Leonida v2 — Pass 5 AAA Lookdev Post-Processing & Texture Filtering Utilities
 * - CleanGTAOPass: Real-time Ground-Truth Ambient Occlusion (Jimenez et al., SIGGRAPH 2016)
 *   safely filtering out transparent meshes, EyeCornea, alpha-cutout hair/palm cards,
 *   ShadowMaterial overlays, BackSide sky domes, and planar Reflector water planes.
 * - FilmicFinishShader: Post-OutputPass 35mm cinema finish (CAS-inspired 5-tap micro-sharpen,
 *   S-curve contrast, 35mm sensor micro-grain, subtle lens vignette & edge chromatic dispersion).
 * - applyGlobalAnisotropy: Global 16x anisotropic filtering sweeper across scene PBR textures.
 */

import * as THREE from 'three';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';

export const GTAO_AO_PARAMS = Object.freeze({
  radius: 0.22,
  distanceExponent: 1.8,
  thickness: 0.65,
  distanceFallOff: 1.0,
  scale: 1.0,
  samples: 12,
});

export const GTAO_PD_PARAMS = Object.freeze({
  lumaPhi: 10,
  depthPhi: 2,
  normalPhi: 3,
  radius: 4,
  radiusExponent: 1,
  rings: 2,
  samples: 12,
});

const SKIP_NAME_RE = /(cornea|reflector|puddle|skydome|sky_dome|shadowplane|shadow_plane|headlightspill)/i;

function isMaterialSkippedByGtao(mat) {
  if (!mat) return true;
  if (mat.transparent) return true;
  if (mat.depthWrite === false) return true;
  if (mat.isShadowMaterial) return true;
  if (mat.side === THREE.BackSide) return true;
  // overrideMaterial (MeshNormalMaterial) lacks alphaMap/alphaTest, so cutout cards
  // (feathered hair strands, palm fronds) would become solid dark quads in the GBuffer.
  if ((mat.alphaTest && mat.alphaTest > 0.01) || Boolean(mat.alphaMap)) return true;
  return false;
}

function shouldSkipObjectInGtao(object) {
  if (object.isPoints || object.isLine || object.isLine2 || object.isSprite) {
    return true;
  }
  if (!object.isMesh) {
    return false;
  }
  if (object.userData && object.userData.ignoreGTAO) {
    return true;
  }
  if (object.isReflector || object.constructor?.name === 'Reflector') {
    return true;
  }
  if (object.name && SKIP_NAME_RE.test(object.name)) {
    return true;
  }

  const mats = Array.isArray(object.material) ? object.material : [object.material];
  if (mats.length === 0) return true;

  for (let i = 0; i < mats.length; i += 1) {
    if (!isMaterialSkippedByGtao(mats[i])) {
      return false;
    }
  }
  return true;
}

/**
 * Cleanly subclassed GTAOPass that avoids double-rendering Reflector mirrors,
 * avoids opaque-quad occlusion from alpha-cutout hair/palm cards & transparent corneas,
 * and keeps neutral GBuffer background normals across Cream Studio & Vice Dusk modes.
 */
export class CleanGTAOPass extends GTAOPass {
  constructor(scene, camera, width = 1280, height = 800, parameters, aoParameters, pdParameters) {
    super(scene, camera, width, height, parameters, aoParameters, pdParameters);
    this.output = GTAOPass.OUTPUT.Default;
    this._maxDimension = 1920;
  }

  setSize(width, height) {
    let w = Math.max(1, Math.round(width));
    let h = Math.max(1, Math.round(height));
    if (w > this._maxDimension || h > this._maxDimension) {
      const ratio = this._maxDimension / Math.max(w, h);
      w = Math.max(1, Math.round(w * ratio));
      h = Math.max(1, Math.round(h * ratio));
    }
    super.setSize(w, h);
  }

  _overrideVisibility() {
    const cache = this._visibilityCache;
    cache.length = 0;

    this.scene.traverseVisible((object) => {
      if (shouldSkipObjectInGtao(object)) {
        object.visible = false;
        cache.push(object);
      }
    });
  }

  _renderOverride(renderer, overrideMaterial, renderTarget, clearColor, clearAlpha) {
    const prevBackground = this.scene.background;
    const prevFog = this.scene.fog;
    this.scene.background = null;
    this.scene.fog = null;
    try {
      super._renderOverride(renderer, overrideMaterial, renderTarget, clearColor, clearAlpha);
    } finally {
      this.scene.background = prevBackground;
      this.scene.fog = prevFog;
    }
  }
}

/**
 * 35mm Filmic Finish Post-Process Shader (runs strictly AFTER OutputPass on AgX sRGB buffer).
 * - Contrast-adaptive 5-tap micro-sharpen (enhances 4K pores, denim twill & leather without silhouette halos)
 * - Subtle S-curve contrast & clean black-point polish
 * - Delicate zero-mean 35mm sensor micro-grain (eliminates 8-bit sky/skin banding)
 * - Optical lens vignette & subtle peripheral edge chromatic dispersion (VICE_NEON only)
 */
export const FilmicFinishShader = {
  name: 'LeonidaFilmicFinishShader',
  uniforms: {
    tDiffuse: { value: null },
    uResolution: { value: new THREE.Vector2(1280, 800) },
    uSharpen: { value: 0.14 },
    uContrast: { value: 1.035 },
    uGrain: { value: 0.010 },
    uVignette: { value: 0.16 },
    uChroma: { value: 0.00038 },
    uTime: { value: 0.0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uResolution;
    uniform float uSharpen;
    uniform float uContrast;
    uniform float uGrain;
    uniform float uVignette;
    uniform float uChroma;
    uniform float uTime;

    varying vec2 vUv;

    float hash12(vec2 p) {
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    vec3 sampleWithEdgeChroma(vec2 uv) {
      vec3 res = texture2D(tDiffuse, uv).rgb;
      if (uChroma > 0.00001) {
        vec2 centered = uv - 0.5;
        float r2 = dot(centered, centered);
        vec2 offset = centered * (r2 * uChroma * 4.0);
        float r = texture2D(tDiffuse, clamp(uv + offset, 0.0, 1.0)).r;
        float b = texture2D(tDiffuse, clamp(uv - offset, 0.0, 1.0)).b;
        res = vec3(r, res.g, b);
      }
      return res;
    }

    void main() {
      vec2 texel = 1.0 / max(uResolution, vec2(1.0));
      vec4 baseSample = texture2D(tDiffuse, vUv);
      vec3 c = sampleWithEdgeChroma(vUv);

      // 1. Contrast-Adaptive 5-tap micro-sharpen (suppresses haloing on sharp silhouette jumps)
      vec3 col = c;
      if (uSharpen > 0.0001) {
        vec3 n = texture2D(tDiffuse, vUv + vec2(0.0,  texel.y)).rgb;
        vec3 s = texture2D(tDiffuse, vUv + vec2(0.0, -texel.y)).rgb;
        vec3 e = texture2D(tDiffuse, vUv + vec2( texel.x, 0.0)).rgb;
        vec3 w = texture2D(tDiffuse, vUv + vec2(-texel.x, 0.0)).rgb;

        vec3 minRGB = min(c, min(min(n, s), min(e, w)));
        vec3 maxRGB = max(c, max(max(n, s), max(e, w)));
        vec3 avgN = 0.25 * (n + s + e + w);

        float localContrast = max(maxRGB.r - minRGB.r, max(maxRGB.g - minRGB.g, maxRGB.b - minRGB.b));
        float antiRing = 1.0 - smoothstep(0.16, 0.52, localContrast);
        vec3 sharp = c + (c - avgN) * (uSharpen * 2.2 * antiRing);
        col = clamp(sharp, minRGB * 0.96, maxRGB * 1.04);
      }

      // 2. Subtle hue-preserving S-curve contrast & clean black-point polish
      if (abs(uContrast - 1.0) > 0.0001) {
        vec3 clamped = clamp(col, 0.0, 1.0);
        vec3 sCurve = clamped * clamped * (3.0 - 2.0 * clamped);
        float cAmt = clamp(uContrast - 1.0, 0.0, 0.25);
        vec3 pivoted = clamp((clamped - 0.5) * uContrast + 0.5, 0.0, 1.0);
        col = mix(pivoted, mix(clamped, sCurve, cAmt * 2.4), 0.38);
      }

      // 3. Gentle optical lens vignette
      if (uVignette > 0.0001) {
        vec2 d = (vUv - 0.5) * vec2(1.08, 1.0);
        float vig = 1.0 - smoothstep(0.24, 0.92, dot(d, d)) * uVignette;
        col *= vig;
      }

      // 4. Organic triangular-PDF 35mm sensor micro-grain (eliminates 8-bit banding)
      if (uGrain > 0.0001) {
        float tSeed = fract(uTime * 17.31) * 100.0;
        vec2 px = gl_FragCoord.xy;
        float n1 = hash12(px + vec2(tSeed, tSeed * 1.37));
        float n2 = hash12(px + vec2(tSeed * 0.71 + 19.4, tSeed * 2.13 + 7.2));
        float triNoise = (n1 + n2 - 1.0);
        float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
        float grainMask = 1.0 - 0.42 * luma * luma;
        col += vec3(triNoise * uGrain * grainMask);
      }

      gl_FragColor = vec4(clamp(col, 0.0, 1.0), baseSample.a);
    }
  `,
};

const PBR_TEXTURE_SLOTS = [
  'map',
  'normalMap',
  'roughnessMap',
  'metalnessMap',
  'aoMap',
  'clearcoatNormalMap',
  'emissiveMap',
  'sheenColorMap',
  'sheenRoughnessMap',
  'bumpMap',
  'clearcoatMap',
  'clearcoatRoughnessMap',
  'specularIntensityMap',
  'specularColorMap',
  'iridescenceMap',
  'iridescenceThicknessMap',
];

function isEligibleForAnisotropy(tex) {
  if (!tex || !tex.isTexture) return false;
  if (
    tex.isDataTexture ||
    tex.isRenderTargetTexture ||
    tex.isFramebufferTexture ||
    tex.isCubeTexture ||
    tex.isDepthTexture ||
    tex.isCompressedArrayTexture
  ) {
    return false;
  }
  // Skip non-mipmapped lookup tables (e.g., BRDF / pre-integrated LUTs)
  if (tex.generateMipmaps === false) return false;
  if (tex.minFilter === THREE.NearestFilter || tex.minFilter === THREE.LinearFilter) {
    return false;
  }
  return true;
}

/**
 * Traverses a Three.js scene/object graph and upgrades every eligible PBR texture
 * to max supported anisotropic filtering (up to 16x), preventing blurry grazing mipmaps.
 */
export function applyGlobalAnisotropy(rootObject, maxAnisotropy = 16) {
  const targetAniso = Math.min(16, Math.max(1, Math.floor(maxAnisotropy || 1)));
  const visited = new Set();
  let upgradedCount = 0;

  if (!rootObject) {
    return { upgradedCount: 0, anisotropy: targetAniso };
  }

  rootObject.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (let m = 0; m < mats.length; m += 1) {
      const mat = mats[m];
      if (!mat) continue;
      for (let s = 0; s < PBR_TEXTURE_SLOTS.length; s += 1) {
        const tex = mat[PBR_TEXTURE_SLOTS[s]];
        if (!tex || visited.has(tex)) continue;
        visited.add(tex);
        if (!isEligibleForAnisotropy(tex)) continue;
        if (tex.anisotropy !== targetAniso) {
          tex.anisotropy = targetAniso;
          tex.needsUpdate = true;
          upgradedCount += 1;
        }
      }
    }
  });

  return { upgradedCount, anisotropy: targetAniso };
}
