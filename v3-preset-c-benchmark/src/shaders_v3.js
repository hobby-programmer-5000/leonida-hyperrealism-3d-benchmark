/**
 * Leonida V3 — Verified Academic Real-Time PBR Shader Suite & Multi-Bounce GTAO Pipeline
 * Grounded strictly in REFERENCES_V3.md:
 *  - Penner & Borshukov (2011/2018): Curvature-indexed 256x256 Pre-Integrated Skin SSS LUT
 *  - Jimenez et al. (2015): 6-Gaussian Skin Diffusion Profile & Backlit Thin-Tissue Scattering
 *  - Barré-Brisebois & Hill (2012): Exact Reoriented Normal Mapping (RNM) Micro-Detail Combiner
 *  - Marschner (2003) & Chiang et al. (2016): Dual-Lobe Anisotropic Hair Shading (R + TRT + TT)
 *  - Heitz et al. (2016): Smith Multiple-Scattering GGX Direct Energy Compensation
 *  - Conty Estevez & Kulla (2017): D_Charlie Microfiber Sheen for Denim & Ribbed Cotton
 *  - Jimenez et al. (2016): Multi-Bounce Albedo-Tinted GTAO (CleanGTAOPass — Zero Black Halo)
 */

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

// ============================================================================
// 1. Penner & Borshukov (2011/2018) + Jimenez et al. (2015) Pre-Integrated Skin SSS LUT
// ============================================================================

const SKIN_GAUSSIANS = [
  // { v: variance (mm^2), r, g, b } — d'Eon / Penner / Jimenez 6-Gaussian human dermis profile
  { v: 0.0064, r: 0.233, g: 0.455, b: 0.649 },
  { v: 0.0484, r: 0.100, g: 0.336, b: 0.344 },
  { v: 0.1870, r: 0.118, g: 0.198, b: 0.000 },
  { v: 0.5670, r: 0.113, g: 0.007, b: 0.007 },
  { v: 1.9900, r: 0.358, g: 0.004, b: 0.000 },
  { v: 7.4100, r: 0.078, g: 0.000, b: 0.000 },
];

function evaluateSkinDiffusion(rMm, out) {
  let rr = 0.0;
  let gg = 0.0;
  let bb = 0.0;
  const r2 = rMm * rMm;
  for (let i = 0; i < SKIN_GAUSSIANS.length; i++) {
    const g = SKIN_GAUSSIANS[i];
    const k = Math.exp(-r2 / (2.0 * g.v)) / (2.0 * Math.PI * g.v);
    rr += g.r * k;
    gg += g.g * k;
    bb += g.b * k;
  }
  out[0] = rr;
  out[1] = gg;
  out[2] = bb;
}

export function createPreIntegratedSkinLUT(size = 256) {
  const data = new Uint8Array(size * size * 4);
  const steps = 64;
  const halfPi = Math.PI * 0.5;
  const stepAngle = Math.PI / steps;
  const prof = [0, 0, 0];

  for (let y = 0; y < size; y++) {
    // v in [0..1] -> curvature 1/R in mm^-1 (0.004 flat cheek -> 0.55 sharp nose/ear/lip)
    const v = (y + 0.5) / size;
    const invR = 0.004 + Math.pow(v, 1.35) * 0.55;
    const radiusMm = 1.0 / invR;

    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size;
      const cosTheta = Math.max(-1.0, Math.min(1.0, u * 2.0 - 1.0));
      const theta = Math.acos(cosTheta);

      let numR = 0.0;
      let numG = 0.0;
      let numB = 0.0;
      let denR = 0.0;
      let denG = 0.0;
      let denB = 0.0;

      for (let s = 0; s < steps; s++) {
        const delta = -halfPi + (s + 0.5) * stepAngle;
        const arcDistMm = 2.0 * radiusMm * Math.sin(Math.abs(delta) * 0.5);
        evaluateSkinDiffusion(arcDistMm, prof);
        const ndl = Math.max(0.0, Math.cos(theta + delta));
        numR += ndl * prof[0];
        numG += ndl * prof[1];
        numB += ndl * prof[2];
        denR += prof[0];
        denG += prof[1];
        denB += prof[2];
      }

      const idx = (y * size + x) * 4;
      const outR = denR > 1e-8 ? Math.min(1.0, Math.max(0.0, numR / denR)) : Math.max(0.0, cosTheta);
      const outG = denG > 1e-8 ? Math.min(1.0, Math.max(0.0, numG / denG)) : Math.max(0.0, cosTheta);
      const outB = denB > 1e-8 ? Math.min(1.0, Math.max(0.0, numB / denB)) : Math.max(0.0, cosTheta);

      data[idx] = Math.round(outR * 255);
      data[idx + 1] = Math.round(outG * 255);
      data[idx + 2] = Math.round(outB * 255);
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.NoColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.userData.v3Shared = true;
  tex.needsUpdate = true;
  return tex;
}

// ============================================================================
// 2. Procedural Tileable Micro-Normal Maps (for Barré-Brisebois & Hill RNM)
// ============================================================================

function hash2Periodic(x, y, period, seed) {
  const px = ((x % period) + period) % period;
  const py = ((y % period) + period) % period;
  let h = (px * 374761393 + py * 668265263 + seed * 1442695041) | 0;
  h = ((h ^ (h >>> 13)) * 1274126177) | 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function valueNoisePeriodic(u, v, freq, seed) {
  const x = u * freq;
  const y = v * freq;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const sx = fx * fx * (3.0 - 2.0 * fx);
  const sy = fy * fy * (3.0 - 2.0 * fy);

  const n00 = hash2Periodic(ix, iy, freq, seed);
  const n10 = hash2Periodic(ix + 1, iy, freq, seed);
  const n01 = hash2Periodic(ix, iy + 1, freq, seed);
  const n11 = hash2Periodic(ix + 1, iy + 1, freq, seed);

  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

function worleyPeriodic(u, v, cells, seed) {
  const x = u * cells;
  const y = v * cells;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  let minD1 = 99.0;
  let minD2 = 99.0;

  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = ix + dx;
      const cy = iy + dy;
      const rx = hash2Periodic(cx, cy, cells, seed);
      const ry = hash2Periodic(cx, cy, cells, seed + 17);
      const px = cx + 0.15 + rx * 0.7;
      const py = cy + 0.15 + ry * 0.7;
      const d = Math.hypot(px - x, py - y);
      if (d < minD1) {
        minD2 = minD1;
        minD1 = d;
      } else if (d < minD2) {
        minD2 = d;
      }
    }
  }
  return { f1: minD1, edge: minD2 - minD1 };
}

function heightFieldToNormalTexture(height, size, strength, maxAnisotropy = 16) {
  const data = new Uint8Array(size * size * 4);
  const mask = size - 1;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1) & mask;
    const yp = (y + 1) & mask;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;

      const tl = height[ym * size + xm];
      const t = height[ym * size + x];
      const tr = height[ym * size + xp];
      const l = height[y * size + xm];
      const r = height[y * size + xp];
      const bl = height[yp * size + xm];
      const b = height[yp * size + x];
      const br = height[yp * size + xp];

      const dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
      const dy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);

      let nx = -dx * strength;
      let ny = -dy * strength;
      let nz = 1.0;
      const invLen = 1.0 / Math.hypot(nx, ny, nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const idx = (y * size + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round((nx * 0.5 + 0.5) * 255)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round((ny * 0.5 + 0.5) * 255)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round((nz * 0.5 + 0.5) * 255)));
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = maxAnisotropy;
  tex.userData.v3Shared = true;
  tex.needsUpdate = true;
  return tex;
}

function createMicroNormalLibrary(maxAnisotropy = 16) {
  const size = 256;

  // 1. Skin micro-pores + fine dermal micro-lines
  const skinH = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const w = worleyPeriodic(u, v, 24, 11);
      const poreDimple = Math.max(0.0, 1.0 - w.f1 * 3.1);
      const microLine =
        valueNoisePeriodic(u, v, 16, 23) * 0.45 +
        valueNoisePeriodic(u, v, 32, 37) * 0.35 +
        valueNoisePeriodic(u, v, 64, 53) * 0.2;
      skinH[y * size + x] = microLine * 0.55 - poreDimple * poreDimple * 0.65;
    }
  }

  // 2. Full-grain pebbled biker leather (Voronoi convex domes + crease veins)
  const leatherH = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const w1 = worleyPeriodic(u, v, 18, 71);
      const w2 = worleyPeriodic(u, v, 36, 97);
      const dome = Math.sqrt(Math.max(0.0, 1.0 - Math.min(1.0, w1.f1 * 1.45) ** 2));
      const crease = Math.min(1.0, w1.edge * 4.2);
      const fine = valueNoisePeriodic(u, v, 64, 109) * 0.16;
      leatherH[y * size + x] = dome * crease * 0.85 + (1.0 - Math.min(1.0, w2.f1 * 1.6)) * 0.2 + fine;
    }
  }

  // 3. Diagonal 3/1 Indigo Denim Twill + subtle organic yarn slub
  const denimH = new Float32Array(size * size);
  const twoPi = Math.PI * 2.0;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const diag = Math.sin(twoPi * (u * 32.0 + v * 32.0));
      const warp = Math.sin(twoPi * u * 64.0) * 0.24;
      const weft = Math.sin(twoPi * v * 64.0) * 0.18;
      const slub = (valueNoisePeriodic(u, v, 16, 131) - 0.5) * 0.32;
      denimH[y * size + x] = diag * 0.55 + warp + weft + slub;
    }
  }

  // 4. Vertical 1x1 Ribbed Ivory Cotton Tank
  const cottonH = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const rib = Math.cos(twoPi * u * 40.0);
      const knitV = Math.sin(twoPi * (v * 80.0 + Math.abs(((u * 40.0) % 1.0) - 0.5) * 1.6)) * 0.22;
      const fuzz = (valueNoisePeriodic(u, v, 32, 157) - 0.5) * 0.14;
      cottonH[y * size + x] = rib * 0.68 + knitV + fuzz;
    }
  }

  // 5. Longitudinal Hair Strand Fiber Grooves
  const hairH = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const strand =
        valueNoisePeriodic(u, v, 64, 211) * 0.45 +
        Math.sin(twoPi * (u * 48.0 + valueNoisePeriodic(u, v, 8, 223) * 0.7)) * 0.45 +
        valueNoisePeriodic(u, v, 16, 229) * 0.1;
      hairH[y * size + x] = strand;
    }
  }

  return {
    skin: heightFieldToNormalTexture(skinH, size, 0.85, maxAnisotropy),
    leather: heightFieldToNormalTexture(leatherH, size, 1.45, maxAnisotropy),
    denim: heightFieldToNormalTexture(denimH, size, 1.15, maxAnisotropy),
    cotton: heightFieldToNormalTexture(cottonH, size, 1.15, maxAnisotropy),
    hair: heightFieldToNormalTexture(hairH, size, 1.0, maxAnisotropy),
  };
}

// ============================================================================
// 3. GLSL Academic Shader Injection Helpers (100% Three.js r174 Safe)
// ============================================================================

const V3_VERTEX_PARS = /* glsl */ `
varying vec2 vV3Uv;
varying vec3 vV3WorldPos;
varying vec3 vV3WorldNormal;
`;

const V3_VERTEX_WORLD_ASSIGN = /* glsl */ `
vV3Uv = uv;
vec4 v3Wp = modelMatrix * vec4( transformed, 1.0 );
vV3WorldPos = v3Wp.xyz;
vV3WorldNormal = normalize( mat3( modelMatrix ) * objectNormal );
`;

const V3_FRAGMENT_COMMON_HELPERS = /* glsl */ `
varying vec2 vV3Uv;
varying vec3 vV3WorldPos;
varying vec3 vV3WorldNormal;

uniform sampler2D uV3MicroNormal;
uniform float uV3MicroScale;
uniform float uV3MicroStrength;
uniform float uV3MultiScatter;

// Barré-Brisebois & Hill (2012) Exact Reoriented Normal Mapping (RNM)
vec3 v3BlendRNM( vec3 n1, vec3 n2 ) {
  vec3 t = n1 + vec3( 0.0, 0.0, 1.0 );
  vec3 u = n2 * vec3( -1.0, -1.0, 1.0 );
  return normalize( t * dot( t, u ) / max( t.z, 1e-4 ) - u );
}

// Self-contained tangent frame (safe even when material has no base normalMap; single-return for D3D11 ANGLE)
mat3 v3ComputeTangentFrame( vec3 eyePos, vec3 surfNorm, vec2 uvCoord ) {
  vec3 q0 = dFdx( eyePos );
  vec3 q1 = dFdy( eyePos );
  vec2 st0 = dFdx( uvCoord );
  vec2 st1 = dFdy( uvCoord );
  vec3 N = normalize( surfNorm );
  vec3 q1perp = cross( q1, N );
  vec3 q0perp = cross( N, q0 );
  vec3 T = q1perp * st0.x + q0perp * st1.x;
  vec3 B = q1perp * st0.y + q0perp * st1.y;
  float det = max( dot( T, T ), dot( B, B ) );
  mat3 result;
  if ( det < 1e-10 ) {
    vec3 upAxis = abs( N.y ) < 0.92 ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 );
    vec3 fallbackT = normalize( cross( upAxis, N ) );
    vec3 fallbackB = cross( N, fallbackT );
    result = mat3( fallbackT, fallbackB, N );
  } else {
    float invScale = inversesqrt( det );
    result = mat3( T * invScale, B * invScale, N );
  }
  return result;
}
`;

const V3_RNM_NORMAL_INJECT = /* glsl */ `
#include <normal_fragment_maps>
if ( uV3MicroStrength > 0.001 ) {
  vec2 v3Mu = vV3Uv * uV3MicroScale;
  float v3Deriv = max( length( dFdx( v3Mu ) ), length( dFdy( v3Mu ) ) );
  float v3MipAtten = clamp( 1.0 - v3Deriv * 2.1, 0.12, 1.0 );
  vec3 v3MicroTS = texture2D( uV3MicroNormal, v3Mu ).xyz * 2.0 - 1.0;
  v3MicroTS.xy *= uV3MicroStrength * v3MipAtten;
  v3MicroTS = normalize( v3MicroTS );

  mat3 v3Tbn = v3ComputeTangentFrame( -vViewPosition, nonPerturbedNormal, vV3Uv );
  vec3 v3BaseTS = normalize( vec3(
    dot( normal, v3Tbn[ 0 ] ),
    dot( normal, v3Tbn[ 1 ] ),
    max( dot( normal, v3Tbn[ 2 ] ), 0.001 )
  ) );
  vec3 v3CombinedTS = v3BlendRNM( v3BaseTS, v3MicroTS );
  normal = normalize( v3Tbn * v3CombinedTS );
}
`;

// Direct target anchor in Three.js r174 lights_physical_pars_fragment.glsl.js lines 501-503
const DIRECT_PHYS_ANCHOR = `reflectedLight.directSpecular += irradiance * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material );

	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );`;

const V3_DIRECT_HEITZ_ONLY = /* glsl */ `
	vec2 v3Dfg = DFGApprox( geometryNormal, geometryViewDir, material.roughness );
	float v3Ess = max( v3Dfg.x + v3Dfg.y, 0.05 );
	vec3 v3MsComp = 1.0 + material.specularColor * ( 1.0 / v3Ess - 1.0 );
	reflectedLight.directSpecular += irradiance * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material ) * mix( vec3( 1.0 ), v3MsComp, uV3MultiScatter );

	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
`;

const V3_DIRECT_SKIN_SSS = /* glsl */ `
	vec2 v3Dfg = DFGApprox( geometryNormal, geometryViewDir, material.roughness );
	float v3Ess = max( v3Dfg.x + v3Dfg.y, 0.05 );
	vec3 v3MsComp = 1.0 + material.specularColor * ( 1.0 / v3Ess - 1.0 );
	reflectedLight.directSpecular += irradiance * BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material ) * mix( vec3( 1.0 ), v3MsComp, uV3MultiScatter );

	// Penner & Borshukov (2011/2018) Pre-Integrated Curvature-Indexed Skin SSS
	float v3RawNL = dot( geometryNormal, directLight.direction );
	float v3Curv = clamp( length( fwidth( vV3WorldNormal ) ) / max( length( fwidth( vV3WorldPos ) ), 1e-4 ) * uV3CurvatureScale, 0.03, 0.97 );
	vec3 v3SssLut = texture2D( uV3SkinLut, vec2( v3RawNL * 0.5 + 0.5, v3Curv ) ).rgb;
	vec3 v3SssIrr = mix( vec3( dotNL ), v3SssLut, uV3SssStrength ) * directLight.color;
	reflectedLight.directDiffuse += v3SssIrr * BRDF_Lambert( material.diffuseColor );

	// Jimenez et al. (2015) Thin-Tissue Hemoglobin Backlit Translucency (ears, nostrils, lips)
	float v3BackDot = pow( saturate( dot( geometryViewDir, -directLight.direction + geometryNormal * 0.34 ) ), 3.0 );
	float v3FresRim = pow( 1.0 - saturate( dot( geometryNormal, geometryViewDir ) ), 1.5 );
	vec3 v3HemoTint = vec3( 0.94, 0.23, 0.11 ) * max( material.diffuseColor, vec3( 0.18, 0.11, 0.08 ) );
	reflectedLight.directDiffuse += directLight.color * v3HemoTint * v3BackDot * ( 0.30 + 0.70 * v3Curv ) * ( 0.40 + 0.60 * v3FresRim ) * uV3SssTranslucency;
`;

const V3_DIRECT_HAIR_MARSCHNER = /* glsl */ `
	// Marschner (2003) / Chiang et al. (2016) Dual-Lobe Anisotropic Hair Shading (R + TRT + TT)
	vec3 v3DownV = normalize( ( viewMatrix * vec4( 0.0, -1.0, 0.0, 0.0 ) ).xyz );
	vec3 v3HairT = v3DownV - geometryNormal * dot( v3DownV, geometryNormal );
	float v3TLen = length( v3HairT );
	if ( v3TLen < 0.06 ) {
		vec3 v3FwdV = normalize( ( viewMatrix * vec4( 0.0, 0.0, 1.0, 0.0 ) ).xyz );
		v3HairT = normalize( v3FwdV - geometryNormal * dot( v3FwdV, geometryNormal ) );
	} else {
		v3HairT /= v3TLen;
	}

	float v3ShiftNoise = ( texture2D( uV3MicroNormal, vV3Uv * vec2( 16.0, 3.0 ) ).r - 0.5 ) * 0.14;
	vec3 v3Half = normalize( directLight.direction + geometryViewDir );

	// Primary cuticle reflection lobe (R) — shifted toward root (-0.09 rad)
	vec3 v3TR = normalize( v3HairT + geometryNormal * ( -0.09 + v3ShiftNoise ) );
	float v3DotTH_R = dot( v3TR, v3Half );
	float v3SinTH_R = sqrt( max( 1.0 - v3DotTH_R * v3DotTH_R, 0.0001 ) );
	float v3SpecR = pow( v3SinTH_R, 68.0 ) * ( 0.28 + 0.72 * dotNL );

	// Secondary internal reflection lobe (TRT) — shifted toward tip (+0.15 rad), Chiang melanin absorption tint
	vec3 v3TTRT = normalize( v3HairT + geometryNormal * ( 0.15 + v3ShiftNoise * 1.35 ) );
	float v3DotTH_TRT = dot( v3TTRT, v3Half );
	float v3SinTH_TRT = sqrt( max( 1.0 - v3DotTH_TRT * v3DotTH_TRT, 0.0001 ) );
	vec3 v3HairChroma = mix( vec3( 0.42, 0.22, 0.12 ), pow( max( material.diffuseColor, vec3( 0.025 ) ), vec3( 0.55 ) ) * vec3( 1.40, 0.92, 0.60 ), 0.65 );
	float v3SpecTRT = pow( v3SinTH_TRT, 22.0 ) * ( 0.24 + 0.76 * dotNL );

	// Forward backlit transmission lobe (TT) — rim backlit espresso amber glow
	float v3CosBack = saturate( dot( -directLight.direction, geometryViewDir ) );
	float v3RimHair = pow( 1.0 - saturate( dot( geometryNormal, geometryViewDir ) ), 1.45 );
	vec3 v3TransTT = v3HairChroma * vec3( 1.45, 0.86, 0.48 ) * pow( v3CosBack, 3.2 ) * v3RimHair * uV3HairTransBoost;

	// Energy-balanced wrapped diffuse so dark espresso waves stay rich without crushing to pure black
	float v3HairWrapNL = saturate( ( dot( geometryNormal, directLight.direction ) + 0.36 ) / 1.36 );
	reflectedLight.directSpecular += directLight.color * ( vec3( 0.21, 0.20, 0.19 ) * v3SpecR + v3HairChroma * 0.44 * v3SpecTRT );
	reflectedLight.directDiffuse += directLight.color * v3HairWrapNL * BRDF_Lambert( material.diffuseColor ) + directLight.color * v3TransTT;
`;

// ============================================================================
// 4. Material Role Auto-Detection & Upgrade Engine
// ============================================================================

const ROLE_PATTERNS = [
  { role: 'eyes_cornea', regex: /cornea|tear|wet[_-]?eye|eyelens|lacrimal/i },
  { role: 'metal', regex: /gold|silver|metal|hoop|chain|jewelry|watch|buckle|zip|snap|button|eyelet|ring|stud|chrome|brass/i },
  { role: 'hair', regex: /hair|braid|lash|eyelash|brow|eyebrow|ponytail|strand|lock|scalp/i },
  { role: 'eyes', regex: /\beye\b|eyes|iris|sclera|pupil|eyeball/i },
  { role: 'boots', regex: /boot|shoe|sole|\blace\b|laces|bootlace|heel|footwear/i },
  { role: 'denim', regex: /denim|jean|pant|trouser|pocket|waistband/i },
  { role: 'cotton', regex: /cotton|tank|shirt|rib|top|fabric|cloth|ivory/i },
  { role: 'leather', regex: /leather|jacket|biker|belt|strap|lapel|collar_jacket/i },
  { role: 'skin', regex: /skin|face|head|body|neck(?!lace)|arm|hand|lip|ear(?!ring)|flesh|human|torso|leg_skin/i },
];

function matchRolePatterns(name, material) {
  if (!name) return null;
  for (let i = 0; i < ROLE_PATTERNS.length; i++) {
    if (ROLE_PATTERNS[i].regex.test(name)) {
      const candidate = ROLE_PATTERNS[i].role;
      // Guard transparent eye shells as eyes_cornea
      if (candidate === 'eyes' && material?.transparent && (material.opacity ?? 1) < 0.92) {
        return 'eyes_cornea';
      }
      return candidate;
    }
  }
  return null;
}

export function detectMaterialRole(material, meshName = '') {
  const matName = (material?.name || '').toLowerCase();
  // Always prioritize explicit material name first so shared materials keep one consistent role across meshes
  const matMatch = matchRolePatterns(matName, material);
  if (matMatch) return matMatch;

  // Fall back to mesh name only when material name does not specify a role
  const meshMatch = matchRolePatterns((meshName || '').toLowerCase(), material);
  if (meshMatch) return meshMatch;

  if (material && typeof material.metalness === 'number' && material.metalness >= 0.65) {
    return 'metal';
  }
  return 'default';
}

function upgradeToPhysicalMaterial(src) {
  if (src.isMeshPhysicalMaterial) return src;
  if (!src.isMeshStandardMaterial) return src;

  const dst = new THREE.MeshPhysicalMaterial();
  dst.name = src.name;
  dst.color.copy(src.color);
  dst.roughness = src.roughness;
  dst.metalness = src.metalness;
  dst.map = src.map;
  dst.lightMap = src.lightMap;
  dst.lightMapIntensity = src.lightMapIntensity;
  dst.aoMap = src.aoMap;
  dst.aoMapIntensity = src.aoMapIntensity;
  dst.emissive.copy(src.emissive);
  dst.emissiveMap = src.emissiveMap;
  dst.emissiveIntensity = src.emissiveIntensity;
  dst.bumpMap = src.bumpMap;
  dst.bumpScale = src.bumpScale;
  dst.normalMap = src.normalMap;
  dst.normalMapType = src.normalMapType;
  dst.normalScale.copy(src.normalScale);
  dst.displacementMap = src.displacementMap;
  dst.displacementScale = src.displacementScale;
  dst.displacementBias = src.displacementBias;
  dst.roughnessMap = src.roughnessMap;
  dst.metalnessMap = src.metalnessMap;
  dst.alphaMap = src.alphaMap;
  dst.envMap = src.envMap;
  dst.envMapIntensity = src.envMapIntensity;
  dst.wireframe = src.wireframe;
  dst.flatShading = src.flatShading;
  dst.fog = src.fog;
  dst.vertexColors = src.vertexColors;
  dst.transparent = src.transparent;
  dst.opacity = src.opacity;
  dst.alphaTest = src.alphaTest;
  dst.side = src.side;
  dst.depthTest = src.depthTest;
  dst.depthWrite = src.depthWrite;
  dst.polygonOffset = src.polygonOffset;
  dst.polygonOffsetFactor = src.polygonOffsetFactor;
  dst.polygonOffsetUnits = src.polygonOffsetUnits;
  dst.userData = { ...src.userData };
  return dst;
}

function applyMaxAnisotropy(mat, maxAnisotropy) {
  const mapKeys = [
    'map',
    'normalMap',
    'roughnessMap',
    'metalnessMap',
    'aoMap',
    'bumpMap',
    'emissiveMap',
    'alphaMap',
    'specularColorMap',
    'specularIntensityMap',
    'sheenColorMap',
    'clearcoatNormalMap',
  ];
  for (let i = 0; i < mapKeys.length; i++) {
    const tex = mat[mapKeys[i]];
    if (tex && tex.isTexture) {
      tex.anisotropy = Math.max(tex.anisotropy || 1, maxAnisotropy);
      tex.needsUpdate = true;
    }
  }
}

export function createSharedShaders(renderer) {
  const maxAnisotropy = Math.min(16, renderer?.capabilities?.getMaxAnisotropy?.() || 16);
  const skinLut = createPreIntegratedSkinLUT(256);
  const microNormals = createMicroNormalLibrary(maxAnisotropy);

  // Shared reactive global uniforms (updated instantaneously across all lookdev modes with zero recompiles!)
  const globalUniforms = {
    uV3SssStrength: { value: 0.88 },
    uV3SssTranslucency: { value: 0.16 },
    uV3CurvatureScale: { value: 0.009 },
    uV3HairTransBoost: { value: 0.28 },
    uV3MultiScatter: { value: 1.0 },
  };

  function setGlobalMode(mode) {
    switch (mode) {
      case 'SSS_INSPECTOR':
        globalUniforms.uV3SssStrength.value = 1.0;
        globalUniforms.uV3SssTranslucency.value = 1.15;
        globalUniforms.uV3CurvatureScale.value = 0.0125;
        globalUniforms.uV3HairTransBoost.value = 1.25;
        break;
      case 'MIAMI_DUSK':
        globalUniforms.uV3SssStrength.value = 0.92;
        globalUniforms.uV3SssTranslucency.value = 0.34;
        globalUniforms.uV3CurvatureScale.value = 0.0095;
        globalUniforms.uV3HairTransBoost.value = 0.56;
        break;
      case 'NEUTRAL_GREY':
        globalUniforms.uV3SssStrength.value = 0.82;
        globalUniforms.uV3SssTranslucency.value = 0.12;
        globalUniforms.uV3CurvatureScale.value = 0.0085;
        globalUniforms.uV3HairTransBoost.value = 0.22;
        break;
      case 'CREAM_STUDIO':
      default:
        globalUniforms.uV3SssStrength.value = 0.88;
        globalUniforms.uV3SssTranslucency.value = 0.16;
        globalUniforms.uV3CurvatureScale.value = 0.009;
        globalUniforms.uV3HairTransBoost.value = 0.28;
        break;
    }
  }

  function enhanceCharacterMaterial(material, explicitRole = null, meshName = '') {
    if (!material || (!material.isMeshStandardMaterial && !material.isMeshPhysicalMaterial)) {
      return material;
    }

    const role = explicitRole || detectMaterialRole(material, meshName);
    if (material.userData?.v3Enhanced) {
      applyMaxAnisotropy(material, maxAnisotropy);
      if (material.userData.v3Enhanced === role) {
        return material;
      }
      // Never double-wrap onBeforeCompile in place on a shared material: clone cleanly if a distinct role is forced
      const cloned = material.clone();
      cloned.userData = { ...material.userData };
      delete cloned.userData.v3Enhanced;
      cloned.onBeforeCompile = () => {};
      material = cloned;
    }

    const mat = upgradeToPhysicalMaterial(material);
    applyMaxAnisotropy(mat, maxAnisotropy);

    // Role-specific PBR tuning (preserves all existing .glb albedo/normal/roughness maps!)
    let microTex = microNormals.skin;
    let microScale = 16.0;
    let microStrength = 0.0;
    let directSnippet = V3_DIRECT_HEITZ_ONLY;
    let extraFragPars = '';

    switch (role) {
      case 'skin':
        mat.ior = 1.4;
        mat.specularIntensity = 0.52;
        mat.clearcoat = Math.max(mat.clearcoat || 0, 0.10);
        mat.clearcoatRoughness = 0.34;
        if (!mat.roughnessMap && mat.roughness < 0.25) mat.roughness = 0.44;
        microTex = microNormals.skin;
        microScale = 28.0;
        microStrength = mat.normalMap ? 0.14 : 0.22;
        directSnippet = V3_DIRECT_SKIN_SSS;
        extraFragPars = `
uniform sampler2D uV3SkinLut;
uniform float uV3SssStrength;
uniform float uV3SssTranslucency;
uniform float uV3CurvatureScale;
`;
        break;

      case 'eyes_cornea':
        mat.ior = 1.376;
        mat.roughness = Math.min(mat.roughness ?? 0.04, 0.05);
        mat.metalness = 0.0;
        mat.clearcoat = 1.0;
        mat.clearcoatRoughness = 0.03;
        mat.specularIntensity = 1.0;
        mat.depthWrite = false;
        mat.userData.v3Enhanced = role;
        mat.needsUpdate = true;
        return mat;

      case 'eyes':
        mat.ior = 1.376;
        mat.specularIntensity = 1.0;
        mat.clearcoat = 1.0;
        mat.clearcoatRoughness = 0.035;
        if (!mat.roughnessMap) mat.roughness = Math.min(mat.roughness ?? 0.12, 0.14);
        mat.metalness = 0.0;
        microStrength = 0.0;
        directSnippet = V3_DIRECT_HEITZ_ONLY;
        break;

      case 'hair':
        mat.ior = 1.55;
        mat.metalness = 0.0;
        mat.specularIntensity = 0.45;
        if (!mat.roughnessMap) mat.roughness = Math.max(0.32, Math.min(mat.roughness ?? 0.42, 0.58));
        microTex = microNormals.hair;
        microScale = 22.0;
        microStrength = mat.normalMap ? 0.15 : 0.26;
        directSnippet = V3_DIRECT_HAIR_MARSCHNER;
        extraFragPars = `
uniform float uV3HairTransBoost;
`;
        break;

      case 'leather':
        mat.ior = 1.48;
        mat.specularIntensity = 0.52;
        mat.clearcoat = Math.max(mat.clearcoat || 0, 0.07);
        mat.clearcoatRoughness = 0.44;
        if (!mat.roughnessMap && mat.roughness < 0.25) mat.roughness = 0.46;
        microTex = microNormals.leather;
        microScale = 24.0;
        microStrength = mat.normalMap ? 0.22 : 0.38;
        directSnippet = V3_DIRECT_HEITZ_ONLY;
        break;

      case 'boots':
        mat.ior = 1.50;
        mat.specularIntensity = 0.46;
        mat.clearcoat = Math.max(mat.clearcoat || 0, 0.08);
        mat.clearcoatRoughness = 0.40;
        if (!mat.roughnessMap && mat.roughness < 0.2) mat.roughness = 0.44;
        microTex = microNormals.leather;
        microScale = 26.0;
        microStrength = mat.normalMap ? 0.16 : 0.28;
        directSnippet = V3_DIRECT_HEITZ_ONLY;
        break;

      case 'denim':
        // Conty Estevez & Kulla (2017) D_Charlie Microfiber Sheen + Diagonal Twill RNM (calibrated to preserve deep indigo saturation)
        mat.sheen = Math.max(mat.sheen || 0, 0.28);
        mat.sheenRoughness = 0.78;
        mat.sheenColor = new THREE.Color(0x5b769e);
        mat.specularIntensity = 0.22;
        if (!mat.roughnessMap && mat.roughness < 0.55) mat.roughness = 0.86;
        microTex = microNormals.denim;
        microScale = 30.0;
        microStrength = mat.normalMap ? 0.18 : 0.34;
        directSnippet = V3_DIRECT_HEITZ_ONLY;
        break;

      case 'cotton':
        // Conty Estevez & Kulla (2017) D_Charlie Microfiber Sheen + Ribbed Jersey RNM
        mat.sheen = Math.max(mat.sheen || 0, 0.42);
        mat.sheenRoughness = 0.82;
        mat.sheenColor = new THREE.Color(0xede6da);
        mat.specularIntensity = 0.18;
        if (!mat.roughnessMap && mat.roughness < 0.6) mat.roughness = 0.88;
        microTex = microNormals.cotton;
        microScale = 26.0;
        microStrength = mat.normalMap ? 0.16 : 0.30;
        directSnippet = V3_DIRECT_HEITZ_ONLY;
        break;

      case 'metal':
        mat.metalness = Math.max(mat.metalness ?? 0.9, 0.88);
        if (!mat.roughnessMap) mat.roughness = Math.max(0.14, Math.min(mat.roughness ?? 0.24, 0.34));
        microStrength = 0.0;
        directSnippet = V3_DIRECT_HEITZ_ONLY;
        break;

      default:
        microStrength = 0.0;
        directSnippet = V3_DIRECT_HEITZ_ONLY;
        break;
    }

    const prevOnBeforeCompile = mat.onBeforeCompile;
    mat.customProgramCacheKey = () => `leonida_v3_${role}`;
    mat.onBeforeCompile = (shader, glRenderer) => {
      if (typeof prevOnBeforeCompile === 'function') {
        prevOnBeforeCompile(shader, glRenderer);
      }

      // Hard idempotency guard: never double-inject V3 varyings or helper functions
      if (shader.vertexShader.includes('vV3Uv') || shader.fragmentShader.includes('v3BlendRNM')) {
        return;
      }

      shader.uniforms.uV3MicroNormal = { value: microTex };
      shader.uniforms.uV3MicroScale = { value: microScale };
      shader.uniforms.uV3MicroStrength = { value: microStrength };
      shader.uniforms.uV3MultiScatter = globalUniforms.uV3MultiScatter;

      if (role === 'skin') {
        shader.uniforms.uV3SkinLut = { value: skinLut };
        shader.uniforms.uV3SssStrength = globalUniforms.uV3SssStrength;
        shader.uniforms.uV3SssTranslucency = globalUniforms.uV3SssTranslucency;
        shader.uniforms.uV3CurvatureScale = globalUniforms.uV3CurvatureScale;
      } else if (role === 'hair') {
        shader.uniforms.uV3HairTransBoost = globalUniforms.uV3HairTransBoost;
      }

      // Vertex shader: pass UV, world position, world normal cleanly regardless of USE_UV/USE_TRANSMISSION
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\n${V3_VERTEX_PARS}`)
        .replace('#include <project_vertex>', `#include <project_vertex>\n${V3_VERTEX_WORLD_ASSIGN}`);

      // Fragment shader: inject RNM micro-detail + role-specific academic direct BRDF
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>\n${V3_FRAGMENT_COMMON_HELPERS}\n${extraFragPars}`)
        .replace('#include <normal_fragment_maps>', V3_RNM_NORMAL_INJECT);

      if (shader.fragmentShader.includes(DIRECT_PHYS_ANCHOR)) {
        shader.fragmentShader = shader.fragmentShader.replace(DIRECT_PHYS_ANCHOR, directSnippet);
      } else {
        // Fallback anchor match tolerant to whitespace differences
        const fallbackRe =
          /reflectedLight\.directSpecular\s*\+=\s*irradiance\s*\*\s*BRDF_GGX\(\s*directLight\.direction,\s*geometryViewDir,\s*geometryNormal,\s*material\s*\);\s*reflectedLight\.directDiffuse\s*\+=\s*irradiance\s*\*\s*BRDF_Lambert\(\s*material\.diffuseColor\s*\);/;
        shader.fragmentShader = shader.fragmentShader.replace(fallbackRe, directSnippet);
      }
    };

    mat.userData.v3Enhanced = role;
    mat.needsUpdate = true;
    return mat;
  }

  function enhanceCharacter(rootGroup) {
    if (!rootGroup) return { upgradedCount: 0, roles: {} };
    const matCache = new Map();
    const roles = {};
    let upgradedCount = 0;

    rootGroup.traverse((obj) => {
      if (!obj.isMesh || !obj.material) return;

      const processMat = (m) => {
        const role = detectMaterialRole(m, obj.name);
        if (role === 'eyes_cornea') {
          obj.userData.noGTAO = true;
        }
        const cacheKey = `${m.uuid}::${role}`;
        if (matCache.has(cacheKey)) {
          return matCache.get(cacheKey);
        }
        const upgraded = enhanceCharacterMaterial(m, role, obj.name);
        matCache.set(cacheKey, upgraded);
        roles[role] = (roles[role] || 0) + 1;
        upgradedCount++;
        return upgraded;
      };

      if (Array.isArray(obj.material)) {
        obj.material = obj.material.map(processMat);
      } else {
        obj.material = processMat(obj.material);
      }

      // Shadow hygiene (transparent outer corneas shouldn't cast opaque shadow onto iris)
      const isTransparentCornea =
        obj.userData.noGTAO === true ||
        (!Array.isArray(obj.material) && obj.material.transparent && (obj.material.alphaTest || 0) <= 0.0);
      obj.castShadow = !isTransparentCornea;
      obj.receiveShadow = !isTransparentCornea;
    });

    return { upgradedCount, roles };
  }

  function dispose() {
    skinLut.dispose();
    Object.values(microNormals).forEach((t) => t.dispose());
  }

  return {
    skinLut,
    microNormals,
    globalUniforms,
    maxAnisotropy,
    detectMaterialRole,
    enhanceCharacterMaterial,
    enhanceCharacter,
    setGlobalMode,
    dispose,
  };
}

// ============================================================================
// 5. Jimenez et al. (2016) Multi-Bounce CleanGTAOPass (Zero Black Halo!)
// ============================================================================

const MULTI_BOUNCE_GTAO_SHADER = {
  uniforms: {
    tColor: { value: null },
    tAO: { value: null },
    intensity: { value: 0.58 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tColor;
    uniform sampler2D tAO;
    uniform float intensity;
    varying vec2 vUv;

    // Jimenez et al. (2016) Multi-Bounce Albedo-Tinted GTAO cubic polynomial
    vec3 multiBounceAO( float visibility, vec3 albedo ) {
      vec3 a =  2.0404 * albedo - 0.3324;
      vec3 b = -4.7951 * albedo + 0.6417;
      vec3 c =  2.7552 * albedo + 0.6903;
      return max( vec3( visibility ), ( ( visibility * a + b ) * visibility + c ) * visibility );
    }

    void main() {
      vec4 base = texture2D( tColor, vUv );
      float ao = clamp( texture2D( tAO, vUv ).r, 0.0, 1.0 );
      // Reinhard-normalized [0..1] albedo proxy keeps HDR specular values well inside polynomial domain
      vec3 albedoProxy = clamp( base.rgb / ( base.rgb + vec3( 1.0 ) ), vec3( 0.02 ), vec3( 0.96 ) );
      vec3 mb = multiBounceAO( ao, albedoProxy );
      vec3 finalAO = mix( vec3( 1.0 ), mb, intensity );
      gl_FragColor = vec4( base.rgb * finalAO, base.a );
    }
  `,
};

export class CleanGTAOPass extends GTAOPass {
  constructor(scene, camera, width, height, parameters, aoParameters, pdParameters) {
    super(scene, camera, width, height, parameters, aoParameters, pdParameters);

    // DoubleSide normal pass prevents single-sided open garment hems from causing depth inversions
    this.normalMaterial.side = THREE.DoubleSide;

    this.multiBounceMaterial = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.clone(MULTI_BOUNCE_GTAO_SHADER.uniforms),
      vertexShader: MULTI_BOUNCE_GTAO_SHADER.vertexShader,
      fragmentShader: MULTI_BOUNCE_GTAO_SHADER.fragmentShader,
      blending: THREE.NoBlending,
      depthTest: false,
      depthWrite: false,
    });
  }

  overrideVisibility() {
    const scene = this.scene;
    const cache = this._visibilityCache;

    scene.traverse((object) => {
      cache.set(object, object.visible);
      if (object.isPoints || object.isLine || object.userData?.noGTAO) {
        object.visible = false;
        return;
      }
      if (object.isMesh && object.material) {
        const mats = Array.isArray(object.material) ? object.material : [object.material];
        const skip = mats.every((m) => m.transparent === true || m.alphaMap != null || m.depthWrite === false);
        if (skip) {
          object.visible = false;
        }
      }
    });
  }

  render(renderer, writeBuffer, readBuffer) {
    if (this._renderGBuffer) {
      this.overrideVisibility();
      this.renderOverride(renderer, this.normalMaterial, this.normalRenderTarget, 0x7777ff, 1.0);
      this.restoreVisibility();
    }

    this.gtaoMaterial.uniforms.cameraNear.value = this.camera.near;
    this.gtaoMaterial.uniforms.cameraFar.value = this.camera.far;
    this.gtaoMaterial.uniforms.cameraProjectionMatrix.value.copy(this.camera.projectionMatrix);
    this.gtaoMaterial.uniforms.cameraProjectionMatrixInverse.value.copy(this.camera.projectionMatrixInverse);
    this.gtaoMaterial.uniforms.cameraWorldMatrix.value.copy(this.camera.matrixWorld);
    this.renderPass(renderer, this.gtaoMaterial, this.gtaoRenderTarget, 0xffffff, 1.0);

    this.pdMaterial.uniforms.cameraProjectionMatrixInverse.value.copy(this.camera.projectionMatrixInverse);
    this.renderPass(renderer, this.pdMaterial, this.pdRenderTarget, 0xffffff, 1.0);

    if (this.output === GTAOPass.OUTPUT.Default) {
      this.multiBounceMaterial.uniforms.tColor.value = readBuffer.texture;
      this.multiBounceMaterial.uniforms.tAO.value = this.pdRenderTarget.texture;
      this.multiBounceMaterial.uniforms.intensity.value = this.blendIntensity;
      this.renderPass(renderer, this.multiBounceMaterial, this.renderToScreen ? null : writeBuffer);
    } else {
      super.render(renderer, writeBuffer, readBuffer);
    }
  }

  dispose() {
    super.dispose();
    this.multiBounceMaterial?.dispose();
    this.blendMaterial?.dispose();
    this.gtaoMaterial?.dispose();
  }
}

// ============================================================================
// 6. Filmic Finish Post-Pass (Adaptive Micro-Sharpen + Subtle Vignette + Grain)
// ============================================================================

const FILMIC_FINISH_SHADER = {
  uniforms: {
    tDiffuse: { value: null },
    uResolution: { value: new THREE.Vector2(1440, 900) },
    uSharpen: { value: 0.14 },
    uVignette: { value: 0.08 },
    uGrain: { value: 0.0065 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uResolution;
    uniform float uSharpen;
    uniform float uVignette;
    uniform float uGrain;
    varying vec2 vUv;

    float hash12( vec2 p ) {
      vec3 p3 = fract( vec3( p.xyx ) * 0.1031 );
      p3 += dot( p3, p3.yzx + 33.33 );
      return fract( ( p3.x + p3.y ) * p3.z );
    }

    void main() {
      vec2 texel = 1.0 / max( uResolution, vec2( 1.0 ) );
      vec4 center = texture2D( tDiffuse, vUv );

      // Contrast-Adaptive Micro-Sharpen (clamped to prevent silhouette ringing)
      vec3 n = texture2D( tDiffuse, vUv + vec2( 0.0, texel.y ) ).rgb;
      vec3 s = texture2D( tDiffuse, vUv - vec2( 0.0, texel.y ) ).rgb;
      vec3 e = texture2D( tDiffuse, vUv + vec2( texel.x, 0.0 ) ).rgb;
      vec3 w = texture2D( tDiffuse, vUv - vec2( texel.x, 0.0 ) ).rgb;
      vec3 avg = 0.25 * ( n + s + e + w );
      vec3 detail = clamp( center.rgb - avg, vec3( -0.06 ), vec3( 0.06 ) );
      vec3 col = center.rgb + detail * uSharpen;

      // Subtle optical lens vignette
      vec2 d = vUv - vec2( 0.5 );
      float vig = 1.0 - dot( d, d ) * uVignette * 2.2;
      col *= clamp( vig, 0.72, 1.0 );

      // Fine filmic tonal dither/grain (prevents 8-bit cyclorama banding)
      float g = ( hash12( gl_FragCoord.xy ) - 0.5 ) * uGrain;
      col = clamp( col + vec3( g ), 0.0, 1.0 );

      gl_FragColor = vec4( col, center.a );
    }
  `,
};

export function createPostPipeline(renderer, scene, camera, width, height) {
  const pixelRatio = renderer.getPixelRatio();
  const rw = Math.max(1, Math.floor(width * pixelRatio));
  const rh = Math.max(1, Math.floor(height * pixelRatio));

  const msaaTarget = new THREE.WebGLRenderTarget(rw, rh, {
    type: THREE.HalfFloatType,
    samples: 4,
  });

  const composer = new EffectComposer(renderer, msaaTarget);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(width, height);

  const renderPass = new RenderPass(scene, camera);
  let lastSceneDrawCalls = 0;
  const origRenderPassRender = renderPass.render.bind(renderPass);
  renderPass.render = function (r, writeBuffer, readBuffer, deltaTime, maskActive) {
    origRenderPassRender(r, writeBuffer, readBuffer, deltaTime, maskActive);
    lastSceneDrawCalls = r.info.render.calls;
  };
  composer.addPass(renderPass);

  const gtaoPass = new CleanGTAOPass(
    scene,
    camera,
    rw,
    rh,
    undefined,
    {
      radius: 0.16,
      distanceExponent: 1.85,
      thickness: 0.34,
      distanceFallOff: 0.9,
      scale: 1.05,
      samples: 12,
    },
    {
      lumaPhi: 10,
      depthPhi: 2.0,
      normalPhi: 3.2,
      radius: 5,
      radiusExponent: 1.8,
      rings: 2,
      samples: 12,
    }
  );
  gtaoPass.blendIntensity = 0.56;
  gtaoPass.output = GTAOPass.OUTPUT.Default;
  gtaoPass.setSceneClipBox(
    new THREE.Box3(new THREE.Vector3(-1.35, -0.05, -1.35), new THREE.Vector3(1.35, 2.02, 1.35))
  );
  composer.addPass(gtaoPass);

  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  const filmicPass = new ShaderPass(FILMIC_FINISH_SHADER);
  filmicPass.uniforms.uResolution.value.set(rw, rh);
  composer.addPass(filmicPass);

  let fxEnabled = true;

  function setFxEnabled(enabled) {
    fxEnabled = Boolean(enabled);
    gtaoPass.enabled = fxEnabled;
    filmicPass.enabled = fxEnabled;
  }

  function setLookdevTuning(mode) {
    if (!fxEnabled) return;
    switch (mode) {
      case 'MIAMI_DUSK':
        gtaoPass.enabled = true;
        gtaoPass.blendIntensity = 0.62;
        filmicPass.enabled = true;
        filmicPass.uniforms.uVignette.value = 0.24;
        filmicPass.uniforms.uSharpen.value = 0.16;
        filmicPass.uniforms.uGrain.value = 0.0085;
        break;
      case 'SSS_INSPECTOR':
        gtaoPass.enabled = true;
        gtaoPass.blendIntensity = 0.52;
        filmicPass.enabled = true;
        filmicPass.uniforms.uVignette.value = 0.20;
        filmicPass.uniforms.uSharpen.value = 0.14;
        filmicPass.uniforms.uGrain.value = 0.007;
        break;
      case 'CLAY':
        gtaoPass.enabled = true;
        gtaoPass.blendIntensity = 0.72;
        filmicPass.enabled = true;
        filmicPass.uniforms.uVignette.value = 0.05;
        filmicPass.uniforms.uSharpen.value = 0.12;
        filmicPass.uniforms.uGrain.value = 0.004;
        break;
      case 'WIREFRAME':
        gtaoPass.enabled = false;
        filmicPass.enabled = true;
        filmicPass.uniforms.uVignette.value = 0.04;
        filmicPass.uniforms.uSharpen.value = 0.0;
        filmicPass.uniforms.uGrain.value = 0.0;
        break;
      case 'NEUTRAL_GREY':
        gtaoPass.enabled = true;
        gtaoPass.blendIntensity = 0.54;
        filmicPass.enabled = true;
        filmicPass.uniforms.uVignette.value = 0.04;
        filmicPass.uniforms.uSharpen.value = 0.12;
        filmicPass.uniforms.uGrain.value = 0.005;
        break;
      case 'CREAM_STUDIO':
      default:
        gtaoPass.enabled = true;
        gtaoPass.blendIntensity = 0.55;
        filmicPass.enabled = true;
        filmicPass.uniforms.uVignette.value = 0.07;
        filmicPass.uniforms.uSharpen.value = 0.14;
        filmicPass.uniforms.uGrain.value = 0.006;
        break;
    }
  }

  function resize(w, h) {
    const pr = renderer.getPixelRatio();
    composer.setPixelRatio(pr);
    composer.setSize(w, h);
    filmicPass.uniforms.uResolution.value.set(Math.max(1, Math.floor(w * pr)), Math.max(1, Math.floor(h * pr)));
  }

  function dispose() {
    gtaoPass.dispose();
    outputPass.dispose();
    filmicPass.dispose();
    composer.dispose();
  }

  return {
    composer,
    renderPass,
    gtaoPass,
    outputPass,
    filmicPass,
    setFxEnabled,
    setLookdevTuning,
    resize,
    dispose,
    isFxEnabled: () => fxEnabled,
    getSceneDrawCalls: () => lastSceneDrawCalls,
  };
}
