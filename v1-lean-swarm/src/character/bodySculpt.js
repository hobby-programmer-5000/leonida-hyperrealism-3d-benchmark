import * as THREE from 'three';
import {
  createLoftedGeometry,
  createCurvedLoft,
  ensureThicknessAttribute,
  enableShadows,
} from './geometryUtils.js';

function gauss(x, cx, s) {
  const d = (x - cx) / s;
  return Math.exp(-0.5 * d * d);
}

/**
 * Build continuous sculpted neck, clavicles, trapezius, and upper chest décolletage skin.
 * Spans from inside tank top cleanly up into jawline/head base with zero neck seam.
 */
function buildNeckAndChestSkin(spine3, neck, materials) {
  // Upper chest / collarbone / trapezius base (mounted on spine3, y=0 is chestY=1.24)
  const chestSkinSections = [
    {
      y: -0.01,
      cx: 0,
      cz: 0.004,
      rx: 0.132,
      rz: 0.102,
      thickness: 0.30,
      shapeFn: (th) => ({ dz: Math.cos(th) > 0 ? Math.cos(th) * 0.012 : 0 }),
    },
    {
      y: 0.065,
      cx: 0,
      cz: 0.004,
      rx: 0.146,
      rz: 0.092,
      thickness: 0.36,
      shapeFn: (th) => {
        const cosT = Math.cos(th);
        const absSin = Math.abs(Math.sin(th));
        // Subtle sternum hollow at front center, soft upper pec fullness on sides
        const sternumHollow = cosT > 0.5 ? -gauss(absSin, 0, 0.18) * 0.008 : 0;
        return { dz: sternumHollow };
      },
    },
    {
      y: 0.132,
      cx: 0,
      cz: -0.002,
      rx: 0.156,
      rz: 0.078,
      thickness: 0.44,
      shapeFn: (th) => {
        const cosT = Math.cos(th);
        const absSin = Math.abs(Math.sin(th));
        // Defined athletic clavicles (collarbones) + suprasternal notch
        const clavicleRidge = cosT > 0.3 ? gauss(absSin, 0.48, 0.28) * 0.0085 * cosT : 0;
        const notch = cosT > 0.7 ? -gauss(absSin, 0, 0.16) * 0.007 : 0;
        return { dz: clavicleRidge + notch };
      },
    },
    {
      y: 0.168,
      cx: 0,
      cz: -0.005,
      rx: 0.105,
      rz: 0.062,
      thickness: 0.42,
      shapeFn: (th) => ({ dz: Math.cos(th) < -0.2 ? -0.006 : 0 }),
    },
    {
      y: 0.205,
      cx: 0,
      cz: -0.006,
      rx: 0.052,
      rz: 0.052,
      thickness: 0.42,
    },
  ];
  const bodySkinMat = materials.bodySkin || materials.skin;
  const chestSkinGeo = createLoftedGeometry(chestSkinSections, 40, { capTop: false, capBottom: true });
  const chestSkinMesh = new THREE.Mesh(chestSkinGeo, bodySkinMat);
  chestSkinMesh.name = 'LuciaUpperChestSkin';
  spine3.add(chestSkinMesh);

  // Graceful anatomical sculpted neck with flared trapezius base, subtle SCM contour, and warm submental jaw join
  const neckSections = [
    { y: -0.026, cx: 0, cz: -0.002, rx: 0.068, rz: 0.058, thickness: 0.38, uvV: 0.05 },
    {
      y: 0.004,
      cx: 0,
      cz: 0.001,
      rx: 0.052,
      rz: 0.050,
      thickness: 0.42,
      uvV: 0.25,
      shapeFn: (th) => {
        const scm = gauss(Math.abs(th), 0.70, 0.30) * 0.0030;
        const throatHollow = Math.cos(th) > 0.7 ? -gauss(th, 0, 0.22) * 0.0032 : 0;
        return { dz: scm + throatHollow };
      },
    },
    {
      y: 0.046,
      cx: 0,
      cz: 0.003,
      rx: 0.0435,
      rz: 0.046,
      thickness: 0.46,
      uvV: 0.56,
      shapeFn: (th) => {
        const scm = gauss(Math.abs(th), 0.90, 0.30) * 0.0024;
        return { dz: scm };
      },
    },
    { y: 0.086, cx: 0, cz: 0.002, rx: 0.045, rz: 0.0475, thickness: 0.44, uvV: 0.86 },
    { y: 0.118, cx: 0, cz: 0.000, rx: 0.046, rz: 0.0485, thickness: 0.40, uvV: 1.0 },
  ];
  const neckGeo = createLoftedGeometry(neckSections, 36, { capTop: true, capBottom: true });
  const neckMesh = new THREE.Mesh(neckGeo, bodySkinMat);
  neckMesh.name = 'LuciaNeckSkin';
  neck.add(neckMesh);

  return chestSkinMesh;
}

/**
 * Build Lucia's ribbed off-white athletic racerback tank top over spine1 -> spine2 -> spine3.
 */
function buildRibbedTankTop(spine2, spine3, materials) {
  // Lower torso / waist portion on spine2 (snug inside denim waist & cleanly clear inside open leather jacket)
  const lowerTorsoSections = [
    { y: -0.065, cx: 0, cz: 0.002, rx: 0.118, rz: 0.088 },
    {
      y: -0.015,
      cx: 0,
      cz: 0.002,
      rx: 0.107,
      rz: 0.082,
      shapeFn: (th) => ({ dz: Math.cos(th) < -0.5 ? 0.005 * Math.exp(-(((Math.abs(th) - Math.PI) / 0.35) ** 2)) : 0 }),
    },
    {
      y: 0.048,
      cx: 0,
      cz: 0.003,
      rx: 0.115,
      rz: 0.088,
      shapeFn: (th) => ({ dz: Math.cos(th) < -0.5 ? 0.006 * Math.exp(-(((Math.abs(th) - Math.PI) / 0.35) ** 2)) : 0 }),
    },
    {
      y: 0.118,
      cx: 0,
      cz: 0.004,
      rx: 0.128,
      rz: 0.098,
    },
    {
      y: 0.175,
      cx: 0,
      cz: 0.004,
      rx: 0.138,
      rz: 0.104,
    },
  ];
  const lowerTankGeo = createLoftedGeometry(lowerTorsoSections, 44, { capBottom: true, capTop: true, uvScaleU: 1.0, uvScaleV: 1.0 });
  const lowerTankMesh = new THREE.Mesh(lowerTankGeo, materials.tankTop);
  lowerTankMesh.name = 'LuciaTankTopWaist';
  spine2.add(lowerTankMesh);

  // Upper ribcage / athletic natural bust / scooped neckline on spine3 (y=0 is chestY=1.24)
  const bustSections = [
    { y: -0.075, cx: 0, cz: 0.004, rx: 0.136, rz: 0.104 },
    {
      y: -0.032,
      cx: 0,
      cz: 0.006,
      rx: 0.143,
      rz: 0.108,
      shapeFn: (th) => {
        const front = Math.max(0, Math.cos(th));
        const absTh = Math.abs(th);
        // Under-bust contour curve
        const cup = (gauss(absTh, 0.44, 0.32) * 0.022) * front;
        const spineGroove = Math.cos(th) < -0.5 ? 0.008 * gauss(Math.abs(th) - Math.PI, 0, 0.28) : 0;
        return { dz: cup + spineGroove };
      },
    },
    {
      y: 0.008,
      cx: 0,
      cz: 0.008,
      rx: 0.148,
      rz: 0.110,
      shapeFn: (th) => {
        const front = Math.max(0, Math.cos(th));
        const absTh = Math.abs(th);
        // Natural athletic female bust projection (realistic, grounded, zero exaggeration)
        const cup = (gauss(absTh, 0.46, 0.34) * 0.044) * front;
        const cleavage = gauss(absTh, 0, 0.17) * -0.009 * front;
        const spineGroove = Math.cos(th) < -0.5 ? 0.009 * gauss(Math.abs(th) - Math.PI, 0, 0.28) : 0;
        return { dz: cup + cleavage + spineGroove };
      },
    },
    {
      y: 0.052,
      cx: 0,
      cz: 0.006,
      rx: 0.149,
      rz: 0.104,
      shapeFn: (th) => {
        const front = Math.max(0, Math.cos(th));
        const absTh = Math.abs(th);
        const upperSlope = (gauss(absTh, 0.46, 0.36) * 0.028) * front;
        // Scooped tank neckline dips gracefully in front center
        const scoopDip = front > 0.35 ? -Math.pow(front, 1.8) * 0.036 : 0;
        return { dz: upperSlope, dy: scoopDip };
      },
    },
    {
      y: 0.092,
      cx: 0,
      cz: 0.002,
      rx: 0.144,
      rz: 0.092,
      shapeFn: (th) => {
        const front = Math.max(0, Math.cos(th));
        const scoopDip = front > 0.25 ? -Math.pow(front, 1.6) * 0.044 : 0;
        return { dy: scoopDip };
      },
    },
  ];
  const upperTankGeo = createLoftedGeometry(bustSections, 48, { capBottom: true, capTop: false, uvScaleU: 1.0, uvScaleV: 1.0 });
  const upperTankMesh = new THREE.Mesh(upperTankGeo, materials.tankTop);
  upperTankMesh.name = 'LuciaTankTopBust';
  spine3.add(upperTankMesh);

  // Sculpted racerback athletic tank shoulder straps curving cleanly over clavicles into upper back
  for (const sideSign of [1, -1]) {
    const strapPts = [
      new THREE.Vector3(sideSign * 0.088, 0.055, 0.098),
      new THREE.Vector3(sideSign * 0.094, 0.118, 0.068),
      new THREE.Vector3(sideSign * 0.098, 0.152, 0.008),
      new THREE.Vector3(sideSign * 0.072, 0.132, -0.064),
      new THREE.Vector3(sideSign * 0.032, 0.072, -0.092),
    ];
    const strapGeo = createCurvedLoft(strapPts, {
      tubularSegments: 18,
      radialSegments: 8,
      radiusFn: () => [0.0055, 0.0175],
    });
    const strapMesh = new THREE.Mesh(strapGeo, materials.tankTop);
    strapMesh.name = sideSign > 0 ? 'LeftTankStrap' : 'RightTankStrap';
    spine3.add(strapMesh);
  }
}

/**
 * Build Lucia's cropped fitted Vice City dark charcoal-burgundy biker/bomber jacket (worn open!),
 * complete with sculpted notch lapels, collar, metallic zipper hardware, pockets, and epaulets.
 */
function buildCroppedLeatherJacket(spine2, spine3, materials) {
  const jacketGroup = new THREE.Group();
  jacketGroup.name = 'LuciaLeatherJacketTorso';
  spine3.add(jacketGroup);

  // Open-front sculpted jacket torso shell wrapping smoothly from cropped waist hem (y=-0.195 relative to spine3)
  // around the back and sides, opening cleanly along front edges (|theta| = 0.34..0.52) to showcase the ribbed tank top!
  const segV = 28;
  const segU = 44;
  const cols = segU + 1;
  const rows = segV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices = [];

  for (let iv = 0; iv <= segV; iv++) {
    const vf = iv / segV; // 0 = cropped bottom hem (world Y=1.045), 1 = shoulder/collar top (world Y=1.40)
    const y = THREE.MathUtils.lerp(-0.195, 0.160, vf);

    // Anatomical outer jacket silhouette profile (clean outer leather clearance over tank waist -> zero clipping!)
    const waistTaper = Math.exp(-(((vf - 0.18) / 0.24) ** 2));
    const chestFull = Math.exp(-(((vf - 0.62) / 0.28) ** 2));
    const shoulderCap = THREE.MathUtils.smoothstep(vf, 0.72, 1.0);
    const hemFlare = Math.pow(Math.max(0, 1.0 - vf / 0.28), 1.6) * 0.008;

    const rx = 0.146 - waistTaper * 0.004 + chestFull * 0.024 + shoulderCap * 0.018 + hemFlare;
    const rz = 0.116 - waistTaper * 0.003 + chestFull * 0.022 - shoulderCap * 0.016 + hemFlare * 0.7;

    // Front opening angle widens gently toward the top collar (clean V-frame revealing tank top + necklace)
    const openHalfAngle = THREE.MathUtils.lerp(0.32, 0.56, Math.pow(vf, 1.25));
    // Sweep theta from +openHalfAngle around +X (left), across PI (back -Z), around -X (right) to (2PI - openHalfAngle)
    const sweepSpan = Math.PI * 2 - openHalfAngle * 2;

    for (let iu = 0; iu <= segU; iu++) {
      const uf = iu / segU;
      const theta = openHalfAngle + uf * sweepSpan;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      let px = sinT * rx;
      let pz = cosT * rz + 0.004;
      let py = y;

      // Subtle bust draping relief on open front leather panels
      if (cosT > 0.15) {
        const bustBump = Math.exp(-(((vf - 0.56) / 0.20) ** 2)) * cosT * 0.024;
        pz += bustBump;
      }

      // Natural leather fold creases near waist & shoulder blades
      const panelFold = Math.sin(vf * 16.0 + Math.abs(sinT) * 4.0) * 0.0018 * (1.0 - shoulderCap);
      px += sinT * panelFold;
      pz += cosT * panelFold;

      // Clean angled biker lapel fold outward near upper front edge
      const edgeDist = Math.min(uf, 1.0 - uf);
      if (edgeDist < 0.08 && vf > 0.55) {
        const lapelFlare = (1.0 - edgeDist / 0.08) * THREE.MathUtils.smoothstep(vf, 0.55, 0.92) * 0.014;
        px += Math.sign(sinT) * lapelFlare * 0.7;
        pz += lapelFlare * 0.85;
      }

      // Drop front neckline smoothly toward shoulder seam at top
      if (vf > 0.82 && cosT < -0.2) {
        py += 0.012 * THREE.MathUtils.smoothstep(vf, 0.82, 1.0) * (-cosT);
      }

      const idx = iv * cols + iu;
      positions[idx * 3] = px;
      positions[idx * 3 + 1] = py;
      positions[idx * 3 + 2] = pz;
      uvs[idx * 2] = uf * 2.2;
      uvs[idx * 2 + 1] = vf * 1.4;
    }
  }

  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * cols + iu;
      const b = (iv + 1) * cols + iu;
      const c = (iv + 1) * cols + (iu + 1);
      const d = iv * cols + (iu + 1);
      // Theta increases from +X toward -Z -> d-a points clockwise around +Y; b-a points +Y -> (b-a)x(d-a) points OUTWARD!
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const shellGeo = new THREE.BufferGeometry();
  shellGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  shellGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  shellGeo.setIndex(indices);
  shellGeo.computeVertexNormals();
  const shellMesh = new THREE.Mesh(shellGeo, materials.jacket);
  shellMesh.name = 'LuciaJacketBodyShell';
  jacketGroup.add(shellMesh);

  // Sculpted standing biker collar wrapping neatly around the back & sides of her neck (sleek, flush, zero protrusions!)
  const collarPts = [
    new THREE.Vector3(0.088, 0.148, 0.058),
    new THREE.Vector3(0.084, 0.162, 0.008),
    new THREE.Vector3(0.060, 0.174, -0.048),
    new THREE.Vector3(0.0, 0.178, -0.066),
    new THREE.Vector3(-0.060, 0.174, -0.048),
    new THREE.Vector3(-0.084, 0.162, 0.008),
    new THREE.Vector3(-0.088, 0.148, 0.058),
  ];
  const collarGeo = createCurvedLoft(collarPts, {
    tubularSegments: 26,
    radialSegments: 10,
    radiusFn: (t) => {
      const mid = Math.sin(t * Math.PI);
      return [0.0075 + mid * 0.003, 0.016 + mid * 0.006];
    },
  });
  const collarMesh = new THREE.Mesh(collarGeo, materials.jacket);
  collarMesh.name = 'LuciaJacketCollar';
  jacketGroup.add(collarMesh);

  // Thick leather hem band trim + folded biker lapels + metallic gunmetal zipper tracks along open front edges
  for (const sideSign of [1, -1]) {
    // Open front edge leather placket + metallic zipper track (matched to expanded outer jacket shell)
    const zipPts = [
      new THREE.Vector3(sideSign * 0.048, -0.194, 0.118),
      new THREE.Vector3(sideSign * 0.058, -0.090, 0.123),
      new THREE.Vector3(sideSign * 0.072, 0.015, 0.142),
      new THREE.Vector3(sideSign * 0.084, 0.102, 0.114),
      new THREE.Vector3(sideSign * 0.088, 0.146, 0.064),
    ];
    const placketGeo = createCurvedLoft(zipPts, {
      tubularSegments: 22,
      radialSegments: 8,
      radiusFn: () => [0.0072, 0.0055],
    });
    jacketGroup.add(new THREE.Mesh(placketGeo, materials.jacket));

    // Metallic zipper track right along the front edge
    const metalZipPts = zipPts.map((p) => p.clone().add(new THREE.Vector3(-sideSign * 0.0035, 0, 0.0045)));
    const metalZipGeo = createCurvedLoft(metalZipPts, {
      tubularSegments: 22,
      radialSegments: 6,
      radiusFn: () => [0.0024, 0.0020],
    });
    jacketGroup.add(new THREE.Mesh(metalZipGeo, materials.hardware));

    // Sleek folded leather notch lapel lying cleanly flush against chest panel
    const lapelPts = [
      new THREE.Vector3(sideSign * 0.090, 0.142, 0.068),
      new THREE.Vector3(sideSign * 0.112, 0.095, 0.114),
      new THREE.Vector3(sideSign * 0.082, 0.032, 0.136),
    ];
    const lapelGeo = createCurvedLoft(lapelPts, {
      tubularSegments: 12,
      radialSegments: 8,
      radiusFn: (t) => [0.0052, 0.013 * (0.45 + 0.55 * Math.sin(t * Math.PI))],
    });
    jacketGroup.add(new THREE.Mesh(lapelGeo, materials.jacket));

    // Metallic lapel snap button stud
    const snapGeo = new THREE.CylinderGeometry(0.0048, 0.0048, 0.0032, 14);
    snapGeo.rotateX(Math.PI * 0.5);
    const snapMesh = new THREE.Mesh(snapGeo, materials.hardware);
    snapMesh.position.set(sideSign * 0.110, 0.094, 0.120);
    jacketGroup.add(snapMesh);

    // Sleek tailored shoulder epaulet strap hugging slim feminine shoulder line
    const epPts = [
      new THREE.Vector3(sideSign * 0.092, 0.150, 0.002),
      new THREE.Vector3(sideSign * 0.126, 0.148, -0.004),
      new THREE.Vector3(sideSign * 0.154, 0.138, -0.007),
    ];
    const epGeo = createCurvedLoft(epPts, {
      tubularSegments: 10,
      radialSegments: 8,
      radiusFn: () => [0.004, 0.011],
    });
    jacketGroup.add(new THREE.Mesh(epGeo, materials.jacket));

    // Slanted metallic chest pocket zipper accent (cleanly flush on outer expanded leather shell)
    const pocketZipPts = [
      new THREE.Vector3(sideSign * 0.106, -0.078, 0.120),
      new THREE.Vector3(sideSign * 0.142, -0.145, 0.088),
    ];
    const pocketZipGeo = createCurvedLoft(pocketZipPts, {
      tubularSegments: 8,
      radialSegments: 6,
      radiusFn: () => [0.0024, 0.0024],
    });
    jacketGroup.add(new THREE.Mesh(pocketZipGeo, materials.hardware));
  }

  // Dangling metallic zipper pull tab on left bottom front edge
  const pullGeo = new THREE.BoxGeometry(0.0055, 0.018, 0.0025);
  const pullMesh = new THREE.Mesh(pullGeo, materials.hardware);
  pullMesh.position.set(0.045, -0.184, 0.126);
  pullMesh.rotation.z = 0.12;
  jacketGroup.add(pullMesh);

  // Subtle ribbed/leather cropped bottom waist cuff trim (matched cleanly outside tank top!)
  const hemPts = [];
  for (let i = 0; i <= 24; i++) {
    const t = i / 24;
    const th = 0.32 + t * (Math.PI * 2 - 0.64);
    hemPts.push(new THREE.Vector3(Math.sin(th) * 0.152, -0.194, Math.cos(th) * 0.120 + 0.004));
  }
  const hemGeo = createCurvedLoft(hemPts, {
    tubularSegments: 30,
    radialSegments: 8,
    radiusFn: () => [0.009, 0.011],
  });
  jacketGroup.add(new THREE.Mesh(hemGeo, materials.jacket));
}

/**
 * Build delicate layered 18k gold chain necklace with small hammered coin medallion surface-snapped
 * via local raycasting directly +2.2mm flush onto Lucia's clavicle & upper sternum (zero clipping, zero floating!).
 */
function buildGoldNecklace(spine3, materials, chestSkinMesh) {
  const neckChainGroup = new THREE.Group();
  neckChainGroup.name = 'LuciaGoldNecklace';
  spine3.add(neckChainGroup);

  // Local-space raycaster snapping front catenary points strictly +2.2mm proud of chestSkinMesh
  chestSkinMesh.updateMatrixWorld(true);
  const ray = new THREE.Raycaster();
  const invSpine = spine3.matrixWorld.clone().invert();
  const snapToChest = (x, y, fallbackZ, lift = 0.0026) => {
    const oW = new THREE.Vector3(x, y, 0.25).applyMatrix4(spine3.matrixWorld);
    const tW = new THREE.Vector3(x, y, -0.05).applyMatrix4(spine3.matrixWorld);
    const dir = tW.sub(oW).normalize();
    ray.set(oW, dir);
    const hits = ray.intersectObject(chestSkinMesh, false);
    if (hits.length > 0) {
      const pLocal = hits[0].point.clone().applyMatrix4(invSpine);
      return new THREE.Vector3(x, y, pLocal.z + lift);
    }
    return new THREE.Vector3(x, y, fallbackZ);
  };

  function buildSnappedChain(dipY, spreadX, radius, samples = 13) {
    const pts = [];
    // Back-left neck wrap anchoring smoothly behind trapezius
    pts.push(new THREE.Vector3(0.050, 0.174, -0.036));
    pts.push(snapToChest(0.056, 0.166, 0.038, 0.0042));
    // Front clavicle-to-sternum catenary snapped strictly flush onto skin!
    for (let i = 0; i <= samples; i++) {
      const s = 1.0 - (i / samples) * 2.0; // +1 (left clavicle) .. 0 (sternum) .. -1 (right clavicle)
      const x = s * spreadX;
      const y = dipY + Math.pow(Math.abs(s), 1.65) * (0.160 - dipY);
      pts.push(snapToChest(x, y, 0.088, 0.0040));
    }
    pts.push(snapToChest(-0.056, 0.166, 0.038, 0.0042));
    pts.push(new THREE.Vector3(-0.050, 0.174, -0.036));

    const geo = createCurvedLoft(pts, {
      tubularSegments: 44,
      radialSegments: 8,
      radiusFn: () => [radius, radius],
    });
    return new THREE.Mesh(geo, materials.gold);
  }

  // Shorter delicate collarbone chain + longer layered sternum pendant chain
  neckChainGroup.add(buildSnappedChain(0.112, 0.054, 0.00145, 14));
  neckChainGroup.add(buildSnappedChain(0.074, 0.056, 0.00135, 16));

  // Small hammered 18k gold coin medallion pendant resting cleanly flush at sternum dip
  const medPos = snapToChest(0.0, 0.064, 0.096, 0.0032);
  const medallionGeo = new THREE.CylinderGeometry(0.0072, 0.0072, 0.0016, 20);
  medallionGeo.rotateX(Math.PI * 0.5 - 0.12);
  const medallion = new THREE.Mesh(medallionGeo, materials.gold);
  medallion.position.copy(medPos);
  neckChainGroup.add(medallion);
}

/**
 * Build sculpted leather jacket sleeves, exposed athletic forearms, wrists, luxury watch (left),
 * sculpted anatomical hands with 5 articulated fingers per hand, and illuminated Vice City smartphone (right).
 */
function buildArmsHandsAndProps(joints, materials) {
  let phoneLight = null;

  for (const sideSign of [1, -1]) {
    const isLeft = sideSign > 0;
    const shoulder = isLeft ? joints.leftShoulder : joints.rightShoulder;
    const elbow = isLeft ? joints.leftElbow : joints.rightElbow;
    const wrist = isLeft ? joints.leftWrist : joints.rightWrist;

    // 1. Sleek Tailored Feminine Leather Jacket Sleeve (slim athletic shoulder cap -> fitted bicep -> smooth elbow)
    const shoulderDomeGeo = new THREE.SphereGeometry(0.045, 24, 18);
    shoulderDomeGeo.scale(0.92, 0.94, 0.98);
    const shoulderDome = new THREE.Mesh(shoulderDomeGeo, materials.jacket);
    shoulderDome.position.set(-sideSign * 0.012, -0.004, 0.0);
    shoulder.add(shoulderDome);

    const upperSleeveSections = [
      { y: 0.032, cx: -sideSign * 0.020, cz: 0, rx: 0.032, rz: 0.036 },
      { y: 0.012, cx: -sideSign * 0.012, cz: 0, rx: 0.044, rz: 0.046 },
      { y: -0.020, cx: -sideSign * 0.004, cz: 0, rx: 0.046, rz: 0.047 },
      { y: -0.085, cx: 0, cz: 0, rx: 0.044, rz: 0.045 },
      { y: -0.160, cx: 0, cz: 0.002, rx: 0.041, rz: 0.042 },
      { y: -0.235, cx: 0, cz: 0.001, rx: 0.039, rz: 0.040 },
      { y: -0.276, cx: 0, cz: -0.001, rx: 0.038, rz: 0.039 },
    ];
    const upperSleeveGeo = createLoftedGeometry(upperSleeveSections, 28, { capTop: true, capBottom: true });
    const upperSleeveMesh = new THREE.Mesh(upperSleeveGeo, materials.jacket);
    upperSleeveMesh.name = isLeft ? 'LeftUpperJacketSleeve' : 'RightUpperJacketSleeve';
    shoulder.add(upperSleeveMesh);

    // Sleek rounded elbow leather gusset bridging upper & lower sleeve seamlessly on bend
    const elbowGussetGeo = new THREE.SphereGeometry(0.0395, 22, 16);
    elbowGussetGeo.scale(0.98, 1.04, 1.02);
    const elbowGusset = new THREE.Mesh(elbowGussetGeo, materials.jacket);
    elbowGusset.position.set(0, 0.002, -0.002);
    elbow.add(elbowGusset);

    // 2. Fitted Forearm Leather Sleeve ending in stitched cuff
    const lowerSleeveSections = [
      { y: 0.018, cx: 0, cz: -0.001, rx: 0.038, rz: 0.039 },
      { y: -0.038, cx: 0, cz: 0.001, rx: 0.038, rz: 0.040 },
      { y: -0.105, cx: 0, cz: 0.002, rx: 0.035, rz: 0.037 },
      { y: -0.158, cx: 0, cz: 0.001, rx: 0.033, rz: 0.035 },
    ];
    const lowerSleeveGeo = createLoftedGeometry(lowerSleeveSections, 26, { capTop: true, capBottom: true });
    const lowerSleeveMesh = new THREE.Mesh(lowerSleeveGeo, materials.jacket);
    lowerSleeveMesh.name = isLeft ? 'LeftLowerJacketSleeve' : 'RightLowerJacketSleeve';
    elbow.add(lowerSleeveMesh);

    // Leather sleeve cuff band + metallic cuff zipper accent
    const cuffGeo = new THREE.TorusGeometry(0.0335, 0.005, 10, 24);
    cuffGeo.rotateX(Math.PI * 0.5);
    const cuffMesh = new THREE.Mesh(cuffGeo, materials.jacket);
    cuffMesh.position.set(0, -0.158, 0.001);
    elbow.add(cuffMesh);

    const cuffZipGeo = new THREE.BoxGeometry(0.004, 0.050, 0.004);
    const cuffZip = new THREE.Mesh(cuffZipGeo, materials.hardware);
    cuffZip.position.set(sideSign * 0.033, -0.132, -0.006);
    elbow.add(cuffZip);

    // 3. Exposed Skin Forearm & Slender Wrist (extending seamlessly out of jacket sleeve down to wrist!)
    const limbSkinMat = materials.bodySkin || materials.skin;
    const forearmSkinSections = [
      { y: -0.140, cx: 0, cz: 0.001, rx: 0.031, rz: 0.032, thickness: 0.34 },
      { y: -0.195, cx: 0, cz: 0.001, rx: 0.027, rz: 0.026, thickness: 0.42 },
      { y: -0.244, cx: 0, cz: 0.001, rx: 0.0255, rz: 0.0205, thickness: 0.52 },
    ];
    const forearmSkinGeo = createLoftedGeometry(forearmSkinSections, 24, { capTop: true, capBottom: true });
    const forearmSkinMesh = new THREE.Mesh(forearmSkinGeo, limbSkinMat);
    forearmSkinMesh.name = isLeft ? 'LeftForearmSkin' : 'RightForearmSkin';
    elbow.add(forearmSkinMesh);

    // 4. Sculpted Anatomical Hand (Palm + 5 Articulated Multi-Segment Fingers with Knuckles!)
    const handGroup = new THREE.Group();
    handGroup.name = isLeft ? 'LeftHand' : 'RightHand';
    wrist.add(handGroup);

    // Sculpted palm loft (metacarpal arch + thenar thumb muscle fullness)
    const palmSections = [
      { y: 0.008, cx: 0, cz: 0.000, rx: 0.024, rz: 0.018, thickness: 0.52 },
      {
        y: -0.024,
        cx: -sideSign * 0.003,
        cz: 0.003,
        rx: 0.034,
        rz: 0.016,
        thickness: 0.58,
        shapeFn: (th) => ({
          // Slight thenar pad toward inner thumb side (-sideSign)
          dz: Math.cos(th) > 0 && Math.sin(th) * (-sideSign) > 0 ? 0.0045 : 0,
        }),
      },
      { y: -0.062, cx: 0, cz: 0.001, rx: 0.038, rz: 0.0135, thickness: 0.65 },
      { y: -0.078, cx: 0, cz: 0.000, rx: 0.035, rz: 0.0115, thickness: 0.72 },
    ];
    const palmGeo = createLoftedGeometry(palmSections, 22, { capTop: true, capBottom: true });
    handGroup.add(new THREE.Mesh(palmGeo, limbSkinMat));

    // Helper: create an articulated 3-segment curved finger with subtle knuckle swells & high SSS thickness
    const buildFinger = (rootPos, segLengths, baseRadius, curls, splayZ, yawY = 0) => {
      const fRoot = new THREE.Group();
      fRoot.position.copy(rootPos);
      fRoot.rotation.set(curls[0], yawY, splayZ);
      handGroup.add(fRoot);

      let parent = fRoot;
      for (let s = 0; s < segLengths.length; s++) {
        const len = segLengths[s];
        const r0 = baseRadius * (1.0 - s * 0.16);
        const r1 = baseRadius * (1.0 - (s + 1) * 0.17);
        const segGeo = createLoftedGeometry(
          [
            { y: 0.002, rx: r0 * 1.06, rz: r0 * 0.98, thickness: 0.74 }, // knuckle swell
            { y: -len * 0.5, rx: (r0 + r1) * 0.48, rz: (r0 + r1) * 0.44, thickness: 0.80 },
            { y: -len, rx: r1 * (s === segLengths.length - 1 ? 0.78 : 1.02), rz: r1 * 0.85, thickness: 0.86 },
          ],
          12,
          { capTop: true, capBottom: true }
        );
        parent.add(new THREE.Mesh(segGeo, limbSkinMat));

        if (s < segLengths.length - 1) {
          const nextJoint = new THREE.Group();
          nextJoint.position.set(0, -len, 0);
          nextJoint.rotation.x = curls[s + 1] ?? 0.25;
          parent.add(nextJoint);
          parent = nextJoint;
        }
      }
    };

    if (isLeft) {
      // LEFT HAND: Confidently resting on left hip (gracefully spread fingers curving gently inward!)
      const fingerSpecs = [
        // [xOff, yOff, zOff, [l1,l2,l3], r, [c1,c2,c3], splayZ]
        [-0.028, -0.072, 0.002, [0.030, 0.022, 0.018], 0.0072, [0.28, 0.35, 0.28], -0.14], // index
        [-0.009, -0.076, 0.002, [0.034, 0.024, 0.019], 0.0074, [0.34, 0.38, 0.30], -0.04], // middle
        [0.011, -0.074, 0.001, [0.031, 0.022, 0.018], 0.0070, [0.40, 0.42, 0.32], 0.06], // ring
        [0.028, -0.068, -0.001, [0.025, 0.018, 0.015], 0.0062, [0.46, 0.46, 0.34], 0.16], // pinky
      ];
      for (const [fx, fy, fz, lens, rad, curls, splay] of fingerSpecs) {
        buildFinger(new THREE.Vector3(fx, fy, fz), lens, rad, curls, splay);
      }
      // Left thumb hooked naturally behind/along hip crest
      buildFinger(new THREE.Vector3(-0.034, -0.034, 0.010), [0.028, 0.024], 0.0086, [0.22, 0.26], -0.68, 0.45);

      // LUXURY SPORTS WATCH on Left Wrist (brushed steel/gold bezel, dark dial, segmented bracelet)
      const watchGroup = new THREE.Group();
      watchGroup.name = 'LuciaLuxuryWatch';
      watchGroup.position.set(0, 0.018, 0.001);
      wrist.add(watchGroup);

      const bandGeo = new THREE.TorusGeometry(0.0255, 0.0042, 10, 28);
      bandGeo.scale(1.04, 0.85, 1.45);
      bandGeo.rotateX(Math.PI * 0.5);
      watchGroup.add(new THREE.Mesh(bandGeo, materials.hardware));

      // Gold center bracelet link accent
      const goldBandGeo = new THREE.TorusGeometry(0.0262, 0.0022, 8, 28);
      goldBandGeo.scale(1.04, 0.85, 1.0);
      goldBandGeo.rotateX(Math.PI * 0.5);
      watchGroup.add(new THREE.Mesh(goldBandGeo, materials.gold));

      // Watch case & bezel sitting on dorsal wrist side (-Z / outer side)
      const caseGeo = new THREE.CylinderGeometry(0.0145, 0.0145, 0.0065, 24);
      caseGeo.rotateX(Math.PI * 0.5);
      const watchCase = new THREE.Mesh(caseGeo, materials.gold);
      watchCase.position.set(0.0, 0.0, -0.0225);
      watchGroup.add(watchCase);

      const dialGeo = new THREE.CylinderGeometry(0.0118, 0.0118, 0.0072, 24);
      dialGeo.rotateX(Math.PI * 0.5);
      const watchDial = new THREE.Mesh(dialGeo, materials.phoneBody);
      watchDial.position.set(0.0, 0.0, -0.0228);
      watchGroup.add(watchDial);

      // Tiny gold hands on dial
      const hand1 = new THREE.Mesh(new THREE.BoxGeometry(0.0014, 0.008, 0.001), materials.gold);
      hand1.position.set(0.0015, 0.002, -0.0266);
      hand1.rotation.z = -0.5;
      watchGroup.add(hand1);
    } else {
      // RIGHT HAND: Natural relaxed grip cradling her illuminated Vice City Smartphone!
      // Smartphone sits nestled cleanly inside palm facing +Z / slightly inward, fingers supporting back cleanly
      const phoneGroup = new THREE.Group();
      phoneGroup.name = 'LuciaViceCityPhone';
      phoneGroup.position.set(0.004, -0.068, 0.033);
      phoneGroup.rotation.set(-0.18, 0.14, 0.05);
      handGroup.add(phoneGroup);

      // Sleek titanium phone frame
      const phoneChassis = new THREE.Mesh(new THREE.BoxGeometry(0.070, 0.144, 0.0075), materials.phoneBody);
      phoneChassis.castShadow = true;
      phoneChassis.receiveShadow = true;
      phoneGroup.add(phoneChassis);

      // Subtle metallic side bezel trim
      const phoneFrame = new THREE.Mesh(new THREE.BoxGeometry(0.0715, 0.1455, 0.0055), materials.hardware);
      phoneGroup.add(phoneFrame);

      // Illuminated Vice City Cyan Screen facing out (+Z)
      const screenMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.064, 0.136), materials.phoneScreen);
      screenMesh.position.set(0, 0, 0.0040);
      phoneGroup.add(screenMesh);

      // Triple rear camera module on back (-Z)
      const camBump = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.026, 0.0025), materials.phoneBody);
      camBump.position.set(0.018, 0.050, -0.0045);
      phoneGroup.add(camBump);
      for (const [cx, cy] of [
        [0.013, 0.056],
        [0.013, 0.044],
        [0.023, 0.050],
      ]) {
        const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.0042, 0.0042, 0.003, 14), materials.hardware);
        lens.rotation.x = Math.PI * 0.5;
        lens.position.set(cx, cy, -0.0056);
        phoneGroup.add(lens);
      }

      // Subtle cyan PointLight illuminating Lucia's fingers and jacket lapel edge!
      phoneLight = new THREE.PointLight(0x38e8ff, 0.35, 0.65, 2.0);
      phoneLight.name = 'PhoneScreenLight';
      phoneLight.position.set(0, 0.01, 0.075);
      phoneGroup.add(phoneLight);

      // Right fingers curled cleanly against the back of the titanium housing (zero screen clipping!)
      const gripSpecs = [
        [0.028, -0.070, 0.004, [0.030, 0.022, 0.018], 0.0072, [-0.22, -0.28, -0.24], 0.12], // index
        [0.010, -0.074, 0.004, [0.034, 0.024, 0.019], 0.0074, [-0.26, -0.32, -0.26], 0.03], // middle
        [-0.010, -0.072, 0.003, [0.031, 0.022, 0.018], 0.0070, [-0.28, -0.34, -0.28], -0.04], // ring
        [-0.027, -0.066, 0.002, [0.025, 0.018, 0.015], 0.0062, [-0.30, -0.36, -0.30], -0.10], // pinky
      ];
      for (const [fx, fy, fz, lens, rad, curls, splay] of gripSpecs) {
        buildFinger(new THREE.Vector3(fx, fy, fz), lens, rad, curls, splay);
      }
      // Right thumb cradling inner phone side bezel cleanly beside the glowing display
      buildFinger(new THREE.Vector3(0.036, -0.032, 0.016), [0.028, 0.024], 0.0086, [-0.28, -0.22], 0.36, -0.28);
    }
  }

  return { phoneLight };
}

/**
 * Build Lucia's high-waisted distressed indigo denim jeans (pelvis, glutes, belt + brass buckle,
 * belt loops, rear pockets, thighs, knees, and calves tucking into boots).
 */
function buildDenimJeans(joints, materials) {
  const { pelvis, leftHip, leftKnee, rightHip, rightKnee } = joints;

  // 1. High-Waisted Denim Pelvis / Hips / Sculpted Glutes (smooth V-tapered crotch saddle -> zero boxy slab!)
  const pelvisSections = [
    {
      y: -0.118,
      cx: 0,
      cz: -0.006,
      rx: 0.046,
      rz: 0.072,
    },
    {
      y: -0.088,
      cx: 0,
      cz: -0.005,
      rx: 0.132,
      rz: 0.102,
      shapeFn: (th) => {
        const back = Math.max(0, -Math.cos(th));
        const absSin = Math.abs(Math.sin(th));
        const glute = back * gauss(absSin, 0.46, 0.36) * 0.020;
        const cleft = back > 0.6 ? -gauss(absSin, 0, 0.16) * 0.010 : 0;
        return { dz: -(glute + cleft) };
      },
    },
    {
      y: -0.030,
      cx: 0,
      cz: -0.004,
      rx: 0.174,
      rz: 0.116,
      shapeFn: (th) => {
        const back = Math.max(0, -Math.cos(th));
        const absSin = Math.abs(Math.sin(th));
        const glute = back * gauss(absSin, 0.48, 0.38) * 0.030;
        const cleft = back > 0.6 ? -gauss(absSin, 0, 0.15) * 0.013 : 0;
        return { dz: -(glute + cleft) };
      },
    },
    {
      y: 0.048,
      cx: 0,
      cz: -0.001,
      rx: 0.162,
      rz: 0.109,
      shapeFn: (th) => {
        const back = Math.max(0, -Math.cos(th));
        const absSin = Math.abs(Math.sin(th));
        const upperGlute = back * gauss(absSin, 0.46, 0.38) * 0.016;
        return { dz: -upperGlute };
      },
    },
    {
      y: 0.108,
      cx: 0,
      cz: 0.002,
      rx: 0.138,
      rz: 0.097,
    },
    {
      y: 0.136, // High-waisted denim top edge at Y = 1.036
      cx: 0,
      cz: 0.002,
      rx: 0.128,
      rz: 0.093,
    },
  ];
  const pelvisGeo = createLoftedGeometry(pelvisSections, 48, { capBottom: true, capTop: true, uvScaleU: 1.4, uvScaleV: 0.9 });
  const pelvisMesh = new THREE.Mesh(pelvisGeo, materials.denim);
  pelvisMesh.name = 'LuciaDenimPelvis';
  pelvis.add(pelvisMesh);

  // Dark Leather Belt + Brushed Brass/Gold Buckle + 5 Stitched Denim Belt Loops at y = +0.114
  const beltPts = [];
  const beltSteps = 32;
  for (let i = 0; i <= beltSteps; i++) {
    const th = (i / beltSteps) * Math.PI * 2;
    beltPts.push(new THREE.Vector3(Math.sin(th) * 0.136, 0.114, Math.cos(th) * 0.098 + 0.002));
  }
  const beltGeo = createCurvedLoft(beltPts, {
    tubularSegments: 40,
    radialSegments: 8,
    radiusFn: () => [0.0065, 0.0155],
    capStart: false,
    capEnd: false,
  });
  const beltMesh = new THREE.Mesh(beltGeo, materials.beltLeather);
  beltMesh.name = 'LuciaLeatherBelt';
  pelvis.add(beltMesh);

  // Brushed Gold/Brass Rectangular Belt Buckle centered on front waistband
  const buckleGroup = new THREE.Group();
  buckleGroup.position.set(0, 0.114, 0.103);
  pelvis.add(buckleGroup);
  const bTop = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.0045, 0.0055), materials.gold);
  bTop.position.y = 0.014;
  const bBot = bTop.clone();
  bBot.position.y = -0.014;
  const bLeft = new THREE.Mesh(new THREE.BoxGeometry(0.0048, 0.032, 0.0055), materials.gold);
  bLeft.position.x = 0.016;
  const bRight = bLeft.clone();
  bRight.position.x = -0.016;
  const bProng = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.0032, 0.004), materials.gold);
  bProng.position.set(-0.004, 0, 0.002);
  buckleGroup.add(bTop, bBot, bLeft, bRight, bProng);

  // 5 Denim Belt Loops around waistband
  const loopAngles = [0.46, -0.46, 1.52, -1.52, Math.PI];
  for (const ang of loopAngles) {
    const loopMesh = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.038, 0.009), materials.denim);
    loopMesh.position.set(Math.sin(ang) * 0.139, 0.114, Math.cos(ang) * 0.101 + 0.002);
    loopMesh.rotation.y = ang;
    pelvis.add(loopMesh);
  }

  // Flush curved front fly seam piping + brass denim button (zero boxy protruding block!)
  const flySeamPts = [
    new THREE.Vector3(0.003, 0.102, 0.100),
    new THREE.Vector3(0.003, 0.048, 0.109),
    new THREE.Vector3(0.002, -0.012, 0.112),
    new THREE.Vector3(0.0, -0.068, 0.102),
  ];
  const flySeamGeo = createCurvedLoft(flySeamPts, {
    tubularSegments: 12,
    radialSegments: 6,
    radiusFn: () => [0.0022, 0.0022],
  });
  pelvis.add(new THREE.Mesh(flySeamGeo, materials.denim));

  for (const sideSign of [1, -1]) {
    // Copper front pocket rivets
    const rivet = new THREE.Mesh(new THREE.CylinderGeometry(0.0035, 0.0035, 0.0035, 10), materials.gold);
    rivet.rotation.x = Math.PI * 0.5;
    rivet.position.set(sideSign * 0.088, 0.072, 0.088);
    pelvis.add(rivet);

    // Subtle contoured rear denim pocket seam piping hugging gluteal curvature cleanly (zero boxy slabs!)
    const pocketRimPts = [
      new THREE.Vector3(sideSign * 0.036, 0.044, -0.118),
      new THREE.Vector3(sideSign * 0.074, 0.046, -0.123),
      new THREE.Vector3(sideSign * 0.110, 0.036, -0.104),
      new THREE.Vector3(sideSign * 0.106, -0.032, -0.109),
      new THREE.Vector3(sideSign * 0.068, -0.050, -0.132),
      new THREE.Vector3(sideSign * 0.034, -0.030, -0.126),
      new THREE.Vector3(sideSign * 0.036, 0.044, -0.118),
    ];
    const pocketRimGeo = createCurvedLoft(pocketRimPts, {
      tubularSegments: 22,
      radialSegments: 6,
      radiusFn: () => [0.0032, 0.0026],
      capStart: false,
      capEnd: false,
    });
    pelvis.add(new THREE.Mesh(pocketRimGeo, materials.denim));
  }

  // 2. Sculpted Denim Thighs & Calves (Left & Right) with continuous hip & knee joint overlaps
  for (const sideSign of [1, -1]) {
    const isLeft = sideSign > 0;
    const hip = isLeft ? leftHip : rightHip;
    const knee = isLeft ? leftKnee : rightKnee;

    // Athletic tapered denim thigh (smooth upper hip flare merging cleanly into pelvis saddle!)
    const thighSections = [
      { y: 0.052, cx: -sideSign * 0.014, cz: -0.004, rx: 0.095, rz: 0.100 },
      { y: -0.015, cx: -sideSign * 0.008, cz: -0.002, rx: 0.093, rz: 0.097 },
      {
        y: -0.120,
        cx: 0,
        cz: 0.002,
        rx: 0.084,
        rz: 0.088,
        shapeFn: (th) => ({ dz: Math.cos(th) > 0 ? Math.cos(th) * 0.006 : 0 }),
      },
      { y: -0.240, cx: 0, cz: 0.002, rx: 0.072, rz: 0.075 },
      { y: -0.355, cx: 0, cz: 0.001, rx: 0.062, rz: 0.064 },
      { y: -0.418, cx: 0, cz: 0.000, rx: 0.058, rz: 0.060 }, // overlaps knee seamlessly!
    ];
    const thighGeo = createLoftedGeometry(thighSections, 32, { capTop: true, capBottom: true, uvScaleU: 1.0, uvScaleV: 1.4 });
    const thighMesh = new THREE.Mesh(thighGeo, materials.denim);
    thighMesh.name = isLeft ? 'LeftDenimThigh' : 'RightDenimThigh';
    hip.add(thighMesh);

    // Sculpted Denim Lower Leg / Calf (gastrocnemius fullness tapering cleanly into combat boot collar!)
    const calfSections = [
      { y: 0.032, cx: 0, cz: 0.002, rx: 0.058, rz: 0.060 }, // rounded knee overlap cap
      { y: -0.035, cx: 0, cz: 0.000, rx: 0.056, rz: 0.058 },
      {
        y: -0.135,
        cx: 0,
        cz: -0.006,
        rx: 0.060,
        rz: 0.064,
        shapeFn: (th) => ({
          // Athletic gastrocnemius calf contour in rear
          dz: Math.cos(th) < 0 ? Math.cos(th) * 0.009 : 0,
        }),
      },
      { y: -0.245, cx: 0, cz: -0.004, rx: 0.050, rz: 0.053 },
      { y: -0.330, cx: 0, cz: -0.001, rx: 0.044, rz: 0.046 }, // tucks deeply inside boot collar!
      { y: -0.385, cx: 0, cz: 0.000, rx: 0.041, rz: 0.043 },
    ];
    const calfGeo = createLoftedGeometry(calfSections, 30, { capTop: true, capBottom: true, uvScaleU: 0.9, uvScaleV: 1.4 });
    const calfMesh = new THREE.Mesh(calfGeo, materials.denim);
    calfMesh.name = isLeft ? 'LeftDenimCalf' : 'RightDenimCalf';
    knee.add(calfMesh);
  }
}

/**
 * Build detailed dark street combat boots (flat lugged rubber sole at exact local y = -0.085,
 * sculpted leather vamp/toe cap, tall collar shaft, metallic D-ring eyelets, and crisscrossed laces!)
 * PLUS the Leonida GPS Ankle Monitor + pulsing crimson LED on Lucia's RIGHT ankle!
 */
function buildBootsAndAnkleMonitor(joints, materials) {
  let ankleLedLight = null;

  for (const sideSign of [1, -1]) {
    const isLeft = sideSign > 0;
    const ankle = isLeft ? joints.leftAnkle : joints.rightAnkle;

    const bootGroup = new THREE.Group();
    bootGroup.name = isLeft ? 'LeftCombatBoot' : 'RightCombatBoot';
    ankle.add(bootGroup);

    // 1. Thick Lugged Rubber Outsole (bottom face strictly at EXACT local y = -0.085 -> world Y = 0.000!)
    // Rear chunky boot heel block
    const heelBlock = new THREE.Mesh(new THREE.BoxGeometry(0.082, 0.028, 0.084), materials.bootSole);
    heelBlock.position.set(0, -0.085 + 0.014, -0.024);
    bootGroup.add(heelBlock);

    // Forefoot thick lugged platform sole
    const forefootSoleGeo = new THREE.CylinderGeometry(0.048, 0.050, 0.022, 24);
    forefootSoleGeo.scale(0.96, 1.0, 1.65);
    const forefootSole = new THREE.Mesh(forefootSoleGeo, materials.bootSole);
    forefootSole.position.set(0, -0.085 + 0.011, 0.095);
    bootGroup.add(forefootSole);

    // Midfoot arch bridge connecting heel to forefoot
    const archSole = new THREE.Mesh(new THREE.BoxGeometry(0.072, 0.016, 0.070), materials.bootSole);
    archSole.position.set(0, -0.085 + 0.018, 0.032);
    bootGroup.add(archSole);

    // Subtle tread lugs along sole perimeter (stay strictly >= -0.085)
    for (let i = 0; i < 6; i++) {
      const lugZ = -0.054 + i * 0.042;
      const lug = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.008, 0.014), materials.bootSole);
      lug.position.set(0, -0.085 + 0.004, lugZ);
      bootGroup.add(lug);
    }

    // 2. Sculpted Leather Boot Upper Foot / Vamp / Reinforced Rounded Toe Box
    const footGeo = new THREE.SphereGeometry(0.056, 26, 18);
    footGeo.scale(0.84, 0.72, 1.85);
    const fPos = footGeo.attributes.position;
    for (let i = 0; i < fPos.count; i++) {
      const fy = fPos.getY(i);
      const fz = fPos.getZ(i);
      // Flatten underside cleanly onto sole top (y = -0.064)
      if (fy < -0.012) {
        fPos.setY(i, -0.012 + (fy + 0.012) * 0.25);
      }
      // Subtle sculpted toe-cap taper & instep slope
      if (fz > 0.045) {
        fPos.setY(i, fPos.getY(i) * (1.0 - (fz - 0.045) * 2.2));
      }
    }
    footGeo.computeVertexNormals();
    const footMesh = new THREE.Mesh(footGeo, materials.boots);
    footMesh.position.set(0, -0.042, 0.056);
    bootGroup.add(footMesh);

    // Reinforced leather heel counter
    const heelCounter = new THREE.Mesh(new THREE.CylinderGeometry(0.044, 0.046, 0.068, 22), materials.boots);
    heelCounter.position.set(0, -0.032, -0.014);
    bootGroup.add(heelCounter);

    // 3. Tall Sculpted Combat Boot Ankle Shaft & Padded Collar (y = -0.035 up to +0.125 above ankle)
    const shaftSections = [
      { y: -0.035, cx: 0, cz: 0.006, rx: 0.049, rz: 0.058 },
      { y: 0.015, cx: 0, cz: 0.002, rx: 0.049, rz: 0.054 },
      { y: 0.075, cx: 0, cz: -0.001, rx: 0.051, rz: 0.055 },
      { y: 0.122, cx: 0, cz: -0.002, rx: 0.054, rz: 0.057 },
    ];
    const shaftGeo = createLoftedGeometry(shaftSections, 28, { capBottom: true, capTop: true });
    bootGroup.add(new THREE.Mesh(shaftGeo, materials.boots));

    // Padded leather top collar ring
    const topCollarGeo = new THREE.TorusGeometry(0.053, 0.0075, 10, 26);
    topCollarGeo.rotateX(Math.PI * 0.5);
    const topCollar = new THREE.Mesh(topCollarGeo, materials.boots);
    topCollar.position.set(0, 0.122, -0.002);
    bootGroup.add(topCollar);

    // Front tongue panel + 5 pairs of metallic eyelets + crisscrossed combat boot laces!
    const tongue = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.145, 0.010), materials.boots);
    tongue.position.set(0, 0.052, 0.054);
    tongue.rotation.x = 0.06;
    bootGroup.add(tongue);

    const eyeletRows = 5;
    for (let row = 0; row < eyeletRows; row++) {
      const ey = -0.006 + row * 0.028;
      const ez = 0.064 - row * 0.0025;
      for (const s of [-1, 1]) {
        const eyelet = new THREE.Mesh(new THREE.TorusGeometry(0.0038, 0.0012, 8, 12), materials.hardware);
        eyelet.position.set(s * 0.020, ey, ez);
        bootGroup.add(eyelet);
      }
      // Crisscrossed shoelace X between current and next row
      if (row < eyeletRows - 1) {
        const ny = ey + 0.028;
        const nz = ez - 0.0025;
        const laceA = createCurvedLoft(
          [new THREE.Vector3(-0.019, ey, ez + 0.002), new THREE.Vector3(0.019, ny, nz + 0.002)],
          { tubularSegments: 4, radialSegments: 5, radiusFn: () => [0.0020, 0.0020] }
        );
        const laceB = createCurvedLoft(
          [new THREE.Vector3(0.019, ey, ez + 0.002), new THREE.Vector3(-0.019, ny, nz + 0.002)],
          { tubularSegments: 4, radialSegments: 5, radiusFn: () => [0.0020, 0.0020] }
        );
        bootGroup.add(new THREE.Mesh(laceA, materials.bootSole));
        bootGroup.add(new THREE.Mesh(laceB, materials.bootSole));
      }
    }

    // 4. LEONIDA GPS ANKLE MONITOR on RIGHT ANKLE (-X) cleanly positioned just above the boot collar!
    if (!isLeft) {
      const monitorGroup = new THREE.Group();
      monitorGroup.name = 'LeonidaAnkleMonitor';
      // Sits cleanly just above the boot top collar (y = 0.166 above ankle -> world Y ~ 0.225..0.281)
      monitorGroup.position.set(0, 0.166, -0.002);
      ankle.add(monitorGroup);

      // Rugged tamper-proof ankle cuff strap hugging lower shin/denim cuff
      const strapGeo = new THREE.CylinderGeometry(0.056, 0.057, 0.036, 28, 1, false);
      const strapMesh = new THREE.Mesh(strapGeo, materials.ankleMonitor);
      monitorGroup.add(strapMesh);

      // Brushed metal security clasp ridges on front/back
      const clasp = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.038, 0.012), materials.hardware);
      clasp.position.set(0.052, 0, 0.014);
      monitorGroup.add(clasp);

      // Contoured outer GPS telemetry beacon pod on outer right side (-X, facing LOW_ANGLE camera!)
      const podMesh = new THREE.Mesh(new THREE.BoxGeometry(0.034, 0.056, 0.044), materials.ankleMonitor);
      podMesh.position.set(-0.056, 0.002, 0.004);
      podMesh.rotation.y = -0.14;
      monitorGroup.add(podMesh);

      // Recessed protective LED bezel + glowing crimson/amber status LED
      const ledBezel = new THREE.Mesh(new THREE.CylinderGeometry(0.0075, 0.0085, 0.006, 16), materials.hardware);
      ledBezel.rotation.z = Math.PI * 0.5;
      ledBezel.position.set(-0.073, 0.012, 0.012);
      monitorGroup.add(ledBezel);

      const ledLens = new THREE.Mesh(new THREE.SphereGeometry(0.0052, 14, 10), materials.ankleLed);
      ledLens.position.set(-0.076, 0.012, 0.012);
      ledLens.name = 'AnkleMonitorLedLens';
      monitorGroup.add(ledLens);

      // Subtle crimson status glow PointLight
      ankleLedLight = new THREE.PointLight(0xff2c16, 0.24, 0.48, 2.0);
      ankleLedLight.name = 'AnkleMonitorLedLight';
      ankleLedLight.position.set(-0.095, 0.012, 0.022);
      monitorGroup.add(ankleLedLight);
    }
  }

  return { ankleLedLight };
}

/**
 * Create Lucia's complete hierarchical skeletal rig (all 28 locked joint names) and assemble
 * her lofted athletic body, streetwear wardrobe, articulated hands, boots, and hero props.
 */
export function buildLuciaRigAndBody(config, materials) {
  const root = new THREE.Group();
  root.name = 'LuciaCaminosRoot';

  const pelvis = new THREE.Group();
  pelvis.name = 'pelvis';
  pelvis.position.set(0, config.pelvisY, 0); // 0.90
  root.add(pelvis);

  // Spine chain: pelvis(0.90) -> spine1(0.96) -> spine2(1.05) -> spine3(1.24)
  const spine1 = new THREE.Group();
  spine1.name = 'spine1';
  spine1.position.set(0, 0.06, 0);
  pelvis.add(spine1);

  const spine2 = new THREE.Group();
  spine2.name = 'spine2';
  spine2.position.set(0, config.waistY - (config.pelvisY + 0.06), 0); // +0.09 -> 1.05
  spine1.add(spine2);

  const spine3 = new THREE.Group();
  spine3.name = 'spine3';
  spine3.position.set(0, config.chestY - config.waistY, 0); // +0.19 -> 1.24
  spine2.add(spine3);

  // Neck & Head chain: spine3(1.24) -> neck(1.43) -> head(1.56)
  const neck = new THREE.Group();
  neck.name = 'neck';
  neck.position.set(0, config.neckBaseY - config.chestY, -0.006); // +0.19 -> 1.43
  spine3.add(neck);

  // Natural anatomical head seating (-0.9cm lower -> balanced ~9.18cm chin-to-suprasternal-notch, ~1.674m height!)
  const head = new THREE.Group();
  head.name = 'head';
  head.position.set(0, config.headCenterY - config.neckBaseY - 0.009, 0.010);
  neck.add(head);

  const hairRoot = new THREE.Group();
  hairRoot.name = 'hairRoot';
  head.add(hairRoot);

  // Left & Right Clavicle -> Shoulder -> Elbow -> Wrist chains
  const shoulderDeltaY = config.shoulderY - config.chestY; // +0.14
  const leftClavicle = new THREE.Group();
  leftClavicle.name = 'leftClavicle';
  leftClavicle.position.set(0.032, shoulderDeltaY, -0.004);
  spine3.add(leftClavicle);

  const rightClavicle = new THREE.Group();
  rightClavicle.name = 'rightClavicle';
  rightClavicle.position.set(-0.032, shoulderDeltaY, -0.004);
  spine3.add(rightClavicle);

  const leftShoulder = new THREE.Group();
  leftShoulder.name = 'leftShoulder';
  leftShoulder.position.set(0.124, -0.010, -0.004);
  leftClavicle.add(leftShoulder);

  const rightShoulder = new THREE.Group();
  rightShoulder.name = 'rightShoulder';
  rightShoulder.position.set(-0.124, -0.010, -0.004);
  rightClavicle.add(rightShoulder);

  const leftElbow = new THREE.Group();
  leftElbow.name = 'leftElbow';
  leftElbow.position.set(0, -0.275, 0);
  leftShoulder.add(leftElbow);

  const rightElbow = new THREE.Group();
  rightElbow.name = 'rightElbow';
  rightElbow.position.set(0, -0.275, 0);
  rightShoulder.add(rightElbow);

  const leftWrist = new THREE.Group();
  leftWrist.name = 'leftWrist';
  leftWrist.position.set(0, -0.240, 0);
  leftElbow.add(leftWrist);

  const rightWrist = new THREE.Group();
  rightWrist.name = 'rightWrist';
  rightWrist.position.set(0, -0.240, 0);
  rightElbow.add(rightWrist);

  // Left & Right Hip -> Knee -> Ankle chains (0.885 -> 0.485 -> 0.085, boot sole at -0.085 => exact 0.000!)
  const leftHip = new THREE.Group();
  leftHip.name = 'leftHip';
  leftHip.position.set(0.094, -0.015, 0.004);
  pelvis.add(leftHip);

  const rightHip = new THREE.Group();
  rightHip.name = 'rightHip';
  rightHip.position.set(-0.094, -0.015, 0.004);
  pelvis.add(rightHip);

  const leftKnee = new THREE.Group();
  leftKnee.name = 'leftKnee';
  leftKnee.position.set(0, -0.400, 0);
  leftHip.add(leftKnee);

  const rightKnee = new THREE.Group();
  rightKnee.name = 'rightKnee';
  rightKnee.position.set(0, -0.400, 0);
  rightHip.add(rightKnee);

  const leftAnkle = new THREE.Group();
  leftAnkle.name = 'leftAnkle';
  leftAnkle.position.set(0, -0.400, 0);
  leftKnee.add(leftAnkle);

  const rightAnkle = new THREE.Group();
  rightAnkle.name = 'rightAnkle';
  rightAnkle.position.set(0, -0.400, 0);
  rightKnee.add(rightAnkle);

  const joints = {
    root,
    pelvis,
    spine1,
    spine2,
    spine3,
    neck,
    head,
    leftEye: null,
    rightEye: null,
    leftUpperLid: null,
    rightUpperLid: null,
    leftClavicle,
    rightClavicle,
    leftShoulder,
    leftElbow,
    leftWrist,
    rightShoulder,
    rightElbow,
    rightWrist,
    leftHip,
    leftKnee,
    leftAnkle,
    rightHip,
    rightKnee,
    rightAnkle,
    hairRoot,
    leftEarring: null,
    rightEarring: null,
  };

  // Assemble all anatomical body & wardrobe geometry onto rig joints
  const chestSkinMesh = buildNeckAndChestSkin(spine3, neck, materials);
  buildRibbedTankTop(spine2, spine3, materials);
  buildCroppedLeatherJacket(spine2, spine3, materials);
  buildGoldNecklace(spine3, materials, chestSkinMesh);
  const { phoneLight } = buildArmsHandsAndProps(joints, materials);
  buildDenimJeans(joints, materials);
  const { ankleLedLight } = buildBootsAndAnkleMonitor(joints, materials);

  enableShadows(root, true, true);

  return {
    root,
    joints,
    lights: {
      phoneLight,
      ankleLedLight,
    },
  };
}
