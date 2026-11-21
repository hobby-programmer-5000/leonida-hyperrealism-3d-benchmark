import * as THREE from 'three';

/**
 * Attach a per-vertex `aThickness` attribute for the custom GLSL SSS skin/lip shader.
 */
export function ensureThicknessAttribute(geometry, thicknessOrFn = 0.35) {
  const pos = geometry.attributes.position;
  const uv = geometry.attributes.uv;
  const count = pos.count;
  const arr = new Float32Array(count);
  const isFn = typeof thicknessOrFn === 'function';

  for (let i = 0; i < count; i++) {
    if (isFn) {
      const u = uv ? uv.getX(i) : 0.5;
      const v = uv ? uv.getY(i) : 0.5;
      arr[i] = Math.max(0.0, Math.min(1.0, thicknessOrFn(pos.getX(i), pos.getY(i), pos.getZ(i), u, v)));
    } else {
      arr[i] = thicknessOrFn;
    }
  }
  geometry.setAttribute('aThickness', new THREE.BufferAttribute(arr, 1));
  return geometry;
}

/**
 * Attach a normalized per-vertex `aHairTangent` attribute for Kajiya-Kay anisotropic hair shading.
 */
export function ensureHairTangentAttribute(geometry, tangentFnOrDir = [0, -1, 0]) {
  const pos = geometry.attributes.position;
  const norm = geometry.attributes.normal;
  const count = pos.count;
  const arr = new Float32Array(count * 3);
  const isFn = typeof tangentFnOrDir === 'function';
  const v = new THREE.Vector3();

  for (let i = 0; i < count; i++) {
    if (isFn) {
      tangentFnOrDir(
        pos.getX(i),
        pos.getY(i),
        pos.getZ(i),
        norm ? norm.getX(i) : 0,
        norm ? norm.getY(i) : 1,
        norm ? norm.getZ(i) : 0,
        v
      );
    } else {
      v.set(tangentFnOrDir[0], tangentFnOrDir[1], tangentFnOrDir[2]);
    }
    if (v.lengthSq() < 1e-8) v.set(0, -1, 0);
    v.normalize();
    arr[i * 3] = v.x;
    arr[i * 3 + 1] = v.y;
    arr[i * 3 + 2] = v.z;
  }
  geometry.setAttribute('aHairTangent', new THREE.BufferAttribute(arr, 3));
  return geometry;
}

/**
 * Average vertex normals across the closed cylindrical UV seam (j = 0 and j = radialSegments)
 * so parametric lofts never show a shading crease along the UV wrap seam.
 */
export function stitchSeamNormals(geometry, ringCount, radialSegments) {
  const normal = geometry.attributes.normal;
  if (!normal) return;
  const cols = radialSegments + 1;
  const n0 = new THREE.Vector3();
  const n1 = new THREE.Vector3();

  for (let r = 0; r < ringCount; r++) {
    const i0 = r * cols;
    const i1 = r * cols + radialSegments;
    n0.fromBufferAttribute(normal, i0);
    n1.fromBufferAttribute(normal, i1);
    n0.add(n1).normalize();
    normal.setXYZ(i0, n0.x, n0.y, n0.z);
    normal.setXYZ(i1, n0.x, n0.y, n0.z);
  }
  normal.needsUpdate = true;
}

/**
 * Parametric multi-cross-section anatomical loft generator.
 * Each section: { y, cx=0, cz=0, rx, rz, shapeFn?(theta, t), thickness?, tiltX?, tiltZ?, uvV? }
 * Theta = 0 faces +Z (front), +PI/2 faces +X (Lucia's left), PI faces -Z (back).
 */
export function createLoftedGeometry(sections, radialSegments = 36, options = {}) {
  const {
    capBottom = false,
    capTop = false,
    capBottomOffset = -0.012,
    capTopOffset = 0.012,
    uvScaleU = 1.0,
    uvScaleV = 1.0,
    defaultThickness = 0.32,
  } = options;

  const fullSections = [];
  if (capBottom && sections.length > 0) {
    const first = sections[0];
    fullSections.push({
      ...first,
      y: first.y + capBottomOffset,
      rx: Math.max(0.0005, first.rx * 0.02),
      rz: Math.max(0.0005, first.rz * 0.02),
      uvV: (first.uvV ?? 0) - 0.02,
    });
  }
  for (const s of sections) fullSections.push(s);
  if (capTop && sections.length > 0) {
    const last = sections[sections.length - 1];
    fullSections.push({
      ...last,
      y: last.y + capTopOffset,
      rx: Math.max(0.0005, last.rx * 0.02),
      rz: Math.max(0.0005, last.rz * 0.02),
      uvV: (last.uvV ?? 1) + 0.02,
    });
  }

  const ringCount = fullSections.length;
  const cols = radialSegments + 1;
  const vertCount = ringCount * cols;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const thicknesses = new Float32Array(vertCount);
  const indices = [];

  for (let r = 0; r < ringCount; r++) {
    const sec = fullSections[r];
    const t = ringCount > 1 ? r / (ringCount - 1) : 0;
    const cx = sec.cx ?? 0;
    const cz = sec.cz ?? 0;
    const tiltX = sec.tiltX ?? 0;
    const tiltZ = sec.tiltZ ?? 0;
    const uvV = (sec.uvV !== undefined ? sec.uvV : t) * uvScaleV;

    for (let j = 0; j <= radialSegments; j++) {
      const uFrac = j / radialSegments;
      // theta = 0 at +Z (front), sweeping CCW around +Y
      const theta = (uFrac - 0.5) * Math.PI * 2;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      let lx = sinT * sec.rx;
      let lz = cosT * sec.rz;
      let dy = 0;
      let localThick = sec.thickness ?? defaultThickness;

      if (typeof sec.shapeFn === 'function') {
        const mod = sec.shapeFn(theta, t, lx, lz);
        if (mod) {
          if (mod.rxMul !== undefined) lx *= mod.rxMul;
          if (mod.rzMul !== undefined) lz *= mod.rzMul;
          if (mod.dx !== undefined) lx += mod.dx;
          if (mod.dz !== undefined) lz += mod.dz;
          if (mod.dy !== undefined) dy += mod.dy;
          if (mod.thickness !== undefined) localThick = mod.thickness;
        }
      }

      // Optional section plane tilt
      dy += lz * Math.sin(tiltX) + lx * Math.sin(tiltZ);

      const vIdx = r * cols + j;
      positions[vIdx * 3] = cx + lx;
      positions[vIdx * 3 + 1] = sec.y + dy;
      positions[vIdx * 3 + 2] = cz + lz;

      uvs[vIdx * 2] = uFrac * uvScaleU;
      uvs[vIdx * 2 + 1] = uvV;
      thicknesses[vIdx] = localThick;
    }
  }

  const ascendingY = fullSections.length > 1 ? fullSections[fullSections.length - 1].y >= fullSections[0].y : true;
  for (let r = 0; r < ringCount - 1; r++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = r * cols + j;
      const b = (r + 1) * cols + j;
      const c = (r + 1) * cols + (j + 1);
      const d = r * cols + (j + 1);
      // Outward-facing CCW winding regardless of bottom-up or top-down section order
      if (ascendingY) {
        indices.push(a, d, b);
        indices.push(b, d, c);
      } else {
        indices.push(a, b, d);
        indices.push(b, c, d);
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setAttribute('aThickness', new THREE.BufferAttribute(thicknesses, 1));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  stitchSeamNormals(geometry, ringCount, radialSegments);

  return geometry;
}

/**
 * Parallel-transport (twist-free) 3D spline loft with customizable radius/ellipticity
 * along a CatmullRomCurve3. Ideal for braids, collars, chains, and organic limbs.
 */
export function createCurvedLoft(points, {
  tubularSegments = 24,
  radialSegments = 12,
  radiusFn = () => [0.01, 0.01],
  thicknessFn = () => 0.35,
  withHairTangent = false,
  capStart = true,
  capEnd = true,
  upHint = new THREE.Vector3(0, 1, 0),
} = {}) {
  const curve = new THREE.CatmullRomCurve3(
    points.map((p) => (p instanceof THREE.Vector3 ? p : new THREE.Vector3(p[0], p[1], p[2])))
  );

  const tangents = [];
  const centers = [];
  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    centers.push(curve.getPoint(t));
    tangents.push(curve.getTangent(t).normalize());
  }

  // Parallel-transport frame construction (prevents Frenet flip singularities)
  const normals = new Array(tubularSegments + 1);
  const binormals = new Array(tubularSegments + 1);

  const n0 = new THREE.Vector3().crossVectors(tangents[0], upHint);
  if (n0.lengthSq() < 1e-5) {
    n0.crossVectors(tangents[0], new THREE.Vector3(1, 0, 0));
  }
  n0.normalize();
  normals[0] = n0;
  binormals[0] = new THREE.Vector3().crossVectors(tangents[0], n0).normalize();

  const axis = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  for (let i = 1; i <= tubularSegments; i++) {
    const prevT = tangents[i - 1];
    const currT = tangents[i];
    normals[i] = normals[i - 1].clone();
    axis.crossVectors(prevT, currT);
    if (axis.lengthSq() > 1e-10) {
      axis.normalize();
      const angle = Math.acos(THREE.MathUtils.clamp(prevT.dot(currT), -1, 1));
      quat.setFromAxisAngle(axis, angle);
      normals[i].applyQuaternion(quat).normalize();
    }
    binormals[i] = new THREE.Vector3().crossVectors(currT, normals[i]).normalize();
  }

  const ringList = [];
  if (capStart) {
    ringList.push({ idx: 0, scale: 0.05, t: 0 });
  }
  for (let i = 0; i <= tubularSegments; i++) {
    ringList.push({ idx: i, scale: 1.0, t: i / tubularSegments });
  }
  if (capEnd) {
    ringList.push({ idx: tubularSegments, scale: 0.05, t: 1 });
  }

  const ringCount = ringList.length;
  const cols = radialSegments + 1;
  const vertCount = ringCount * cols;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const thicknesses = new Float32Array(vertCount);
  const hairTangents = withHairTangent ? new Float32Array(vertCount * 3) : null;
  const indices = [];

  const pt = new THREE.Vector3();
  for (let r = 0; r < ringCount; r++) {
    const { idx, scale, t } = ringList[r];
    const c = centers[idx];
    const N = normals[idx];
    const B = binormals[idx];
    const T = tangents[idx];
    const rad = radiusFn(t);
    const rx = (Array.isArray(rad) ? rad[0] : rad) * scale;
    const ry = (Array.isArray(rad) ? rad[1] : rad) * scale;
    const thick = thicknessFn(t);

    for (let j = 0; j <= radialSegments; j++) {
      const u = j / radialSegments;
      const angle = u * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);

      pt.copy(c).addScaledVector(N, cosA * rx).addScaledVector(B, sinA * ry);
      const vIdx = r * cols + j;
      positions[vIdx * 3] = pt.x;
      positions[vIdx * 3 + 1] = pt.y;
      positions[vIdx * 3 + 2] = pt.z;

      uvs[vIdx * 2] = u;
      uvs[vIdx * 2 + 1] = t;
      thicknesses[vIdx] = thick;

      if (hairTangents) {
        hairTangents[vIdx * 3] = T.x;
        hairTangents[vIdx * 3 + 1] = T.y;
        hairTangents[vIdx * 3 + 2] = T.z;
      }
    }
  }

  for (let r = 0; r < ringCount - 1; r++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = r * cols + j;
      const b = (r + 1) * cols + j;
      const c = (r + 1) * cols + (j + 1);
      const d = r * cols + (j + 1);
      // Outward CCW winding: (B x T) = +N
      indices.push(a, d, b);
      indices.push(b, d, c);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setAttribute('aThickness', new THREE.BufferAttribute(thicknesses, 1));
  if (hairTangents) {
    geometry.setAttribute('aHairTangent', new THREE.BufferAttribute(hairTangents, 3));
  }
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  stitchSeamNormals(geometry, ringCount, radialSegments);

  return geometry;
}

/**
 * Volumetric curved-crescent hair ribbon/lock along a 3D spline with analytical `aHairTangent`.
 * Cross-section arches smoothly so strands read thick and dimensional from every camera angle.
 */
export function createTaperedHairRibbon(points, {
  width = 0.022,
  archDepth = 0.006,
  lengthSegments = 20,
  widthSegments = 4,
  twistRad = 0.0,
  outwardHint = null,
} = {}) {
  const curve = new THREE.CatmullRomCurve3(
    points.map((p) => (p instanceof THREE.Vector3 ? p : new THREE.Vector3(p[0], p[1], p[2])))
  );

  const cols = widthSegments + 1;
  const rows = lengthSegments + 1;
  const vertCount = rows * cols;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const hairTangents = new Float32Array(vertCount * 3);
  const indices = [];

  const center = new THREE.Vector3();
  const T = new THREE.Vector3();
  const outDir = new THREE.Vector3();
  const sideDir = new THREE.Vector3();
  const normalDir = new THREE.Vector3();
  const pos = new THREE.Vector3();

  for (let i = 0; i <= lengthSegments; i++) {
    const v = i / lengthSegments;
    curve.getPoint(v, center);
    curve.getTangent(v, T).normalize();

    if (outwardHint) {
      outDir.copy(outwardHint);
    } else {
      // Radially outward from head midline (0, center.y, -0.01)
      outDir.set(center.x, 0.08, center.z + 0.01);
      if (outDir.lengthSq() < 1e-4) outDir.set(0, 0, -1);
    }
    outDir.normalize();

    sideDir.crossVectors(outDir, T);
    if (sideDir.lengthSq() < 1e-5) {
      sideDir.set(1, 0, 0);
    }
    sideDir.normalize();
    normalDir.crossVectors(T, sideDir).normalize();

    // Subtle organic spiral twist along the wavy lock
    const tw = twistRad * v;
    if (Math.abs(tw) > 1e-4) {
      const cosTw = Math.cos(tw);
      const sinTw = Math.sin(tw);
      const s2 = sideDir.clone().multiplyScalar(cosTw).addScaledVector(normalDir, sinTw);
      const n2 = normalDir.clone().multiplyScalar(cosTw).addScaledVector(sideDir, -sinTw);
      sideDir.copy(s2);
      normalDir.copy(n2);
    }

    // Smooth taper: narrower at scalp root, fuller through mid-length, feathered point at tip
    const rootEase = THREE.MathUtils.smoothstep(v, 0.0, 0.14);
    const tipEase = 1.0 - Math.pow(THREE.MathUtils.clamp((v - 0.58) / 0.42, 0.0, 1.0), 1.65);
    const wScale = (0.42 + 0.58 * rootEase) * Math.max(0.06, tipEase);
    const curW = width * wScale;
    const curArch = archDepth * wScale;

    for (let j = 0; j <= widthSegments; j++) {
      const u = j / widthSegments;
      const s = (u - 0.5) * 2.0; // -1 .. +1 across ribbon
      const arch = Math.cos(s * Math.PI * 0.5) * curArch;

      pos.copy(center)
        .addScaledVector(sideDir, s * curW * 0.5)
        .addScaledVector(normalDir, arch);

      const idx = i * cols + j;
      positions[idx * 3] = pos.x;
      positions[idx * 3 + 1] = pos.y;
      positions[idx * 3 + 2] = pos.z;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;

      hairTangents[idx * 3] = T.x;
      hairTangents[idx * 3 + 1] = T.y;
      hairTangents[idx * 3 + 2] = T.z;
    }
  }

  for (let i = 0; i < lengthSegments; i++) {
    for (let j = 0; j < widthSegments; j++) {
      const a = i * cols + j;
      const b = (i + 1) * cols + j;
      const c = (i + 1) * cols + (j + 1);
      const d = i * cols + (j + 1);
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setAttribute('aHairTangent', new THREE.BufferAttribute(hairTangents, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

/**
 * Configure shadow flags consistently across all meshes in a group.
 */
export function enableShadows(obj, cast = true, receive = true) {
  obj.traverse((child) => {
    if (child.isMesh) {
      child.castShadow = cast;
      child.receiveShadow = receive;
    }
  });
}
