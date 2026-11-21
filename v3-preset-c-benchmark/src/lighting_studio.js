/**
 * Leonida V3 — @noclipepe Character-First Seamless Studio Cyclorama & 6-Mode Lookdev Rig
 * Modes: CREAM_STUDIO | NEUTRAL_GREY | MIAMI_DUSK | CLAY | WIREFRAME | SSS_INSPECTOR
 * 100% Procedural HDR Softbox PMREM Environments (Zero external .hdr network requests)
 */

import * as THREE from 'three';

function createSoftContactTexture(size = 256) {
  const data = new Uint8Array(size * size * 4);
  const half = size * 0.5;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (x + 0.5 - half) / half;
      const dy = (y + 0.5 - half) / half;
      const r = Math.hypot(dx, dy);
      const falloff = Math.max(0.0, 1.0 - r);
      const alpha = Math.pow(falloff, 2.35) * 0.42;
      const idx = (y * size + x) * 4;
      data[idx] = 16;
      data[idx + 1] = 14;
      data[idx + 2] = 18;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.userData.v3Shared = true;
  tex.needsUpdate = true;
  return tex;
}

function buildCycloramaMesh() {
  // 360-degree seamless studio bowl: flat floor r=0..2.7m at Y=0, smooth cove curve to r=7.6m, Y=6.2m
  const pts = [];
  pts.push(new THREE.Vector2(0.0, 0.0));
  pts.push(new THREE.Vector2(1.4, 0.0));
  pts.push(new THREE.Vector2(2.7, 0.0));

  const coveSteps = 18;
  const rStart = 2.7;
  const rArc = 4.6;
  const yArc = 4.6;
  for (let i = 1; i <= coveSteps; i++) {
    const t = (i / coveSteps) * (Math.PI * 0.5);
    const r = rStart + Math.sin(t) * rArc;
    const y = (1.0 - Math.cos(t)) * yArc;
    pts.push(new THREE.Vector2(r, y));
  }
  pts.push(new THREE.Vector2(rStart + rArc, yArc + 2.8));

  // Reverse order so LatheGeometry triangle winding faces INWARD & UPWARD (+Y on floor)
  pts.reverse();

  const geo = new THREE.LatheGeometry(pts, 72);
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    name: 'V3_Studio_Cyclorama',
    color: new THREE.Color(0xefe7dc),
    emissive: new THREE.Color(0xefe7dc),
    emissiveIntensity: 0.22,
    roughness: 0.92,
    metalness: 0.0,
    envMapIntensity: 0.35,
    side: THREE.FrontSide,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'V3_Studio_Cyclorama';
  mesh.receiveShadow = true;
  mesh.castShadow = false;
  return mesh;
}

function buildStandbyStage() {
  const group = new THREE.Group();
  group.name = 'V3_Standby_Plinth';

  // Subtle architectural calibration ring at Y=0.004 + 1.68m height reference arc
  const ringGeo = new THREE.RingGeometry(0.46, 0.485, 64);
  ringGeo.rotateX(-Math.PI * 0.5);
  const ringMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee,
    transparent: true,
    opacity: 0.42,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.position.y = 0.004;
  ring.userData.noGTAO = true;
  group.add(ring);

  const innerGeo = new THREE.RingGeometry(0.18, 0.195, 48);
  innerGeo.rotateX(-Math.PI * 0.5);
  const inner = new THREE.Mesh(innerGeo, ringMat);
  inner.position.y = 0.004;
  inner.userData.noGTAO = true;
  group.add(inner);

  // Subtle 1.68m vertical height gauge line on the side (X = -0.58)
  const linePts = [
    new THREE.Vector3(-0.58, 0.0, 0.0),
    new THREE.Vector3(-0.58, 1.68, 0.0),
    new THREE.Vector3(-0.52, 1.68, 0.0),
  ];
  const lineGeo = new THREE.BufferGeometry().setFromPoints(linePts);
  const lineMat = new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.45 });
  const gauge = new THREE.Line(lineGeo, lineMat);
  group.add(gauge);

  group.visible = false;
  return group;
}

function addSoftbox(envScene, pos, lookAt, w, h, colorHex, intensity) {
  const mat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(colorHex).multiplyScalar(intensity),
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
  mesh.position.set(pos[0], pos[1], pos[2]);
  mesh.lookAt(lookAt[0], lookAt[1], lookAt[2]);
  envScene.add(mesh);
  return mesh;
}

function buildProceduralEnvMaps(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envs = {};

  const buildFromScene = (setupFn) => {
    const envScene = new THREE.Scene();
    setupFn(envScene);
    const rt = pmrem.fromScene(envScene, 0.032);
    // Clean up temporary geometry & materials in envScene
    envScene.traverse((obj) => {
      if (obj.isMesh) {
        obj.geometry?.dispose();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material?.dispose();
      }
    });
    return rt;
  };

  // 1. CREAM_STUDIO — Warm seamless portrait softbox studio matching v3_ref_01 & v3_ref_02
  envs.CREAM_STUDIO = buildFromScene((s) => {
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(18, 32, 20),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0xf0e7db).multiplyScalar(0.82), side: THREE.BackSide })
    );
    s.add(dome);
    addSoftbox(s, [0, 7.5, 1.0], [0, 1.0, 0], 7.0, 5.5, 0xfffaf2, 3.8);
    addSoftbox(s, [5.5, 4.2, 5.0], [0, 1.1, 0], 4.4, 5.2, 0xfff5e6, 5.4);
    addSoftbox(s, [-6.0, 3.0, 4.2], [0, 1.0, 0], 4.8, 4.8, 0xe8f1ff, 2.7);
    addSoftbox(s, [-4.2, 4.5, -5.8], [0, 1.1, 0], 3.8, 5.0, 0xfff1de, 3.5);
    addSoftbox(s, [4.2, 3.4, -5.8], [0, 1.0, 0], 3.8, 4.5, 0xe8f0ff, 2.8);
    addSoftbox(s, [0, -5.0, 0], [0, 1.0, 0], 14, 14, 0xd8cbb8, 0.9);
  });

  // 2. NEUTRAL_GREY — Macbeth D65 50% grey unbiased calibration studio
  envs.NEUTRAL_GREY = buildFromScene((s) => {
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(18, 32, 20),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0x808080).multiplyScalar(0.75), side: THREE.BackSide })
    );
    s.add(dome);
    addSoftbox(s, [0, 7.5, 0.5], [0, 1.0, 0], 7.0, 5.5, 0xffffff, 3.8);
    addSoftbox(s, [5.5, 4.2, 5.0], [0, 1.1, 0], 4.4, 5.0, 0xffffff, 5.0);
    addSoftbox(s, [-6.0, 3.2, 4.2], [0, 1.0, 0], 4.8, 4.8, 0xf8fbff, 2.6);
    addSoftbox(s, [-4.0, 4.2, -5.8], [0, 1.1, 0], 3.8, 4.8, 0xffffff, 3.2);
    addSoftbox(s, [4.0, 3.4, -5.8], [0, 1.0, 0], 3.8, 4.5, 0xffffff, 2.6);
  });

  // 3. MIAMI_DUSK — Coastal sunset golden-amber key + pastel magenta/cyan twilight HDR IBL (v3_ref_03)
  envs.MIAMI_DUSK = buildFromScene((s) => {
    const duskDomeMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize( position );
          gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
        }
      `,
      fragmentShader: `
        varying vec3 vDir;
        void main() {
          float y = vDir.y;
          float az = atan( vDir.x, vDir.z );
          vec3 zenith = vec3( 0.06, 0.16, 0.28 );
          vec3 midSky = vec3( 0.24, 0.62, 0.72 );
          vec3 horizonWarm = vec3( 1.25, 0.48, 0.36 );
          vec3 horizonPink = vec3( 0.92, 0.34, 0.64 );
          vec3 groundDark = vec3( 0.09, 0.08, 0.14 );

          float sunsetMask = smoothstep( -0.3, 0.85, sin( az + 0.7 ) );
          vec3 horizon = mix( horizonPink, horizonWarm, sunsetMask );
          vec3 col = y >= 0.0
            ? mix( horizon, mix( midSky, zenith, smoothstep( 0.12, 0.78, y ) ), smoothstep( 0.0, 0.34, y ) )
            : mix( horizon * 0.55, groundDark, smoothstep( 0.0, -0.35, y ) );

          // Subtle cyan neon bounce on right street side, warm street lamps on left
          float cyanSide = smoothstep( 0.2, 0.95, cos( az - 1.35 ) ) * ( 1.0 - abs( y ) );
          col += vec3( 0.12, 0.72, 0.88 ) * cyanSide * 0.55;
          gl_FragColor = vec4( col, 1.0 );
        }
      `,
    });
    s.add(new THREE.Mesh(new THREE.SphereGeometry(18, 36, 24), duskDomeMat));
    // Golden coastal sunset key panel
    addSoftbox(s, [5.8, 3.2, 4.6], [0, 1.1, 0], 4.5, 4.2, 0xffa652, 7.2);
    // Pastel coral-magenta sunset sky glow behind left shoulder
    addSoftbox(s, [-5.6, 3.6, -4.8], [0, 1.1, 0], 5.2, 4.6, 0xff4fa8, 5.4);
    // Electric turquoise-cyan coastal neon rim on right
    addSoftbox(s, [5.4, 2.8, -5.2], [0, 1.0, 0], 4.2, 4.8, 0x26e6ff, 5.8);
    // Overhead twilight teal skylight
    addSoftbox(s, [0, 7.6, 0], [0, 1.0, 0], 6.5, 6.5, 0x67d8e8, 1.9);
    // Wet street amber-magenta floor bounce
    addSoftbox(s, [0, -4.8, 1.5], [0, 0.8, 0], 10, 10, 0xd97448, 1.35);
  });

  // 4. CLAY — High-definition raking sculpt lighting for pure 3D form inspection
  envs.CLAY = buildFromScene((s) => {
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(18, 28, 18),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0x555860).multiplyScalar(0.55), side: THREE.BackSide })
    );
    s.add(dome);
    addSoftbox(s, [6.2, 4.8, 3.4], [0, 1.1, 0], 3.2, 4.4, 0xfff8ee, 6.0);
    addSoftbox(s, [-6.0, 2.8, -3.5], [0, 1.0, 0], 3.6, 4.5, 0xcbe0ff, 2.8);
  });

  // 5. SSS_INSPECTOR — Dark obsidian studio with blazing warm backlit rim panels
  envs.SSS_INSPECTOR = buildFromScene((s) => {
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(18, 28, 18),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0x0b0c12), side: THREE.BackSide })
    );
    s.add(dome);
    // Intense rear grazing rim lightboxes to expose skin ear/nose/lip translucency & hair TT/TRT
    addSoftbox(s, [2.8, 2.2, -5.2], [0, 1.2, 0], 3.6, 4.8, 0xffaa64, 9.5);
    addSoftbox(s, [-3.0, 2.4, -5.0], [0, 1.2, 0], 3.6, 4.8, 0xff7c54, 8.8);
    // Soft low-level front fill so silhouette remains clearly legible
    addSoftbox(s, [1.5, 2.5, 6.2], [0, 1.1, 0], 4.2, 4.0, 0xbad2ff, 1.25);
  });

  pmrem.dispose();
  return envs;
}

export function createStudioLighting(renderer, scene, sharedShaders) {
  const studioGroup = new THREE.Group();
  studioGroup.name = 'V3_Studio_Stage';
  scene.add(studioGroup);

  const cyclorama = buildCycloramaMesh();
  studioGroup.add(cyclorama);

  const contactTex = createSoftContactTexture(256);
  const contactGeo = new THREE.PlaneGeometry(1.18, 1.18);
  contactGeo.rotateX(-Math.PI * 0.5);
  const contactMat = new THREE.MeshBasicMaterial({
    map: contactTex,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
  });
  const contactShadow = new THREE.Mesh(contactGeo, contactMat);
  contactShadow.name = 'V3_Contact_Shadow';
  contactShadow.position.y = 0.0015;
  contactShadow.userData.noGTAO = true;
  studioGroup.add(contactShadow);

  const standbyStage = buildStandbyStage();
  studioGroup.add(standbyStage);

  // Calibrated 4-Point Studio Rig + Hemisphere Bounce
  const keyLight = new THREE.DirectionalLight(0xfff7ec, 2.05);
  keyLight.position.set(1.85, 2.55, 2.35);
  keyLight.target.position.set(0, 0.95, 0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 9.0;
  keyLight.shadow.camera.left = -1.35;
  keyLight.shadow.camera.right = 1.35;
  keyLight.shadow.camera.top = 2.05;
  keyLight.shadow.camera.bottom = -0.35;
  keyLight.shadow.bias = -0.0003;
  keyLight.shadow.normalBias = 0.015;
  keyLight.shadow.radius = 2.6;
  studioGroup.add(keyLight, keyLight.target);

  const fillLight = new THREE.DirectionalLight(0xe8f1ff, 0.92);
  fillLight.position.set(-2.25, 1.75, 1.9);
  fillLight.target.position.set(0, 0.95, 0);
  studioGroup.add(fillLight, fillLight.target);

  const rimLeft = new THREE.DirectionalLight(0xfff1e0, 1.22);
  rimLeft.position.set(-1.55, 2.15, -2.45);
  rimLeft.target.position.set(0, 1.0, 0);
  studioGroup.add(rimLeft, rimLeft.target);

  const rimRight = new THREE.DirectionalLight(0xebf2ff, 0.88);
  rimRight.position.set(1.65, 1.55, -2.35);
  rimRight.target.position.set(0, 0.9, 0);
  studioGroup.add(rimRight, rimRight.target);

  const hemiLight = new THREE.HemisphereLight(0xfffaf2, 0xd8cbb8, 0.52);
  studioGroup.add(hemiLight);

  const envMaps = buildProceduralEnvMaps(renderer);

  // Material override state for CLAY & WIREFRAME
  let activeMode = 'CREAM_STUDIO';
  let overrideTargetRoot = null;
  const savedMaterials = new Map();
  const tempClayMaterials = new Map();
  const wireOverlays = [];
  let wireBaseMat = null;
  let wireLineMat = null;

  function restoreCharacterOverrides() {
    for (let i = 0; i < wireOverlays.length; i++) {
      const overlay = wireOverlays[i];
      overlay.parent?.remove(overlay);
    }
    wireOverlays.length = 0;

    savedMaterials.forEach((origMat, mesh) => {
      if (mesh && mesh.isMesh) {
        mesh.material = origMat;
      }
    });
    savedMaterials.clear();

    tempClayMaterials.forEach((m) => m.dispose());
    tempClayMaterials.clear();
  }

  function applyClayOverride(rootGroup) {
    if (!rootGroup) return;
    restoreCharacterOverrides();
    overrideTargetRoot = rootGroup;

    const getClayFor = (srcMat) => {
      const normalKey = srcMat?.normalMap?.uuid || 'none';
      const bumpKey = srcMat?.bumpMap?.uuid || 'none';
      const sideKey = srcMat?.side ?? THREE.FrontSide;
      const alphaKey = srcMat?.alphaTest ? String(srcMat.alphaTest) : '0';
      const key = `${normalKey}|${bumpKey}|${sideKey}|${alphaKey}`;
      if (tempClayMaterials.has(key)) return tempClayMaterials.get(key);

      const clay = new THREE.MeshStandardMaterial({
        name: 'V3_Sculpt_Clay',
        color: new THREE.Color(0xc5beb5),
        roughness: 0.78,
        metalness: 0.0,
        normalMap: srcMat?.normalMap || null,
        normalScale: srcMat?.normalScale ? srcMat.normalScale.clone() : new THREE.Vector2(1, 1),
        bumpMap: srcMat?.bumpMap || null,
        bumpScale: srcMat?.bumpScale || 0.004,
        alphaMap: srcMat?.alphaMap || null,
        alphaTest: srcMat?.alphaTest || 0.0,
        side: sideKey,
      });
      tempClayMaterials.set(key, clay);
      return clay;
    };

    rootGroup.traverse((obj) => {
      if (!obj.isMesh || !obj.material || obj.userData?.v3WireOverlay) return;
      savedMaterials.set(obj, obj.material);
      if (Array.isArray(obj.material)) {
        obj.material = obj.material.map(getClayFor);
      } else {
        obj.material = getClayFor(obj.material);
      }
    });
  }

  function applyWireframeOverride(rootGroup) {
    if (!rootGroup) return;
    restoreCharacterOverrides();
    overrideTargetRoot = rootGroup;

    if (!wireBaseMat) {
      wireBaseMat = new THREE.MeshStandardMaterial({
        name: 'V3_Wire_Base',
        color: new THREE.Color(0x1b2230),
        roughness: 0.84,
        metalness: 0.08,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
    }
    if (!wireLineMat) {
      wireLineMat = new THREE.MeshBasicMaterial({
        name: 'V3_Wire_Overlay',
        color: new THREE.Color(0x38bdf8),
        wireframe: true,
        transparent: true,
        opacity: 0.46,
        depthWrite: false,
      });
    }

    const meshes = [];
    rootGroup.traverse((obj) => {
      if (obj.isMesh && obj.material && !obj.userData?.v3WireOverlay) {
        meshes.push(obj);
      }
    });

    for (let i = 0; i < meshes.length; i++) {
      const mesh = meshes[i];
      savedMaterials.set(mesh, mesh.material);
      mesh.material = wireBaseMat;

      // Clean topology overlay mesh sharing geometry (supports SkinnedMesh too!)
      let overlay;
      if (mesh.isSkinnedMesh) {
        overlay = new THREE.SkinnedMesh(mesh.geometry, wireLineMat);
        overlay.bind(mesh.skeleton, mesh.bindMatrix);
      } else {
        overlay = new THREE.Mesh(mesh.geometry, wireLineMat);
      }
      overlay.morphTargetInfluences = mesh.morphTargetInfluences;
      overlay.morphTargetDictionary = mesh.morphTargetDictionary;
      overlay.userData.v3WireOverlay = true;
      overlay.userData.noGTAO = true;
      overlay.castShadow = false;
      overlay.receiveShadow = false;
      overlay.renderOrder = 2;
      mesh.add(overlay);
      wireOverlays.push(overlay);
    }
  }

  function setMode(mode, characterRoot = overrideTargetRoot) {
    activeMode = mode || 'CREAM_STUDIO';
    overrideTargetRoot = characterRoot || overrideTargetRoot;
    restoreCharacterOverrides();

    sharedShaders?.setGlobalMode?.(activeMode);

    switch (activeMode) {
      case 'NEUTRAL_GREY':
        scene.background = new THREE.Color(0x808080);
        scene.environment = envMaps.NEUTRAL_GREY.texture;
        scene.environmentIntensity = 0.85;
        renderer.toneMappingExposure = 1.0;

        cyclorama.material.color.setHex(0x808080);
        cyclorama.material.emissive.setHex(0x808080);
        cyclorama.material.emissiveIntensity = 0.16;
        cyclorama.material.roughness = 0.94;
        cyclorama.material.metalness = 0.0;
        cyclorama.material.envMapIntensity = 0.30;
        contactMat.opacity = 0.65;

        keyLight.color.setHex(0xffffff);
        keyLight.intensity = 2.1;
        keyLight.position.set(1.85, 2.55, 2.35);

        fillLight.color.setHex(0xf8faff);
        fillLight.intensity = 0.95;
        fillLight.position.set(-2.25, 1.75, 1.9);

        rimLeft.color.setHex(0xffffff);
        rimLeft.intensity = 1.25;
        rimLeft.position.set(-1.55, 2.15, -2.45);

        rimRight.color.setHex(0xffffff);
        rimRight.intensity = 0.92;
        rimRight.position.set(1.65, 1.55, -2.35);

        hemiLight.color.setHex(0xffffff);
        hemiLight.groundColor.setHex(0x6e6e6e);
        hemiLight.intensity = 0.50;
        break;

      case 'MIAMI_DUSK':
        scene.background = new THREE.Color(0x161b29);
        scene.environment = envMaps.MIAMI_DUSK.texture;
        scene.environmentIntensity = 0.78;
        renderer.toneMappingExposure = 0.98;

        // Wet twilight coastal studio sweep reflecting cyan/magenta/amber dusk HDR sky
        cyclorama.material.color.setHex(0x181c2b);
        cyclorama.material.emissive.setHex(0x14172a);
        cyclorama.material.emissiveIntensity = 0.16;
        cyclorama.material.roughness = 0.30;
        cyclorama.material.metalness = 0.16;
        cyclorama.material.envMapIntensity = 1.15;
        contactMat.opacity = 0.82;

        // Golden-amber coastal sunset key
        keyLight.color.setHex(0xffab5e);
        keyLight.intensity = 2.45;
        keyLight.position.set(2.35, 2.05, 2.15);

        // Soft pastel twilight fill
        fillLight.color.setHex(0x7bc7ff);
        fillLight.intensity = 0.52;
        fillLight.position.set(-2.4, 1.65, 1.7);

        // Neon magenta-coral rear-left rim
        rimLeft.color.setHex(0xff4da6);
        rimLeft.intensity = 1.95;
        rimLeft.position.set(-1.75, 1.95, -2.25);

        // Electric cyan-turquoise rear-right rim
        rimRight.color.setHex(0x28e5ff);
        rimRight.intensity = 1.85;
        rimRight.position.set(1.85, 1.65, -2.15);

        hemiLight.color.setHex(0x5ec6e8);
        hemiLight.groundColor.setHex(0x4a2436);
        hemiLight.intensity = 0.34;
        break;

      case 'CLAY':
        scene.background = new THREE.Color(0x2d313a);
        scene.environment = envMaps.CLAY.texture;
        scene.environmentIntensity = 0.65;
        renderer.toneMappingExposure = 1.02;

        cyclorama.material.color.setHex(0x3a3f4a);
        cyclorama.material.emissive.setHex(0x22262e);
        cyclorama.material.emissiveIntensity = 0.14;
        cyclorama.material.roughness = 0.92;
        cyclorama.material.metalness = 0.0;
        cyclorama.material.envMapIntensity = 0.25;
        contactMat.opacity = 0.75;

        // Strong raking key to reveal anatomy, eyelids, folds & leather creases
        keyLight.color.setHex(0xfff6eb);
        keyLight.intensity = 2.85;
        keyLight.position.set(2.6, 2.35, 1.45);

        fillLight.color.setHex(0xcfe0ff);
        fillLight.intensity = 0.62;
        fillLight.position.set(-2.3, 1.5, 1.6);

        rimLeft.color.setHex(0xffe8cf);
        rimLeft.intensity = 1.45;
        rimLeft.position.set(-1.6, 2.1, -2.3);

        rimRight.color.setHex(0xdcebff);
        rimRight.intensity = 0.95;
        rimRight.position.set(1.7, 1.5, -2.2);

        hemiLight.color.setHex(0xeef2f7);
        hemiLight.groundColor.setHex(0x353840);
        hemiLight.intensity = 0.42;

        applyClayOverride(overrideTargetRoot);
        break;

      case 'WIREFRAME':
        scene.background = new THREE.Color(0x0f141e);
        scene.environment = envMaps.CLAY.texture;
        scene.environmentIntensity = 0.45;
        renderer.toneMappingExposure = 1.0;

        cyclorama.material.color.setHex(0x131924);
        cyclorama.material.emissive.setHex(0x0c1018);
        cyclorama.material.emissiveIntensity = 0.15;
        cyclorama.material.roughness = 0.92;
        cyclorama.material.metalness = 0.0;
        cyclorama.material.envMapIntensity = 0.20;
        contactMat.opacity = 0.55;

        keyLight.color.setHex(0xe2f0ff);
        keyLight.intensity = 1.75;
        keyLight.position.set(2.0, 2.6, 2.2);
        fillLight.color.setHex(0x94c5ff);
        fillLight.intensity = 0.85;
        rimLeft.color.setHex(0x38bdf8);
        rimLeft.intensity = 1.35;
        rimRight.color.setHex(0x818cf8);
        rimRight.intensity = 0.95;
        hemiLight.color.setHex(0x94a3b8);
        hemiLight.groundColor.setHex(0x111827);
        hemiLight.intensity = 0.55;

        applyWireframeOverride(overrideTargetRoot);
        break;

      case 'SSS_INSPECTOR':
        scene.background = new THREE.Color(0x0b0c12);
        scene.environment = envMaps.SSS_INSPECTOR.texture;
        scene.environmentIntensity = 0.62;
        renderer.toneMappingExposure = 1.05;

        cyclorama.material.color.setHex(0x12131b);
        cyclorama.material.emissive.setHex(0x0a0b10);
        cyclorama.material.emissiveIntensity = 0.12;
        cyclorama.material.roughness = 0.72;
        cyclorama.material.metalness = 0.05;
        cyclorama.material.envMapIntensity = 0.40;
        contactMat.opacity = 0.78;

        // Low front key so backlit skin translucency & hair TT/TRT dominate visually
        keyLight.color.setHex(0xdde8ff);
        keyLight.intensity = 0.62;
        keyLight.position.set(1.6, 2.1, 2.4);

        fillLight.color.setHex(0x9ab8e8);
        fillLight.intensity = 0.34;
        fillLight.position.set(-2.1, 1.5, 2.0);

        // Blazing warm sunset-amber rear rim lights to ignite Penner/Jimenez SSS + Marschner TT!
        rimLeft.color.setHex(0xff9c54);
        rimLeft.intensity = 4.2;
        rimLeft.position.set(-1.35, 1.75, -2.15);

        rimRight.color.setHex(0xff7842);
        rimRight.intensity = 3.8;
        rimRight.position.set(1.35, 1.65, -2.15);

        hemiLight.color.setHex(0x4a5570);
        hemiLight.groundColor.setHex(0x1c1414);
        hemiLight.intensity = 0.28;
        break;

      case 'CREAM_STUDIO':
      default:
        activeMode = 'CREAM_STUDIO';
        scene.background = new THREE.Color(0xf2e8da);
        scene.environment = envMaps.CREAM_STUDIO.texture;
        scene.environmentIntensity = 0.62;
        renderer.toneMappingExposure = 0.94;

        // Warm #EFE7DC seamless cyclorama calibrated for AgXToneMapping to match v3_ref_01 & v3_ref_02
        cyclorama.material.color.setHex(0xf5ead9);
        cyclorama.material.emissive.setHex(0xf4e8d6);
        cyclorama.material.emissiveIntensity = 0.54;
        cyclorama.material.roughness = 0.94;
        cyclorama.material.metalness = 0.0;
        cyclorama.material.envMapIntensity = 0.28;
        contactMat.opacity = 0.66;

        // Punchy studio 3-point softbox + clean rear 180° audit lighting (rich leather/denim/hair contrast)
        keyLight.color.setHex(0xfff7ec);
        keyLight.intensity = 1.95;
        keyLight.position.set(1.85, 2.55, 2.35);

        fillLight.color.setHex(0xebf2ff);
        fillLight.intensity = 0.58;
        fillLight.position.set(-2.25, 1.75, 1.9);

        rimLeft.color.setHex(0xfff2e2);
        rimLeft.intensity = 1.15;
        rimLeft.position.set(-1.55, 2.15, -2.45);

        rimRight.color.setHex(0xebf2ff);
        rimRight.intensity = 0.72;
        rimRight.position.set(1.65, 1.55, -2.35);

        hemiLight.color.setHex(0xfffaf2);
        hemiLight.groundColor.setHex(0xd4c5ad);
        hemiLight.intensity = 0.28;
        break;
    }

    cyclorama.material.needsUpdate = true;
    return activeMode;
  }

  function setStandbyVisible(visible) {
    standbyStage.visible = Boolean(visible);
    contactShadow.visible = !visible;
  }

  function onCharacterMounted(rootGroup) {
    overrideTargetRoot = rootGroup;
    if (activeMode === 'CLAY') {
      applyClayOverride(rootGroup);
    } else if (activeMode === 'WIREFRAME') {
      applyWireframeOverride(rootGroup);
    }
  }

  function dispose() {
    restoreCharacterOverrides();
    wireBaseMat?.dispose();
    wireLineMat?.dispose();
    Object.values(envMaps).forEach((rt) => rt.dispose());
    contactTex.dispose();
    contactGeo.dispose();
    contactMat.dispose();
    cyclorama.geometry.dispose();
    cyclorama.material.dispose();
  }

  // Initialize default mode immediately
  setMode('CREAM_STUDIO', null);

  return {
    studioGroup,
    cyclorama,
    setMode,
    getMode: () => activeMode,
    onCharacterMounted,
    restoreCharacterOverrides,
    setStandbyVisible,
    dispose,
  };
}
