import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const PALETTE = {
  bg: 0xf7f8fa,
  gridMajor: 0xcbd5e1,
  gridMinor: 0xe2e8f0,
  gtEdge: 0xe11d48,
  gtVertex: 0xf59e0b,
  predEdge: 0x16a34a,
  predVertex: 0x22c55e,
  hullFill: 0x16a34a,
  hullEdge: 0x15803d,
};

const COLMAP_POINT_SIZE = 4.0;
const DEPTH_POINT_SIZE = 2.5;
const WIREFRAME_THICKNESS = 1.5;
const HANDOFF_FRAME_COUNT = 10;
const PLAYBACK_FPS = 12;

const I18N = {
  en: {
    pageTitle: 'WireDiT — 3D Roof Wireframe Reconstruction',
    colmap: 'COLMAP',
    depth: 'Depth',
    gt: 'Ground Truth',
    gtShort: 'GT',
    pred: 'Prediction',
    predShort: 'Pred',
    scenePrefix: 'Scene',
    aiTitle: 'Scene Preview',
    aiGenerated: 'AI Generated',
    hide: 'Hide',
    show: 'Show',
    hideTitle: 'Hide preview',
    showTitle: 'Show AI scene preview',
    enlargeTitle: 'Click to enlarge',
    aiDisclaimer: 'AI-generated images for showcase — original RGB images are not available in the dataset.',
    aiDisclaimerLg: 'AI-generated showcase images synthesized from the 3D scene — original RGB photos are not available in the dataset.',
    close: '× Close',
    viewWord: 'View',
    orbitHint: 'Drag to rotate · Scroll to zoom',
    orbitHintTouch: 'Drag to rotate · Pinch to zoom',
    loadingScene: 'Loading scene…',
    play: 'Play',
    pause: 'Pause',
    stepWord: 'Step',
    stage1: 'Stage 1',
    handoff: 'Hull Crop',
    stage2: 'Stage 2',
    final: 'Final',
  },
  cs: {
    pageTitle: 'WireDiT — 3D rekonstrukce drátového modelu střechy',
    colmap: 'COLMAP',
    depth: 'Hloubka',
    gt: 'Referenční',
    gtShort: 'Ref.',
    pred: 'Predikce',
    predShort: 'Pred.',
    scenePrefix: 'Dům',
    aiTitle: 'Náhled scény',
    aiGenerated: 'Generováno AI',
    hide: 'Skrýt',
    show: 'Zobrazit',
    hideTitle: 'Skrýt náhled',
    showTitle: 'Zobrazit AI náhled scény',
    enlargeTitle: 'Kliknutím zvětšíte',
    aiDisclaimer: 'AI generované náhledy pro ukázku — původní RGB snímky nejsou v datové sadě k dispozici.',
    aiDisclaimerLg: 'AI generované ukázkové snímky vytvořené z 3D scény — původní RGB fotografie nejsou v datové sadě k dispozici.',
    close: '× Zavřít',
    viewWord: 'Pohled',
    orbitHint: 'Tažením otáčejte · Kolečkem přibližujte',
    orbitHintTouch: 'Tažením otáčejte · Dvěma prsty přibližujte',
    loadingScene: 'Načítám scénu…',
    play: 'Přehrát',
    pause: 'Pauza',
    stepWord: 'Krok',
    stage1: 'Fáze 1',
    handoff: 'Ořez',
    stage2: 'Fáze 2',
    final: 'Výsledek',
  },
};

const LANG = new URLSearchParams(window.location.search).get('lang') === 'cs' ? 'cs' : 'en';
const T = I18N[LANG];
const IS_TOUCH = window.matchMedia?.('(pointer: coarse)').matches ?? false;
const IS_EMBEDDED = (() => {
  try { return window.self !== window.top; } catch { return true; }
})();

function applyStaticTranslations() {
  document.documentElement.lang = LANG;
  document.title = T.pageTitle;
  if (IS_EMBEDDED) document.body.classList.add('is-embedded');
  for (const el of document.querySelectorAll('[data-i18n]')) {
    const key = el.getAttribute('data-i18n');
    if (key === 'orbitHint') {
      el.textContent = IS_TOUCH ? T.orbitHintTouch : T.orbitHint;
    } else if (key && Object.prototype.hasOwnProperty.call(T, key)) {
      el.textContent = T[key];
    }
  }
}

const UP_Y = new THREE.Vector3(0, 1, 0);
const _instMat = new THREE.Matrix4();
const _instQuat = new THREE.Quaternion();
const _instScale = new THREE.Vector3();
const _instMid = new THREE.Vector3();
const _instDir = new THREE.Vector3();
const _instPosA = new THREE.Vector3();
const _instPosB = new THREE.Vector3();
const _textDecoder = new TextDecoder('utf-8');

const state = {
  scenes: [],
  currentSceneId: null,
  activeScene: null,
  layers: {
    colmap: true,
    depth: true,
    gt: false,
    pred: true,
  },
  trajectory: {
    frames: [],
    totalDenoiseSteps: 100,
    currentIdx: -1,
    playing: false,
    playAccum: 0,
    lastFrameTime: 0,
  },
  aiPreview: {
    images: [],
    sceneLabel: '',
    currentIdx: 0,
    collapsed: window.innerWidth <= 760,
    lightboxOpen: false,
  },
};

const dom = {
  viewport: document.getElementById('viewport'),
  sceneButtons: document.getElementById('scene-buttons'),
  btnColmap: document.getElementById('btn-colmap'),
  btnDepth: document.getElementById('btn-depth'),
  btnGt: document.getElementById('btn-gt'),
  btnPred: document.getElementById('btn-pred'),
  orbitHint: document.getElementById('orbit-hint'),
  aiCard: document.getElementById('ai-card'),
  aiCardBody: document.getElementById('ai-card-body'),
  btnAiToggle: document.getElementById('btn-ai-toggle'),
  aiList: document.getElementById('ai-list'),
  aiLightbox: document.getElementById('ai-lightbox'),
  aiLightboxTitle: document.getElementById('ai-lightbox-title'),
  aiLightboxImg: document.getElementById('ai-lightbox-img'),
  btnLightboxClose: document.getElementById('btn-lightbox-close'),
  btnLightboxPrev: document.getElementById('btn-lightbox-prev'),
  btnLightboxNext: document.getElementById('btn-lightbox-next'),
  loadingPill: document.getElementById('loading-pill'),
  loadingText: document.getElementById('loading-text'),
  errorBanner: document.getElementById('error-banner'),
  errorText: document.getElementById('error-text'),
  btnErrorClose: document.getElementById('btn-error-close'),
  timelinePanel: document.getElementById('timeline-panel'),
  btnPlay: document.getElementById('btn-play'),
  iconPlay: document.getElementById('icon-play'),
  iconPause: document.getElementById('icon-pause'),
  playLabel: document.getElementById('play-label'),
  stageBadge: document.getElementById('stage-badge'),
  stepText: document.getElementById('step-text'),
  timelineSlider: document.getElementById('timeline-slider'),
};

// Three.js scene setup (Y-up)
const renderer = new THREE.WebGLRenderer({
  antialias: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
dom.viewport.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(PALETTE.bg);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 2000);
camera.up.set(0, 1, 0);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = true;
// On desktop iframe, keep wheel zoom off until first drag so parent-page scroll isn't trapped; allow touch pinch immediately
controls.enableZoom = !IS_EMBEDDED || IS_TOUCH;
controls.target.set(0, 0, 0);

const ambientLight = new THREE.AmbientLight(0xffffff, 0.55);
scene.add(ambientLight);
const hemiLight = new THREE.HemisphereLight(0xffffff, 0x475569, 0.55);
hemiLight.position.set(0, 1, 0);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xffffff, 0.9);
keyLight.position.set(1.0, 1.8, 1.2);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.4);
fillLight.position.set(-1.2, 0.7, -0.9);
scene.add(fillLight);

const contentGroup = new THREE.Group();
scene.add(contentGroup);
const helpersGroup = new THREE.Group();
scene.add(helpersGroup);

// In-memory cache of parsed & built scenes (instant switch back) + deduplicated fetches
const sceneCache = new Map();
const inflightLoads = new Map();
let activeLoadToken = 0;

function getDpr() {
  return Math.min(window.devicePixelRatio || 1, 2);
}

function getPointScale() {
  const minDim = Math.min(window.innerWidth, window.innerHeight);
  return Math.max(0.38, Math.min(1.0, minDim / 760));
}

function showLoading(msg) {
  dom.loadingText.textContent = msg;
  dom.loadingPill.hidden = false;
}

function hideLoading() {
  dom.loadingPill.hidden = true;
}

function showError(err) {
  const msg = err instanceof Error ? err.message : String(err);
  console.error('[Visualizer]', err);
  dom.errorText.textContent = msg;
  dom.errorBanner.hidden = false;
}

function clearError() {
  dom.errorBanner.hidden = true;
  dom.errorText.textContent = '';
}

// GPU uint16 normalized XYZ dequantization + spherical shading + sRGB->linear decode
function createQuantizedPointsMaterial({ size, origin, span }) {
  const material = new THREE.PointsMaterial({
    size: size * getDpr() * getPointScale(),
    sizeAttenuation: false,
    vertexColors: true,
    color: 0xffffff,
  });

  const uOrigin = new THREE.Vector3(origin[0], origin[1], origin[2]);
  const uSpan = new THREE.Vector3(span[0], span[1], span[2]);

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uOrigin = { value: uOrigin };
    shader.uniforms.uSpan = { value: uSpan };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uOrigin;
        uniform vec3 uSpan;`,
      )
      .replace(
        '#include <begin_vertex>',
        'vec3 transformed = uOrigin + position * uSpan;',
      );

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `vec2 pCoord = gl_PointCoord * 2.0 - 1.0;
      float r2 = dot( pCoord, pCoord );
      if ( r2 > 1.0 ) discard;
      float sphereZ = sqrt( 1.0 - r2 );
      vec3 sphereN = vec3( pCoord.x, -pCoord.y, sphereZ );
      float sphereShade = 0.66 + 0.34 * max( dot( sphereN, normalize( vec3( 0.35, 0.45, 0.82 ) ) ), 0.0 );
      #if defined( USE_COLOR )
        vec3 srgbLin = mix(
          vColor / 12.92,
          pow( ( vColor + 0.055 ) / 1.055, vec3( 2.4 ) ),
          step( vec3( 0.04045 ), vColor )
        );
        diffuseColor.rgb *= srgbLin;
      #endif
      diffuseColor.rgb *= sphereShade;`,
    );
  };
  material.customProgramCacheKey = () => 'srgb-sphere-u16-points-web-v2';
  return material;
}

function disposeObjectTree(root) {
  root.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) {
        for (const m of obj.material) m.dispose();
      } else {
        obj.material.dispose();
      }
    }
    if (typeof obj.dispose === 'function' && obj !== root) {
      obj.dispose();
    }
  });
}

function rebuildGroundGrid(radius = 10, floorY = 0) {
  disposeObjectTree(helpersGroup);
  helpersGroup.clear();
  const gridSize = Math.max(Math.ceil(radius * 2.6), 4);
  const grid = new THREE.GridHelper(gridSize, 20, PALETTE.gridMajor, PALETTE.gridMinor);
  grid.position.set(0, floorY, 0);
  helpersGroup.add(grid);
}

// Re-interleave lossless byte-split planar uint16 ([xHi, yHi, zHi, xLo, yLo, zLo]) into Uint16Array(N*3)
function unpackByteSplitUint16(bytes, count) {
  if (bytes.byteLength !== count * 6) {
    throw new Error(`Byte-split uint16 size mismatch: got ${bytes.byteLength}B, expected ${count * 6}B`);
  }
  const out = new Uint16Array(count * 3);
  const yHiOff = count;
  const zHiOff = count * 2;
  const xLoOff = count * 3;
  const yLoOff = count * 4;
  const zLoOff = count * 5;
  for (let i = 0; i < count; i += 1) {
    const i3 = i * 3;
    out[i3] = (bytes[i] << 8) | bytes[xLoOff + i];
    out[i3 + 1] = (bytes[yHiOff + i] << 8) | bytes[yLoOff + i];
    out[i3 + 2] = (bytes[zHiOff + i] << 8) | bytes[zLoOff + i];
  }
  return out;
}

function buildQuantizedPointCloud({ xyzBytes, rgbBytes, count, center, radius, size, bboxMin, bboxMax }) {
  if (rgbBytes.byteLength !== count * 3) {
    throw new Error(`RGB buffer size mismatch: got ${rgbBytes.byteLength}B, expected ${count * 3}B`);
  }

  const u16Xyz = unpackByteSplitUint16(xyzBytes, count);
  // Copy RGB slice so the large S23W download ArrayBuffer can be garbage-collected
  const rgb = new Uint8Array(rgbBytes);

  const geometry = new THREE.BufferGeometry();
  // Upload Uint16Array directly to WebGL as normalized [0, 1] attribute (6 B/pt VRAM)
  geometry.setAttribute('position', new THREE.BufferAttribute(u16Xyz, 3, true));
  geometry.setAttribute('color', new THREE.BufferAttribute(rgb, 3, true));
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), Math.max(radius * 1.5, 1));

  const origin = [
    bboxMin[0] - center[0],
    bboxMin[1] - center[1],
    bboxMin[2] - center[2],
  ];
  const span = [
    bboxMax[0] - bboxMin[0],
    bboxMax[1] - bboxMin[1],
    bboxMax[2] - bboxMin[2],
  ];

  const points = new THREE.Points(geometry, createQuantizedPointsMaterial({ size, origin, span }));
  points.frustumCulled = false;
  return points;
}

function buildGtWireframe(rawVertices, rawEdges, center, radius) {
  const group = new THREE.Group();
  const [cx, cy, cz] = center;

  const vertices = rawVertices.map((v, i) => {
    if (!Array.isArray(v) || v.length !== 3) throw new Error(`Invalid gt_vertices[${i}]`);
    return new THREE.Vector3(v[0] - cx, v[1] - cy, v[2] - cz);
  });

  const edges = rawEdges.map((e, i) => {
    if (!Array.isArray(e) || e.length !== 2) throw new Error(`Invalid gt_edges[${i}]`);
    const [a, b] = e;
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b < 0 || a >= vertices.length || b >= vertices.length) {
      throw new Error(`Out-of-range gt_edges[${i}]`);
    }
    return [a, b];
  });

  const edgeRadius = Math.max(radius * 0.0045, 0.012) * WIREFRAME_THICKNESS;
  const vertexRadius = edgeRadius * 1.85;

  if (vertices.length > 0) {
    const sphereMat = new THREE.MeshStandardMaterial({ color: PALETTE.gtVertex, roughness: 0.3, metalness: 0.1 });
    const vertexMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 14, 10), sphereMat, vertices.length);
    vertexMesh.frustumCulled = false;
    _instScale.set(vertexRadius, vertexRadius, vertexRadius);
    _instQuat.identity();
    for (let i = 0; i < vertices.length; i += 1) {
      _instMat.compose(vertices[i], _instQuat, _instScale);
      vertexMesh.setMatrixAt(i, _instMat);
    }
    vertexMesh.instanceMatrix.needsUpdate = true;
    group.add(vertexMesh);
  }

  if (edges.length > 0) {
    const cylMat = new THREE.MeshStandardMaterial({ color: PALETTE.gtEdge, roughness: 0.35, metalness: 0.1 });
    const edgeMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 10, 1), cylMat, edges.length);
    edgeMesh.frustumCulled = false;
    for (let i = 0; i < edges.length; i += 1) {
      const [a, b] = edges[i];
      const pA = vertices[a];
      const pB = vertices[b];
      _instDir.subVectors(pB, pA);
      const len = _instDir.length();
      if (len < 1e-6) {
        _instScale.set(0, 0, 0);
        _instMat.compose(pA, _instQuat.identity(), _instScale);
      } else {
        _instMid.addVectors(pA, pB).multiplyScalar(0.5);
        _instDir.divideScalar(len);
        _instQuat.setFromUnitVectors(UP_Y, _instDir);
        _instScale.set(edgeRadius, len, edgeRadius);
        _instMat.compose(_instMid, _instQuat, _instScale);
      }
      edgeMesh.setMatrixAt(i, _instMat);
    }
    edgeMesh.instanceMatrix.needsUpdate = true;
    group.add(edgeMesh);
  }

  return { group };
}

function centerVerticesFlat(rawVertices, center, label) {
  if (!Array.isArray(rawVertices)) throw new Error(`Invalid ${label}`);
  const n = rawVertices.length;
  const out = new Float32Array(n * 3);
  const [cx, cy, cz] = center;
  for (let i = 0; i < n; i += 1) {
    const v = rawVertices[i];
    if (!Array.isArray(v) || v.length !== 3 || !Number.isFinite(v[0]) || !Number.isFinite(v[1]) || !Number.isFinite(v[2])) {
      throw new Error(`Invalid ${label}[${i}]`);
    }
    const i3 = i * 3;
    out[i3] = v[0] - cx;
    out[i3 + 1] = v[1] - cy;
    out[i3 + 2] = v[2] - cz;
  }
  return out;
}

function packEdges(rawEdges, nVerts, label) {
  if (!Array.isArray(rawEdges)) throw new Error(`Invalid ${label}`);
  const n = rawEdges.length;
  const out = new Uint32Array(n * 2);
  for (let i = 0; i < n; i += 1) {
    const e = rawEdges[i];
    if (!Array.isArray(e) || e.length !== 2) throw new Error(`Invalid ${label}[${i}]`);
    const [a, b] = e;
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b < 0 || a >= nVerts || b >= nVerts) {
      throw new Error(`Out-of-range ${label}[${i}]`);
    }
    out[i * 2] = a;
    out[i * 2 + 1] = b;
  }
  return out;
}

function buildTimelineFrames(traj, center) {
  const frames = [];
  let maxVerts = 0;
  let maxEdges = 0;

  const s1Steps = Array.isArray(traj.stage1_steps) ? traj.stage1_steps : [];
  const s2Steps = Array.isArray(traj.stage2_steps) ? traj.stage2_steps : [];
  const nStepsS1 = Number.isInteger(traj.meta?.n_steps_stage1)
    ? traj.meta.n_steps_stage1
    : (s1Steps.length > 0 ? s1Steps[s1Steps.length - 1].step : 0);
  const nStepsS2 = Number.isInteger(traj.meta?.n_steps_stage2)
    ? traj.meta.n_steps_stage2
    : (s2Steps.length > 0 ? s2Steps[s2Steps.length - 1].step : 0);
  const totalDenoiseSteps = Math.max(nStepsS1 + nStepsS2, 1);

  if (s1Steps.length > 0) {
    for (let i = 0; i < s1Steps.length; i += 1) {
      const item = s1Steps[i];
      const verts = centerVerticesFlat(item.v, center, `stage1_steps[${i}].v`);
      const nVerts = item.v.length;
      const edges = packEdges(item.e, nVerts, `stage1_steps[${i}].e`);
      const nEdges = item.e.length;
      if (nVerts > maxVerts) maxVerts = nVerts;
      if (nEdges > maxEdges) maxEdges = nEdges;
      const s = item.step ?? i;
      frames.push({ stage: 'stage1', globalStep: s, verts, nVerts, edges, nEdges, showHull: false });
    }
  }

  const hasValidHull = Boolean(
    traj.hull && Array.isArray(traj.hull.verts) && traj.hull.verts.length >= 3
    && Array.isArray(traj.hull.faces) && traj.hull.faces.length >= 1,
  );
  if (hasValidHull) {
    const lastS1 = frames.length > 0 ? frames[frames.length - 1] : null;
    for (let k = 1; k <= HANDOFF_FRAME_COUNT; k += 1) {
      frames.push({
        stage: 'handoff',
        globalStep: nStepsS1,
        verts: lastS1 ? lastS1.verts : new Float32Array(0),
        nVerts: lastS1 ? lastS1.nVerts : 0,
        edges: lastS1 ? lastS1.edges : new Uint32Array(0),
        nEdges: lastS1 ? lastS1.nEdges : 0,
        showHull: true,
      });
    }
  }

  if (s2Steps.length > 0) {
    for (let i = 0; i < s2Steps.length; i += 1) {
      const item = s2Steps[i];
      const verts = centerVerticesFlat(item.v, center, `stage2_steps[${i}].v`);
      const nVerts = item.v.length;
      const edges = packEdges(item.e, nVerts, `stage2_steps[${i}].e`);
      const nEdges = item.e.length;
      if (nVerts > maxVerts) maxVerts = nVerts;
      if (nEdges > maxEdges) maxEdges = nEdges;
      const s = item.step ?? i;
      frames.push({ stage: 'stage2', globalStep: nStepsS1 + s, verts, nVerts, edges, nEdges, showHull: false });
    }
  }

  if (traj.final && Array.isArray(traj.final.v) && Array.isArray(traj.final.e)) {
    const verts = centerVerticesFlat(traj.final.v, center, 'final.v');
    const nVerts = traj.final.v.length;
    const edges = packEdges(traj.final.e, nVerts, 'final.e');
    const nEdges = traj.final.e.length;
    if (nVerts > maxVerts) maxVerts = nVerts;
    if (nEdges > maxEdges) maxEdges = nEdges;
    frames.push({ stage: 'final', globalStep: totalDenoiseSteps, verts, nVerts, edges, nEdges, showHull: false });
  }

  return { frames, totalDenoiseSteps, maxVerts, maxEdges, hasValidHull };
}

function buildPredWireframe(maxVerts, maxEdges, radius) {
  const group = new THREE.Group();
  let vertexMesh = null;
  let edgeMesh = null;

  if (maxVerts > 0) {
    const sphereMat = new THREE.MeshStandardMaterial({ color: PALETTE.predVertex, roughness: 0.3, metalness: 0.1 });
    vertexMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 14, 10), sphereMat, maxVerts);
    vertexMesh.count = 0;
    vertexMesh.visible = false;
    vertexMesh.frustumCulled = false;
    group.add(vertexMesh);
  }

  if (maxEdges > 0) {
    const cylMat = new THREE.MeshStandardMaterial({ color: PALETTE.predEdge, roughness: 0.35, metalness: 0.1 });
    edgeMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 10, 1), cylMat, maxEdges);
    edgeMesh.count = 0;
    edgeMesh.visible = false;
    edgeMesh.frustumCulled = false;
    group.add(edgeMesh);
  }

  return { group, vertexMesh, edgeMesh, radius };
}

function buildHullMesh(hull, center) {
  const group = new THREE.Group();
  const positions = centerVerticesFlat(hull.verts, center, 'hull.verts');
  const nVerts = hull.verts.length;
  const nFaces = hull.faces.length;
  const indices = new Uint32Array(nFaces * 3);

  for (let i = 0; i < nFaces; i += 1) {
    const [a, b, c] = hull.faces[i];
    if (!Number.isInteger(a) || !Number.isInteger(b) || !Number.isInteger(c) || a < 0 || b < 0 || c < 0 || a >= nVerts || b >= nVerts || c >= nVerts) {
      throw new Error(`Out-of-range hull.faces[${i}]`);
    }
    const i3 = i * 3;
    indices[i3] = a;
    indices[i3 + 1] = b;
    indices[i3 + 2] = c;
  }

  const hullGeo = new THREE.BufferGeometry();
  hullGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  hullGeo.setIndex(new THREE.BufferAttribute(indices, 1));
  hullGeo.computeVertexNormals();

  const fillMesh = new THREE.Mesh(
    hullGeo,
    new THREE.MeshStandardMaterial({
      color: PALETTE.hullFill,
      opacity: 0.22,
      transparent: true,
      side: THREE.DoubleSide,
      depthWrite: false,
      roughness: 0.5,
      metalness: 0.05,
    }),
  );
  fillMesh.renderOrder = 2;
  fillMesh.frustumCulled = false;
  group.add(fillMesh);

  const edgeLines = new THREE.LineSegments(
    new THREE.EdgesGeometry(hullGeo, 1),
    new THREE.LineBasicMaterial({ color: PALETTE.hullEdge, transparent: true, opacity: 0.85 }),
  );
  edgeLines.renderOrder = 3;
  edgeLines.frustumCulled = false;
  group.add(edgeLines);

  group.visible = false;
  return { group };
}

function updatePredInstances(predObjects, frame) {
  if (!predObjects || !frame) return;
  const edgeRadius = Math.max(predObjects.radius * 0.0045, 0.012) * WIREFRAME_THICKNESS;
  const vertexRadius = edgeRadius * 1.85;
  const { verts, nVerts, edges, nEdges } = frame;

  if (predObjects.vertexMesh) {
    predObjects.vertexMesh.count = nVerts;
    predObjects.vertexMesh.visible = nVerts > 0;
    if (nVerts > 0) {
      _instScale.set(vertexRadius, vertexRadius, vertexRadius);
      _instQuat.identity();
      for (let i = 0; i < nVerts; i += 1) {
        const i3 = i * 3;
        _instPosA.set(verts[i3], verts[i3 + 1], verts[i3 + 2]);
        _instMat.compose(_instPosA, _instQuat, _instScale);
        predObjects.vertexMesh.setMatrixAt(i, _instMat);
      }
      predObjects.vertexMesh.instanceMatrix.needsUpdate = true;
    }
  }

  if (predObjects.edgeMesh) {
    predObjects.edgeMesh.count = nEdges;
    predObjects.edgeMesh.visible = nEdges > 0;
    if (nEdges > 0) {
      for (let i = 0; i < nEdges; i += 1) {
        const a3 = edges[i * 2] * 3;
        const b3 = edges[i * 2 + 1] * 3;
        _instPosA.set(verts[a3], verts[a3 + 1], verts[a3 + 2]);
        _instPosB.set(verts[b3], verts[b3 + 1], verts[b3 + 2]);
        _instDir.subVectors(_instPosB, _instPosA);
        const len = _instDir.length();
        if (len < 1e-6) {
          _instScale.set(0, 0, 0);
          _instMat.compose(_instPosA, _instQuat.identity(), _instScale);
        } else {
          _instMid.addVectors(_instPosA, _instPosB).multiplyScalar(0.5);
          _instDir.divideScalar(len);
          _instQuat.setFromUnitVectors(UP_Y, _instDir);
          _instScale.set(edgeRadius, len, edgeRadius);
          _instMat.compose(_instMid, _instQuat, _instScale);
        }
        predObjects.edgeMesh.setMatrixAt(i, _instMat);
      }
      predObjects.edgeMesh.instanceMatrix.needsUpdate = true;
    }
  }
}

function syncActiveLayerVisibility() {
  const s = state.activeScene;
  if (!s) return;
  if (s.colmapPoints) s.colmapPoints.visible = state.layers.colmap;
  if (s.depthPoints) s.depthPoints.visible = state.layers.depth;
  if (s.gtObjects) s.gtObjects.group.visible = state.layers.gt;

  const frame = state.trajectory.currentIdx >= 0 ? state.trajectory.frames[state.trajectory.currentIdx] : null;
  if (s.predObjects) s.predObjects.group.visible = state.layers.pred;
  if (s.hullObjects) s.hullObjects.group.visible = state.layers.pred && Boolean(frame?.showHull);
}

function syncActivePointSizes() {
  const s = state.activeScene;
  if (!s) return;
  const scale = getDpr() * getPointScale();
  if (s.colmapPoints) s.colmapPoints.material.size = COLMAP_POINT_SIZE * scale;
  if (s.depthPoints) s.depthPoints.material.size = DEPTH_POINT_SIZE * scale;
}

function updateTimelineUi() {
  const traj = state.trajectory;
  if (traj.frames.length === 0 || traj.currentIdx < 0) return;

  const frame = traj.frames[traj.currentIdx];
  dom.timelineSlider.value = String(traj.currentIdx);

  const stageMeta = {
    stage1: { label: T.stage1, cls: 'stage-stage1' },
    handoff: { label: T.handoff, cls: 'stage-handoff' },
    stage2: { label: T.stage2, cls: 'stage-stage2' },
    final: { label: T.final, cls: 'stage-final' },
  }[frame.stage];

  dom.stageBadge.textContent = stageMeta.label;
  dom.stageBadge.className = `stage-pill ${stageMeta.cls}`;
  dom.stepText.textContent = `${T.stepWord} ${frame.globalStep} / ${traj.totalDenoiseSteps}`;

  dom.iconPlay.toggleAttribute('hidden', traj.playing);
  dom.iconPause.toggleAttribute('hidden', !traj.playing);
  dom.playLabel.textContent = traj.playing ? T.pause : T.play;
  dom.btnPlay.setAttribute('aria-pressed', String(traj.playing));
}

function applyTrajectoryFrame(idx) {
  const traj = state.trajectory;
  if (traj.frames.length === 0 || !state.activeScene) return;
  traj.currentIdx = THREE.MathUtils.clamp(idx, 0, traj.frames.length - 1);
  updatePredInstances(state.activeScene.predObjects, traj.frames[traj.currentIdx]);
  syncActiveLayerVisibility();
  updateTimelineUi();
  requestRender();
}

function stopPlayback() {
  const traj = state.trajectory;
  if (!traj.playing) return;
  traj.playing = false;
  traj.playAccum = 0;
  traj.lastFrameTime = 0;
  updateTimelineUi();
}

function startPlaybackFromStart() {
  const traj = state.trajectory;
  if (traj.frames.length === 0) return;
  applyTrajectoryFrame(0);
  traj.playing = true;
  traj.playAccum = 0;
  traj.lastFrameTime = 0;
  updateTimelineUi();
  requestRender();
}

function togglePlayback() {
  const traj = state.trajectory;
  if (traj.frames.length === 0) return;
  if (traj.playing) {
    stopPlayback();
    return;
  }
  if (!state.layers.pred) {
    setLayer('pred', true);
  }
  if (traj.currentIdx >= traj.frames.length - 1) {
    applyTrajectoryFrame(0);
  }
  traj.playing = true;
  traj.playAccum = 0;
  traj.lastFrameTime = 0;
  updateTimelineUi();
  requestRender();
}

function resetCamera() {
  const radius = Math.max(state.activeScene?.meta?.radius || 10, 0.5);
  camera.fov = 45;
  const fovRad = THREE.MathUtils.degToRad(camera.fov);
  const dist = Math.max((radius / Math.sin(fovRad / 2)) * 1.15, 1.5);
  const elev = THREE.MathUtils.degToRad(28);
  const azim = THREE.MathUtils.degToRad(45);
  const horiz = dist * Math.cos(elev);

  camera.position.set(horiz * Math.cos(azim), dist * Math.sin(elev), horiz * Math.sin(azim));
  camera.up.set(0, 1, 0);
  camera.near = Math.max(0.01, radius * 0.002);
  camera.far = Math.max(500, radius * 80);
  camera.updateProjectionMatrix();

  controls.target.set(0, 0, 0);
  controls.maxDistance = Math.max(200, radius * 25);
  controls.update();
  requestRender();
}

function setLayer(key, visible) {
  state.layers[key] = visible;
  const btnMap = {
    colmap: dom.btnColmap,
    depth: dom.btnDepth,
    gt: dom.btnGt,
    pred: dom.btnPred,
  };
  const btn = btnMap[key];
  btn.classList.toggle('is-active', visible);
  btn.setAttribute('aria-pressed', String(visible));
  syncActiveLayerVisibility();
  requestRender();
}

function updateSceneButtonSelection() {
  for (const btn of dom.sceneButtons.querySelectorAll('.scene-btn')) {
    const active = btn.dataset.sceneId === state.currentSceneId;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
}

function validateBboxPair(minArr, maxArr, label) {
  if (!Array.isArray(minArr) || minArr.length !== 3 || !minArr.every(Number.isFinite)
    || !Array.isArray(maxArr) || maxArr.length !== 3 || !maxArr.every(Number.isFinite)) {
    throw new Error(`Invalid ${label} bbox in scene header`);
  }
  for (let d = 0; d < 3; d += 1) {
    if (minArr[d] > maxArr[d]) throw new Error(`Inverted ${label} bbox axis ${d}`);
  }
}

// Parse single-file S23W container: [4B "S23W"][4B u32 headerLen][UTF-8 JSON header][binary blobs]
function parseS23W(arrayBuffer) {
  if (arrayBuffer.byteLength < 8) {
    throw new Error(`Truncated S23W file (${arrayBuffer.byteLength}B)`);
  }
  const view = new DataView(arrayBuffer);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== 'S23W') {
    throw new Error(`Invalid scene file magic: expected "S23W", got ${JSON.stringify(magic)}`);
  }
  const headerLen = view.getUint32(4, true);
  const dataStart = 8 + headerLen;
  if (dataStart > arrayBuffer.byteLength) {
    throw new Error(`Corrupt S23W header length (${headerLen}B > ${arrayBuffer.byteLength - 8}B)`);
  }

  const header = JSON.parse(_textDecoder.decode(new Uint8Array(arrayBuffer, 8, headerLen)));
  if (header.version !== 1) {
    throw new Error(`Unsupported S23W version: ${String(header.version)}`);
  }
  if (!Array.isArray(header.center) || header.center.length !== 3 || !header.center.every(Number.isFinite)) {
    throw new Error('Invalid center in S23W header');
  }
  if (typeof header.radius !== 'number' || !Number.isFinite(header.radius) || header.radius <= 0) {
    throw new Error('Invalid radius in S23W header');
  }
  if (header.encoding?.xyz !== 'uint16_bytesplit') {
    throw new Error(`Unsupported S23W XYZ encoding: ${String(header.encoding?.xyz)}`);
  }
  if (header.counts.colmap > 0) {
    validateBboxPair(header.encoding.colmap_bbox_min, header.encoding.colmap_bbox_max, 'colmap');
  }
  if (header.counts.depth > 0) {
    validateBboxPair(header.encoding.depth_bbox_min, header.encoding.depth_bbox_max, 'depth');
  }

  const sliceBlob = (name) => {
    const spec = header.blobs?.[name];
    if (!Array.isArray(spec) || spec.length !== 2) throw new Error(`Missing blob spec ${name}`);
    const [off, len] = spec;
    const absStart = dataStart + off;
    if (off < 0 || len < 0 || absStart + len > arrayBuffer.byteLength) {
      throw new Error(`Out-of-bounds blob ${name}: [${off}, ${len}]`);
    }
    return new Uint8Array(arrayBuffer, absStart, len);
  };

  return {
    header,
    colmapXyzBytes: sliceBlob('colmap_xyz'),
    colmapRgbBytes: sliceBlob('colmap_rgb'),
    depthXyzBytes: sliceBlob('depth_xyz'),
    depthRgbBytes: sliceBlob('depth_rgb'),
  };
}

function buildSceneBundle(entry, arrayBuffer) {
  const { header, colmapXyzBytes, colmapRgbBytes, depthXyzBytes, depthRgbBytes } = parseS23W(arrayBuffer);
  const { counts, encoding } = header;

  const rootGroup = new THREE.Group();
  let colmapPoints = null;
  let depthPoints = null;

  if (counts.colmap > 0) {
    colmapPoints = buildQuantizedPointCloud({
      xyzBytes: colmapXyzBytes,
      rgbBytes: colmapRgbBytes,
      count: counts.colmap,
      center: header.center,
      radius: header.radius,
      size: COLMAP_POINT_SIZE,
      bboxMin: encoding.colmap_bbox_min,
      bboxMax: encoding.colmap_bbox_max,
    });
    rootGroup.add(colmapPoints);
  }

  if (counts.depth > 0) {
    depthPoints = buildQuantizedPointCloud({
      xyzBytes: depthXyzBytes,
      rgbBytes: depthRgbBytes,
      count: counts.depth,
      center: header.center,
      radius: header.radius,
      size: DEPTH_POINT_SIZE,
      bboxMin: encoding.depth_bbox_min,
      bboxMax: encoding.depth_bbox_max,
    });
    rootGroup.add(depthPoints);
  }

  const gtObjects = buildGtWireframe(header.gt_vertices, header.gt_edges, header.center, header.radius);
  rootGroup.add(gtObjects.group);

  let predObjects = null;
  let hullObjects = null;
  let trajFrames = [];
  let totalDenoiseSteps = 100;

  if (header.trajectory) {
    const built = buildTimelineFrames(header.trajectory, header.center);
    if (built.frames.length > 0) {
      predObjects = buildPredWireframe(built.maxVerts, built.maxEdges, header.radius);
      rootGroup.add(predObjects.group);
      if (built.hasValidHull) {
        hullObjects = buildHullMesh(header.trajectory.hull, header.center);
        rootGroup.add(hullObjects.group);
      }
      trajFrames = built.frames;
      totalDenoiseSteps = built.totalDenoiseSteps;
    }
  }

  return {
    id: entry.id,
    meta: {
      center: header.center,
      radius: header.radius,
      bbox_min: header.bbox_min,
    },
    rootGroup,
    colmapPoints,
    depthPoints,
    gtObjects,
    predObjects,
    hullObjects,
    trajFrames,
    totalDenoiseSteps,
  };
}

function fetchAndCacheScene(entry) {
  if (sceneCache.has(entry.id)) {
    return Promise.resolve(sceneCache.get(entry.id));
  }
  if (inflightLoads.has(entry.id)) {
    return inflightLoads.get(entry.id);
  }

  const url = `./${entry.file.replace(/^\/+/, '')}`;
  const promise = fetch(url)
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
      return res.arrayBuffer();
    })
    .then((buf) => {
      const built = buildSceneBundle(entry, buf);
      sceneCache.set(entry.id, built);
      return built;
    })
    .finally(() => {
      inflightLoads.delete(entry.id);
    });

  inflightLoads.set(entry.id, promise);
  return promise;
}

function activateSceneBundle(bundle) {
  stopPlayback();

  if (state.activeScene) {
    contentGroup.remove(state.activeScene.rootGroup);
  }

  state.activeScene = bundle;
  contentGroup.add(bundle.rootGroup);

  const floorY = Array.isArray(bundle.meta.bbox_min)
    ? bundle.meta.bbox_min[1] - bundle.meta.center[1]
    : 0;
  rebuildGroundGrid(bundle.meta.radius, floorY);
  syncActivePointSizes();
  resetCamera();

  const traj = state.trajectory;
  traj.frames = bundle.trajFrames;
  traj.totalDenoiseSteps = bundle.totalDenoiseSteps;
  traj.currentIdx = -1;
  traj.playing = false;
  traj.playAccum = 0;
  traj.lastFrameTime = 0;

  if (traj.frames.length > 0) {
    dom.timelineSlider.min = '0';
    dom.timelineSlider.max = String(traj.frames.length - 1);
    dom.timelinePanel.hidden = false;
    startPlaybackFromStart();
  } else {
    dom.timelinePanel.hidden = true;
    syncActiveLayerVisibility();
    requestRender();
  }
}

function syncAiCardCollapsed() {
  const collapsed = state.aiPreview.collapsed;
  dom.aiCard.classList.toggle('is-collapsed', collapsed);
  dom.btnAiToggle.textContent = collapsed ? T.show : T.hide;
  dom.btnAiToggle.title = collapsed ? T.showTitle : T.hideTitle;
  dom.btnAiToggle.setAttribute('aria-expanded', String(!collapsed));
}

function selectAiImage(idx) {
  const ap = state.aiPreview;
  if (ap.images.length === 0) return;
  const wrapped = ((idx % ap.images.length) + ap.images.length) % ap.images.length;
  ap.currentIdx = wrapped;
  if (ap.lightboxOpen) {
    dom.aiLightboxImg.src = `./${ap.images[wrapped].replace(/^\/+/, '')}`;
    dom.aiLightboxTitle.textContent = `${ap.sceneLabel} · ${T.viewWord} ${wrapped + 1} / ${ap.images.length}`;
  }
}

function renderAiPreviewForScene(entry) {
  const ap = state.aiPreview;
  const imgs = Array.isArray(entry.images) ? entry.images : [];
  const sceneIdx = state.scenes.findIndex((s) => s.id === entry.id);
  ap.sceneLabel = sceneIdx >= 0 ? `${T.scenePrefix} ${sceneIdx + 1}` : T.scenePrefix;
  ap.images = imgs;
  ap.currentIdx = 0;

  if (imgs.length === 0) {
    dom.aiCard.hidden = true;
    closeAiLightbox();
    return;
  }

  dom.aiList.innerHTML = '';
  imgs.forEach((relPath, i) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'ai-item-btn';
    btn.setAttribute('role', 'listitem');
    btn.title = T.enlargeTitle;
    btn.setAttribute('aria-label', `${T.viewWord} ${i + 1} / ${imgs.length}`);
    const img = document.createElement('img');
    img.className = 'ai-item-img';
    img.src = `./${relPath.replace(/^\/+/, '')}`;
    img.alt = `${ap.sceneLabel} · ${T.viewWord} ${i + 1}`;
    btn.appendChild(img);
    btn.addEventListener('click', () => openAiLightbox(i));
    dom.aiList.appendChild(btn);
  });

  syncAiCardCollapsed();
  dom.aiCard.hidden = false;
  if (ap.lightboxOpen) selectAiImage(0);
}

function openAiLightbox(idx = 0) {
  const ap = state.aiPreview;
  if (ap.images.length === 0) return;
  ap.lightboxOpen = true;
  const multi = ap.images.length > 1;
  dom.btnLightboxPrev.hidden = !multi;
  dom.btnLightboxNext.hidden = !multi;
  dom.aiLightbox.hidden = false;
  selectAiImage(idx);
}

function closeAiLightbox() {
  if (!state.aiPreview.lightboxOpen) return;
  state.aiPreview.lightboxOpen = false;
  dom.aiLightbox.hidden = true;
}

async function selectScene(entry) {
  const token = ++activeLoadToken;
  clearError();
  state.currentSceneId = entry.id;
  updateSceneButtonSelection();
  renderAiPreviewForScene(entry);

  const isCached = sceneCache.has(entry.id);
  if (!isCached) showLoading(T.loadingScene);

  try {
    const bundle = await fetchAndCacheScene(entry);
    if (token !== activeLoadToken) return;
    activateSceneBundle(bundle);
  } catch (err) {
    if (token === activeLoadToken) showError(err);
  } finally {
    if (token === activeLoadToken) hideLoading();
  }
}

// Politely prefetch remaining scenes in background after Scene 1 renders
function prefetchRemainingScenes(excludeId) {
  const queue = state.scenes.filter((s) => s.id !== excludeId && !sceneCache.has(s.id));
  let idx = 0;
  const next = () => {
    if (idx >= queue.length) return;
    const entry = queue[idx++];
    fetchAndCacheScene(entry)
      .catch(() => { /* Background prefetch failure surfaces only if user selects scene */ })
      .finally(() => {
        if ('requestIdleCallback' in window) {
          window.requestIdleCallback(next, { timeout: 1500 });
        } else {
          setTimeout(next, 200);
        }
      });
  };
  if ('requestIdleCallback' in window) {
    window.requestIdleCallback(next, { timeout: 1500 });
  } else {
    setTimeout(next, 300);
  }
}

function renderSceneButtons(scenes) {
  dom.sceneButtons.innerHTML = '';
  scenes.forEach((entry, i) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'scene-btn';
    btn.dataset.sceneId = entry.id;
    btn.setAttribute('aria-pressed', 'false');
    btn.title = `${T.scenePrefix} ${i + 1}`;

    const thumbPath = Array.isArray(entry.images) && entry.images.length > 0 ? entry.images[0] : null;
    if (thumbPath) {
      btn.classList.add('has-thumb');
      const img = document.createElement('img');
      img.className = 'scene-thumb';
      img.src = `./${thumbPath.replace(/^\/+/, '')}`;
      img.alt = '';
      btn.appendChild(img);
    }

    const label = document.createElement('span');
    label.textContent = `${T.scenePrefix} ${i + 1}`;
    btn.appendChild(label);

    btn.addEventListener('click', () => {
      if (state.currentSceneId !== entry.id) selectScene(entry);
    });
    dom.sceneButtons.appendChild(btn);
  });
}

function bindEvents() {
  dom.btnColmap.addEventListener('click', () => setLayer('colmap', !state.layers.colmap));
  dom.btnDepth.addEventListener('click', () => setLayer('depth', !state.layers.depth));
  dom.btnGt.addEventListener('click', () => setLayer('gt', !state.layers.gt));
  dom.btnPred.addEventListener('click', () => setLayer('pred', !state.layers.pred));

  dom.btnPlay.addEventListener('click', togglePlayback);
  dom.timelineSlider.addEventListener('input', () => {
    stopPlayback();
    const idx = Number.parseInt(dom.timelineSlider.value, 10);
    if (Number.isInteger(idx)) applyTrajectoryFrame(idx);
  });

  dom.btnErrorClose.addEventListener('click', clearError);

  dom.btnAiToggle.addEventListener('click', () => {
    state.aiPreview.collapsed = !state.aiPreview.collapsed;
    syncAiCardCollapsed();
  });
  dom.btnLightboxClose.addEventListener('click', closeAiLightbox);
  dom.btnLightboxPrev.addEventListener('click', () => selectAiImage(state.aiPreview.currentIdx - 1));
  dom.btnLightboxNext.addEventListener('click', () => selectAiImage(state.aiPreview.currentIdx + 1));
  dom.aiLightbox.addEventListener('click', (e) => {
    if (e.target === dom.aiLightbox) closeAiLightbox();
  });

  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (state.aiPreview.lightboxOpen) {
      if (e.key === 'Escape') {
        e.preventDefault();
        closeAiLightbox();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        selectAiImage(state.aiPreview.currentIdx - 1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        selectAiImage(state.aiPreview.currentIdx + 1);
      }
      return;
    }
    if (e.key === ' ' && state.trajectory.frames.length > 0) {
      e.preventDefault();
      togglePlayback();
      return;
    }
    if (e.target?.tagName === 'INPUT') return;
    if (e.key === 'ArrowLeft' && state.trajectory.frames.length > 0) {
      e.preventDefault();
      stopPlayback();
      applyTrajectoryFrame(state.trajectory.currentIdx - 1);
    } else if (e.key === 'ArrowRight' && state.trajectory.frames.length > 0) {
      e.preventDefault();
      stopPlayback();
      applyTrajectoryFrame(state.trajectory.currentIdx + 1);
    } else if (e.key === 'r' || e.key === 'R') {
      resetCamera();
    }
  });

  const dismissOrbitHint = () => {
    if (dom.orbitHint && !dom.orbitHint.classList.contains('is-hidden')) {
      dom.orbitHint.classList.add('is-hidden');
    }
  };

  window.addEventListener('resize', () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const dpr = getDpr();
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h);
    syncActivePointSizes();
    requestRender();
  });

  controls.addEventListener('start', () => {
    dismissOrbitHint();
    if (!controls.enableZoom) controls.enableZoom = true;
    isOrbitDragging = true;
    requestRender();
  });
  controls.addEventListener('change', requestRender);
  controls.addEventListener('end', () => {
    isOrbitDragging = false;
    requestRender();
  });
  renderer.domElement.addEventListener('wheel', dismissOrbitHint, { passive: true, once: true });

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && state.trajectory.playing) {
      state.trajectory.lastFrameTime = 0;
      requestRender();
    }
  });

  window.addEventListener('message', (e) => {
    const msg = e.data;
    if (msg && msg.type === 'viewer-visible' && !msg.visible && state.trajectory.playing) {
      stopPlayback();
    }
  });
}

// Render-on-demand loop (0% idle CPU/GPU when not orbiting, damping, or playing)
let rafId = null;
let isRendering = false;
let isOrbitDragging = false;

function requestRender() {
  if (rafId !== null || isRendering) return;
  rafId = requestAnimationFrame(renderFrame);
}

function renderFrame(now) {
  rafId = null;
  isRendering = true;
  let needNextFrame = false;

  try {
    const traj = state.trajectory;
    if (traj.playing && traj.frames.length > 0 && !document.hidden) {
      if (traj.lastFrameTime === 0) {
        traj.lastFrameTime = now;
      } else {
        const dt = Math.min(Math.max((now - traj.lastFrameTime) / 1000, 0), 0.25);
        traj.lastFrameTime = now;
        traj.playAccum += dt * PLAYBACK_FPS;
        const steps = Math.floor(traj.playAccum);
        if (steps > 0) {
          traj.playAccum -= steps;
          const nextIdx = Math.min(traj.currentIdx + steps, traj.frames.length - 1);
          if (nextIdx !== traj.currentIdx) applyTrajectoryFrame(nextIdx);
          if (nextIdx >= traj.frames.length - 1) stopPlayback();
        }
      }
      if (traj.playing) needNextFrame = true;
    }

    const moved = controls.update();
    renderer.render(scene, camera);
    if (moved || isOrbitDragging) needNextFrame = true;
  } finally {
    isRendering = false;
  }

  if (needNextFrame) {
    requestRender();
  }
}

async function init() {
  applyStaticTranslations();
  bindEvents();
  rebuildGroundGrid(10, 0);
  resetCamera();
  requestRender();

  try {
    const res = await fetch('./scenes/manifest.json');
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ./scenes/manifest.json`);
    const manifest = await res.json();
    if (!manifest || !Array.isArray(manifest.scenes) || manifest.scenes.length === 0) {
      throw new Error('No scenes found in scenes/manifest.json');
    }
    state.scenes = manifest.scenes;
    renderSceneButtons(state.scenes);
    const requested = new URLSearchParams(window.location.search).get('scene');
    const initial = (requested && state.scenes.find((s) => s.id === requested)) || state.scenes[0];
    await selectScene(initial);
    prefetchRemainingScenes(initial.id);
  } catch (err) {
    showError(err);
  }
}

init();
