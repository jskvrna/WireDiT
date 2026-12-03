import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const DURATION = 30.0;
const ORBIT_DEG_PER_SEC = 18.0;

const PALETTE = {
  bg: 0xf7f8fa,
  gridMajor: 0xcbd5e1,
  gridMinor: 0xe2e8f0,
  anchorS1: 0x2563eb,
  anchorS1Emissive: 0x1d4ed8,
  anchorS2: 0x4f46e5,
  anchorS2Emissive: 0x3730a3,
  initSlot: 0xf59e0b,
  initSlotEmissive: 0xd97706,
  initSeeded: 0x22c55e,
  predEdge: 0x16a34a,
  predVertex: 0x22c55e,
  hullFill: 0x16a34a,
  hullEdge: 0x15803d,
};

const URL_PARAMS = new URLSearchParams(window.location.search);
const LANG = URL_PARAMS.get('lang') === 'cs' ? 'cs' : 'en';
const IS_TOUCH = window.matchMedia?.('(pointer: coarse)').matches ?? false;
const IS_EMBEDDED = (() => {
  try { return window.self !== window.top; } catch { return true; }
})();

const I18N = {
  en: {
    pageTitle: 'WireDiT — Interactive Pipeline Walkthrough',
    orbitHint: 'Drag to rotate · Scroll to zoom',
    orbitHintTouch: 'Drag to rotate · Pinch to zoom',
    loading: 'Loading 3D walkthrough…',
    resetCam: 'Auto-orbit',
    stepFmt: (s, n) => `Step ${s} / ${n}`,
    finalFmt: (v, e) => `${v} vertices · ${e} edges`,
    legAnchors: '1,024 Anchors',
    legInitSlots: '64 Init Slots',
    legS1Seeded: 'Stage-1 Seeded',
    legPadded: 'Padded Slots',
    legHull: 'Hull Crop (+0.5 m)',
    legWire: 'Wireframe',
    phases: [
      {
        id: 'full', start: 0.0, end: 3.3, pageStep: 0, segColor: '#2563eb',
        badge: 'INPUT', badgeBg: '#e2e8f0', badgeFg: '#1e293b',
        title: 'Full Observed 3D Scene',
        subtitle: 'COLMAP sparse geometry + unprojected depth (downsampled for web)',
      },
      {
        id: 's1_sub', start: 3.3, end: 6.3, pageStep: 1, segColor: '#2563eb',
        badge: 'STAGE 1 · 1/4', badgeBg: '#dbeafe', badgeFg: '#1d4ed8',
        title: 'Priority Point Subsampling',
        subtitle: 'Subsample 8,192 points covering the house and roof',
      },
      {
        id: 's1_enc', start: 6.3, end: 9.3, pageStep: 2, segColor: '#2563eb',
        badge: 'STAGE 1 · 2/4', badgeBg: '#dbeafe', badgeFg: '#1d4ed8',
        title: 'Encode Scene → 1,024 Spatial Anchors',
        subtitle: 'Priority FPS picks 1,024 anchor tokens attending to all 8,192 points',
      },
      {
        id: 's1_init', start: 9.3, end: 11.7, pageStep: 3, segColor: '#2563eb',
        badge: 'STAGE 1 · 3/4', badgeBg: '#fef3c7', badgeFg: '#b45309',
        title: 'Initialize 64 Candidate Vertex Slots',
        subtitle: 'Initial vertex slots sampled near roof-priority scene points',
      },
      {
        id: 's1_denoise', start: 11.7, end: 16.8, pageStep: 3, segColor: '#2563eb',
        badge: 'STAGE 1 · 4/4', badgeBg: '#dcfce7', badgeFg: '#15803d',
        title: 'Stage 1 Coarse Wireframe Denoising',
        subtitle: '50-step flow matching moves corners and connects roof edges',
      },
      {
        id: 'hull', start: 16.8, end: 20.1, pageStep: 4, segColor: '#059669',
        badge: 'HULL CROP', badgeBg: '#d1fae5', badgeFg: '#047857',
        title: 'Convex Hull Crop & Dense Resampling',
        subtitle: 'Inflated Stage-1 hull (+0.5 m) crops 16,384 denser roof points',
      },
      {
        id: 's2_enc', start: 20.1, end: 22.8, pageStep: 4, segColor: '#16a34a',
        badge: 'STAGE 2 · 1/2', badgeBg: '#e0e7ff', badgeFg: '#3730a3',
        title: 'Re-Encode Cropped Roof → 1,024 Anchors',
        subtitle: 'All 1,024 encoder anchors now focus densely on the roof',
      },
      {
        id: 's2_denoise', start: 22.8, end: 27.6, pageStep: 5, segColor: '#16a34a',
        badge: 'STAGE 2 · 2/2', badgeBg: '#dcfce7', badgeFg: '#15803d',
        title: 'Stage 2 Wireframe Refinement',
        subtitle: 'Seeded from Stage 1 corners · 50-step high-resolution refinement',
      },
      {
        id: 'final', start: 27.6, end: 30.0, pageStep: 5, segColor: '#16a34a',
        badge: 'FINAL', badgeBg: '#16a34a', badgeFg: '#ffffff',
        title: 'Final Metric 3D Roof Wireframe',
        subtitle: '16-seed medoid wireframe aligned to the real house',
      },
    ],
  },
  cs: {
    pageTitle: 'WireDiT — Interaktivní průvodce rekonstrukcí',
    orbitHint: 'Tažením otáčejte · Kolečkem přibližujte',
    orbitHintTouch: 'Tažením otáčejte · Dvěma prsty přibližujte',
    loading: 'Načítám 3D průvodce…',
    resetCam: 'Auto-otáčení',
    stepFmt: (s, n) => `Krok ${s} / ${n}`,
    finalFmt: (v, e) => `${v} vrcholů · ${e} hran`,
    legAnchors: '1 024 kotev',
    legInitSlots: '64 počátečních slotů',
    legS1Seeded: 'Z fáze 1',
    legPadded: 'Doplněné sloty',
    legHull: 'Ořez obálkou (+0,5 m)',
    legWire: 'Drátový model',
    phases: [
      {
        id: 'full', start: 0.0, end: 3.3, pageStep: 0, segColor: '#2563eb',
        badge: 'VSTUP', badgeBg: '#e2e8f0', badgeFg: '#1e293b',
        title: 'Celá pozorovaná 3D scéna',
        subtitle: 'Řídké body COLMAP + hloubkové mapy (zjednodušeno pro web)',
      },
      {
        id: 's1_sub', start: 3.3, end: 6.3, pageStep: 1, segColor: '#2563eb',
        badge: 'FÁZE 1 · 1/4', badgeBg: '#dbeafe', badgeFg: '#1d4ed8',
        title: 'Prioritní podvzorkování scény',
        subtitle: 'Výběr 8 192 bodů pokrývajících dům a střechu',
      },
      {
        id: 's1_enc', start: 6.3, end: 9.3, pageStep: 2, segColor: '#2563eb',
        badge: 'FÁZE 1 · 2/4', badgeBg: '#dbeafe', badgeFg: '#1d4ed8',
        title: 'Kódování scény → 1 024 prostorových kotev',
        subtitle: 'Prioritní FPS vybere 1 024 kotev agregujících všech 8 192 bodů',
      },
      {
        id: 's1_init', start: 9.3, end: 11.7, pageStep: 3, segColor: '#2563eb',
        badge: 'FÁZE 1 · 3/4', badgeBg: '#fef3c7', badgeFg: '#b45309',
        title: 'Inicializace 64 kandidátních vrcholů',
        subtitle: 'Počáteční pozice slotů vzorkované u střešních bodů scény',
      },
      {
        id: 's1_denoise', start: 11.7, end: 16.8, pageStep: 3, segColor: '#2563eb',
        badge: 'FÁZE 1 · 4/4', badgeBg: '#dcfce7', badgeFg: '#15803d',
        title: 'Hrubý odhad drátového modelu (Fáze 1)',
        subtitle: '50 kroků difuzního toku posouvá rohy a propojuje hrany střechy',
      },
      {
        id: 'hull', start: 16.8, end: 20.1, pageStep: 4, segColor: '#059669',
        badge: 'OŘEZ OBÁLKOU', badgeBg: '#d1fae5', badgeFg: '#047857',
        title: 'Ořez konvexní obálkou a hustší výběr',
        subtitle: 'Rozšířená obálka (+0,5 m) vybere 16 384 hustších bodů střechy',
      },
      {
        id: 's2_enc', start: 20.1, end: 22.8, pageStep: 4, segColor: '#16a34a',
        badge: 'FÁZE 2 · 1/2', badgeBg: '#e0e7ff', badgeFg: '#3730a3',
        title: 'Překódování ořezu střechy → 1 024 kotev',
        subtitle: 'Všech 1 024 kotev enkodéru se nyní soustředí přímo na střechu',
      },
      {
        id: 's2_denoise', start: 22.8, end: 27.6, pageStep: 5, segColor: '#16a34a',
        badge: 'FÁZE 2 · 2/2', badgeBg: '#dcfce7', badgeFg: '#15803d',
        title: 'Zpřesnění drátového modelu (Fáze 2)',
        subtitle: 'Inicializováno z rohů fáze 1 · 50 kroků jemného doladění',
      },
      {
        id: 'final', start: 27.6, end: 30.0, pageStep: 5, segColor: '#16a34a',
        badge: 'VÝSLEDEK', badgeBg: '#16a34a', badgeFg: '#ffffff',
        title: 'Finální metrický 3D drátový model střechy',
        subtitle: 'Medoidní predikce ze 16 běhů zarovnaná na skutečný dům',
      },
    ],
  },
};

const T = I18N[LANG];
const PHASES = T.phases;

const UP_Y = new THREE.Vector3(0, 1, 0);
const _mat = new THREE.Matrix4();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _mid = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _posA = new THREE.Vector3();
const _posB = new THREE.Vector3();
const _zeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
const _textDecoder = new TextDecoder('utf-8');

const dom = {
  viewport: document.getElementById('viewport'),
  stageBadge: document.getElementById('stage-badge'),
  stageTitle: document.getElementById('stage-title'),
  stageMetric: document.getElementById('stage-metric'),
  stageSub: document.getElementById('stage-sub'),
  orbitHint: document.getElementById('orbit-hint'),
  loadingPill: document.getElementById('loading-pill'),
  errorBanner: document.getElementById('error-banner'),
  errorText: document.getElementById('error-text'),
  legendRow: document.getElementById('legend-row'),
  legendItems: document.getElementById('legend-items'),
  btnResetCam: document.getElementById('btn-reset-cam'),
  btnPlay: document.getElementById('btn-play'),
  iconPlay: document.getElementById('icon-play'),
  iconPause: document.getElementById('icon-pause'),
  btnPrev: document.getElementById('btn-prev'),
  btnNext: document.getElementById('btn-next'),
  segTrack: document.getElementById('seg-track'),
  timeText: document.getElementById('time-text'),
};

const state = {
  ready: false,
  t: 0.0,
  playing: false,
  userPaused: false,
  inView: !IS_EMBEDDED,
  userCameraOverride: false,
  orbitPhaseOffset: 0,
  lastTickMs: 0,
  lastPhaseIdx: -1,
  lastPageStep: -1,
  lastLegendKey: '',
  lastTimeStr: '',
  lastPredFrame: null,
  lastPredScaleKey: -1,
  segFracCache: [],
  center: [0, 0, 0],
  houseRadius: 10,
  metrics: null,
  startCamera: {
    target: new THREE.Vector3(0, 1.5, 0),
    dist: 24,
    azim: 0.72,
    elev: 0.44,
  },
  segFills: [],
  segItems: [],
};

// Static i18n
document.documentElement.lang = LANG;
document.title = T.pageTitle;
if (IS_EMBEDDED) document.body.classList.add('is-embedded');
for (const el of document.querySelectorAll('[data-i18n]')) {
  const key = el.getAttribute('data-i18n');
  if (key === 'orbitHint') el.textContent = IS_TOUCH ? T.orbitHintTouch : T.orbitHint;
  else if (key && Object.prototype.hasOwnProperty.call(T, key)) el.textContent = T[key];
}

// Three.js setup (Y-up, render-on-demand)
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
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
controls.enableZoom = !IS_EMBEDDED || IS_TOUCH;

scene.add(new THREE.AmbientLight(0xffffff, 0.62));
const hemi = new THREE.HemisphereLight(0xffffff, 0x475569, 0.55);
hemi.position.set(0, 1, 0);
scene.add(hemi);
const dirLight = new THREE.DirectionalLight(0xffffff, 0.72);
dirLight.position.set(16, 26, 14);
scene.add(dirLight);

const contentGroup = new THREE.Group();
scene.add(contentGroup);
const helpersGroup = new THREE.Group();
scene.add(helpersGroup);

let fullColmap = null;
let fullDepth = null;
let s1Cloud = null;
let s2Cloud = null;
let s1Anchors = null;
let s2Anchors = null;
let s1InitVerts = null;
let s2InitVerts = null;
let predObj = null;
let hullObj = null;
let s1Frames = [];
let s2Frames = [];
let finalFrame = null;

let rafId = null;
let isTicking = false;
let renderNeeded = false;

function requestRender() {
  renderNeeded = true;
  if (rafId === null && !isTicking) {
    rafId = requestAnimationFrame(tick);
  }
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(x, e0, e1) {
  if (e1 <= e0) return x >= e1 ? 1 : 0;
  const u = clamp((x - e0) / (e1 - e0), 0, 1);
  return u * u * (3 - 2 * u);
}

function lerp(a, b, u) {
  return a + (b - a) * u;
}

function getDpr() {
  return Math.min(window.devicePixelRatio || 1, 1.5);
}

function createQuantizedPointsMaterial({ size, origin, span }) {
  const material = new THREE.PointsMaterial({
    size,
    sizeAttenuation: false,
    vertexColors: true,
    color: 0xffffff,
  });

  const uOrigin = new THREE.Vector3(origin[0], origin[1], origin[2]);
  const uSpan = new THREE.Vector3(span[0], span[1], span[2]);
  const uKeep = { value: 1.0 };
  material.userData.uKeep = uKeep;

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uOrigin = { value: uOrigin };
    shader.uniforms.uSpan = { value: uSpan };
    shader.uniforms.uKeep = uKeep;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uOrigin;
        uniform vec3 uSpan;
        uniform float uKeep;
        varying float vDiscarded;`,
      )
      .replace(
        '#include <begin_vertex>',
        'vec3 transformed = uOrigin + position * uSpan;',
      )
      .replace(
        '#include <fog_vertex>',
        `#include <fog_vertex>
        float culled = 0.0;
        if ( uKeep < 0.999 && fract( sin( dot( transformed, vec3( 12.9898, 78.233, 37.719 ) ) ) * 43758.5453 ) > uKeep ) culled = 1.0;
        vDiscarded = culled;
        if ( culled > 0.5 ) {
          gl_Position = vec4( 2.0, 2.0, 2.0, 1.0 );
          gl_PointSize = 0.0;
        }`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vDiscarded;`,
      )
      .replace(
        '#include <color_fragment>',
        `if ( vDiscarded > 0.5 ) discard;
        vec2 pCoord = gl_PointCoord * 2.0 - 1.0;
        float r2 = dot( pCoord, pCoord );
        if ( r2 > 1.0 ) discard;
        float sphereZ = sqrt( 1.0 - r2 );
        vec3 sphereN = vec3( pCoord.x, -pCoord.y, sphereZ );
        float sphereShade = 0.68 + 0.32 * max( dot( sphereN, normalize( vec3( 0.35, 0.45, 0.82 ) ) ), 0.0 );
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
  material.customProgramCacheKey = () => 'srgb-sphere-u16-points-keep-v1';
  return material;
}

function unpackByteSplitUint16(bytes, count) {
  if (bytes.byteLength !== count * 6) {
    throw new Error(`Byte-split uint16 size mismatch: got ${bytes.byteLength}B, expected ${count * 6}B`);
  }
  const out = new Uint16Array(count * 3);
  const yHi = count;
  const zHi = count * 2;
  const xLo = count * 3;
  const yLo = count * 4;
  const zLo = count * 5;
  for (let i = 0; i < count; i += 1) {
    const i3 = i * 3;
    out[i3] = (bytes[i] << 8) | bytes[xLo + i];
    out[i3 + 1] = (bytes[yHi + i] << 8) | bytes[yLo + i];
    out[i3 + 2] = (bytes[zHi + i] << 8) | bytes[zLo + i];
  }
  return out;
}

function buildQuantizedPointCloud({ xyzBytes, rgbBytes, count, center, size, bboxMin, bboxMax }) {
  const u16Xyz = unpackByteSplitUint16(xyzBytes, count);
  const rgb = new Uint8Array(rgbBytes);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(u16Xyz, 3, true));
  geom.setAttribute('color', new THREE.BufferAttribute(rgb, 3, true));

  const origin = [bboxMin[0] - center[0], bboxMin[1] - center[1], bboxMin[2] - center[2]];
  const span = [bboxMax[0] - bboxMin[0], bboxMax[1] - bboxMin[1], bboxMax[2] - bboxMin[2]];
  const pts = new THREE.Points(geom, createQuantizedPointsMaterial({ size, origin, span }));
  pts.frustumCulled = false;
  return pts;
}

function parseS23W(buf) {
  const view = new DataView(buf);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== 'S23W') throw new Error(`Expected S23W, got ${magic}`);
  const headerLen = view.getUint32(4, true);
  const dataStart = 8 + headerLen;
  const header = JSON.parse(_textDecoder.decode(new Uint8Array(buf, 8, headerLen)));
  const slice = (name) => {
    const [off, len] = header.blobs[name];
    return new Uint8Array(buf, dataStart + off, len);
  };
  return {
    header,
    colXyz: slice('colmap_xyz'),
    colRgb: slice('colmap_rgb'),
    depXyz: slice('depth_xyz'),
    depRgb: slice('depth_rgb'),
  };
}

function parseS23P(buf) {
  const view = new DataView(buf);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== 'S23P') throw new Error(`Expected S23P, got ${magic}`);
  const headerLen = view.getUint32(4, true);
  const header = JSON.parse(_textDecoder.decode(new Uint8Array(buf, 8, headerLen)));
  let off = 8 + headerLen;
  const n1 = header.stage1.cloud.count;
  const s1Xyz = new Uint8Array(buf, off, n1 * 6);
  off += n1 * 6;
  const s1Rgb = new Uint8Array(buf, off, n1 * 3);
  off += n1 * 3;
  const n2 = header.stage2.cloud.count;
  const s2Xyz = new Uint8Array(buf, off, n2 * 6);
  off += n2 * 6;
  const s2Rgb = new Uint8Array(buf, off, n2 * 3);
  return { header, s1Xyz, s1Rgb, s2Xyz, s2Rgb };
}

function centerArray(rawVerts, center) {
  const [cx, cy, cz] = center;
  const out = new Float32Array(rawVerts.length * 3);
  for (let i = 0; i < rawVerts.length; i += 1) {
    const v = rawVerts[i];
    out[i * 3] = v[0] - cx;
    out[i * 3 + 1] = v[1] - cy;
    out[i * 3 + 2] = v[2] - cz;
  }
  return out;
}

function packEdges(rawEdges) {
  const out = new Uint32Array(rawEdges.length * 2);
  for (let i = 0; i < rawEdges.length; i += 1) {
    out[i * 2] = rawEdges[i][0];
    out[i * 2 + 1] = rawEdges[i][1];
  }
  return out;
}

// Ultra-fast perspective-correct 3D sphere billboards (1 vertex per sphere, 0 per-frame matrix uploads)
function buildSpherePoints(rawVerts, center, colorHex, perSlotColors = null) {
  const positions = centerArray(rawVerts, center);
  const count = rawVerts.length;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  if (perSlotColors) {
    const colors = new Float32Array(count * 3);
    const c = new THREE.Color();
    for (let i = 0; i < count; i += 1) {
      c.setHex(perSlotColors[i]);
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }

  const mat = new THREE.PointsMaterial({
    size: 0.25,
    sizeAttenuation: true,
    color: perSlotColors ? 0xffffff : colorHex,
    vertexColors: Boolean(perSlotColors),
    transparent: true,
    opacity: 1.0,
  });
  mat.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `vec2 pCoord = gl_PointCoord * 2.0 - 1.0;
      float r2 = dot( pCoord, pCoord );
      if ( r2 > 1.0 ) discard;
      float sphereZ = sqrt( 1.0 - r2 );
      vec3 sphereN = vec3( pCoord.x, -pCoord.y, sphereZ );
      float diff = max( dot( sphereN, normalize( vec3( 0.35, 0.50, 0.80 ) ) ), 0.0 );
      float spec = pow( max( dot( sphereN, normalize( vec3( 0.25, 0.45, 0.85 ) ) ), 0.0 ), 18.0 );
      #if defined( USE_COLOR )
        diffuseColor.rgb *= vColor;
      #endif
      diffuseColor.rgb = diffuseColor.rgb * ( 0.58 + 0.48 * diff ) + vec3( 0.22 * spec );`,
    );
  };
  mat.customProgramCacheKey = () => 'shaded-sphere-billboard-v1';

  const mesh = new THREE.Points(geom, mat);
  mesh.frustumCulled = false;
  mesh.visible = false;
  return { mesh };
}

function updateSpherePoints(obj, radius, opacity) {
  if (!obj) return;
  if (radius <= 1e-4 || opacity <= 0.01) {
    obj.mesh.visible = false;
    return;
  }
  obj.mesh.visible = true;
  // Matches SphereGeometry(radius) screen diameter at fov=45°: 2 / tan(22.5°) ≈ 4.83
  obj.mesh.material.size = radius * 4.8;
  obj.mesh.material.opacity = clamp(opacity, 0, 1);
  obj.mesh.material.depthWrite = opacity > 0.75;
}

function buildHullMeshObj(hullData, center) {
  const pos = centerArray(hullData.verts, center);
  const idx = new Uint32Array(hullData.faces.length * 3);
  for (let i = 0; i < hullData.faces.length; i += 1) {
    idx[i * 3] = hullData.faces[i][0];
    idx[i * 3 + 1] = hullData.faces[i][1];
    idx[i * 3 + 2] = hullData.faces[i][2];
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geom.setIndex(new THREE.BufferAttribute(idx, 1));
  geom.computeVertexNormals();

  const fillMat = new THREE.MeshStandardMaterial({
    color: PALETTE.hullFill,
    transparent: true,
    opacity: 0.16,
    roughness: 0.55,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const fillMesh = new THREE.Mesh(geom, fillMat);

  const edgeGeom = new THREE.EdgesGeometry(geom, 1);
  const edgeMat = new THREE.LineBasicMaterial({
    color: PALETTE.hullEdge,
    transparent: true,
    opacity: 0.85,
  });
  const edgeLines = new THREE.LineSegments(edgeGeom, edgeMat);

  const group = new THREE.Group();
  group.add(fillMesh, edgeLines);
  group.visible = false;
  return { group, fillMesh, edgeLines };
}

function buildWireframePool(maxVerts, maxEdges) {
  const group = new THREE.Group();
  const vertexMesh = new THREE.InstancedMesh(
    new THREE.SphereGeometry(1, 14, 12),
    new THREE.MeshStandardMaterial({ color: PALETTE.predVertex, roughness: 0.35, metalness: 0.1 }),
    Math.max(1, maxVerts),
  );
  vertexMesh.frustumCulled = false;

  const edgeMesh = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(1, 1, 1, 10, 1, false),
    new THREE.MeshStandardMaterial({ color: PALETTE.predEdge, roughness: 0.4, metalness: 0.08 }),
    Math.max(1, maxEdges),
  );
  edgeMesh.frustumCulled = false;

  group.add(edgeMesh, vertexMesh);
  return { group, vertexMesh, edgeMesh };
}

function applyWireframeFrame(obj, frame, thicknessScale) {
  if (!obj || !frame || thicknessScale <= 0.01) {
    if (obj) obj.group.visible = false;
    state.lastPredFrame = null;
    state.lastPredScaleKey = -1;
    return;
  }
  const scaleKey = Math.round(thicknessScale * 100);
  if (frame === state.lastPredFrame && scaleKey === state.lastPredScaleKey) {
    obj.group.visible = true;
    return;
  }
  state.lastPredFrame = frame;
  state.lastPredScaleKey = scaleKey;
  const nV = Math.floor(frame.verts.length / 3);
  const nE = Math.floor(frame.edges.length / 2);
  if (nV === 0) {
    obj.group.visible = false;
    return;
  }
  obj.group.visible = true;

  const base = Math.max(state.houseRadius, 1.0);
  const vRad = clamp(base * 0.0085, 0.06, 0.18) * thicknessScale;
  const eRad = vRad * 0.56;

  obj.vertexMesh.count = nV;
  _quat.identity();
  _scale.set(vRad, vRad, vRad);
  for (let i = 0; i < nV; i += 1) {
    const i3 = i * 3;
    _posA.set(frame.verts[i3], frame.verts[i3 + 1], frame.verts[i3 + 2]);
    _mat.compose(_posA, _quat, _scale);
    obj.vertexMesh.setMatrixAt(i, _mat);
  }
  obj.vertexMesh.instanceMatrix.needsUpdate = true;

  obj.edgeMesh.count = nE;
  for (let i = 0; i < nE; i += 1) {
    const a = frame.edges[i * 2] * 3;
    const b = frame.edges[i * 2 + 1] * 3;
    _posA.set(frame.verts[a], frame.verts[a + 1], frame.verts[a + 2]);
    _posB.set(frame.verts[b], frame.verts[b + 1], frame.verts[b + 2]);
    _dir.subVectors(_posB, _posA);
    const len = _dir.length();
    if (len < 1e-5) {
      obj.edgeMesh.setMatrixAt(i, _zeroMat);
    } else {
      _mid.addVectors(_posA, _posB).multiplyScalar(0.5);
      _dir.divideScalar(len);
      _quat.setFromUnitVectors(UP_Y, _dir);
      _scale.set(eRad, len, eRad);
      _mat.compose(_mid, _quat, _scale);
      obj.edgeMesh.setMatrixAt(i, _mat);
    }
  }
  obj.edgeMesh.instanceMatrix.needsUpdate = true;
}

function setCloudKeep(cloud, keep) {
  if (!cloud) return;
  const k = clamp(keep, 0, 1);
  cloud.visible = k > 0.004;
  cloud.material.userData.uKeep.value = k;
}

function syncPointSizes() {
  const dpr = getDpr();
  const minDim = Math.min(window.innerWidth, window.innerHeight);
  const vScale = clamp(minDim / 720, 0.45, 1.15);
  if (fullColmap) fullColmap.material.size = 4.0 * dpr * vScale;
  if (fullDepth) fullDepth.material.size = 2.6 * dpr * vScale;
  if (s1Cloud) s1Cloud.material.size = 4.5 * dpr * vScale;
  if (s2Cloud) s2Cloud.material.size = 4.1 * dpr * vScale;
}

function computeDefaultStartCamera() {
  const verts = finalFrame.verts;
  const box = new THREE.Box3();
  for (let i = 0; i < verts.length; i += 3) {
    box.expandByPoint(_posA.set(verts[i], verts[i + 1], verts[i + 2]));
  }
  const target = box.getCenter(new THREE.Vector3());
  target.y -= 1.0;
  const size = box.getSize(new THREE.Vector3());
  const radius = Math.max(size.length() * 0.5, 4.0);
  state.houseRadius = radius;

  const fovRad = THREE.MathUtils.degToRad(camera.fov);
  const dist = (radius / Math.sin(fovRad * 0.5)) * 1.02;
  state.startCamera = {
    target,
    dist,
    azim: 0.72,
    elev: 0.44,
  };
}

function applyCameraForTime(t) {
  const sc = state.startCamera;
  const azim = sc.azim + state.orbitPhaseOffset + THREE.MathUtils.degToRad(ORBIT_DEG_PER_SEC) * t;
  const focusEnv = smoothstep(t, 16.8, 19.2) * (1 - smoothstep(t, 27.3, 29.7));
  const dist = sc.dist * (1 - 0.18 * focusEnv);
  const elev = sc.elev + THREE.MathUtils.degToRad(7.0) * focusEnv;

  controls.target.set(sc.target.x, sc.target.y + 0.85 * focusEnv, sc.target.z);
  camera.position.set(
    controls.target.x + dist * Math.cos(elev) * Math.cos(azim),
    controls.target.y + dist * Math.sin(elev),
    controls.target.z + dist * Math.cos(elev) * Math.sin(azim),
  );
  camera.lookAt(controls.target);
}

function getPhaseIndex(t) {
  for (let i = PHASES.length - 1; i >= 0; i -= 1) {
    if (t >= PHASES[i].start) return i;
  }
  return 0;
}

function buildSegmentedBar() {
  dom.segTrack.innerHTML = '';
  state.segFills = [];
  state.segItems = [];

  for (let i = 0; i < PHASES.length; i += 1) {
    const p = PHASES[i];
    const item = document.createElement('div');
    item.className = 'seg-item';
    item.style.flex = String(p.end - p.start);
    item.title = `${i + 1}. ${p.title}`;

    const fill = document.createElement('div');
    fill.className = 'seg-fill';
    fill.style.background = p.segColor;

    item.appendChild(fill);
    dom.segTrack.appendChild(item);
    state.segItems.push(item);
    state.segFills.push(fill);
  }
}

function updateLegendUi(legend) {
  const key = legend.map((l) => l.label).join('|') + (state.userCameraOverride ? '|reset' : '');
  if (key === state.lastLegendKey) return;
  state.lastLegendKey = key;

  dom.btnResetCam.hidden = !state.userCameraOverride;
  dom.legendRow.hidden = legend.length === 0 && !state.userCameraOverride;

  dom.legendItems.innerHTML = '';
  for (const item of legend) {
    const span = document.createElement('span');
    span.className = 'legend-item';
    const icon = document.createElement('span');
    if (item.kind === 'dot') {
      icon.className = 'leg-dot';
      icon.style.background = item.color;
    } else if (item.kind === 'line') {
      icon.className = 'leg-line';
      icon.style.background = item.color;
    } else {
      icon.className = 'leg-box';
    }
    span.append(icon, document.createTextNode(item.label));
    dom.legendItems.appendChild(span);
  }
}

function updatePlayUi() {
  dom.iconPlay.toggleAttribute('hidden', state.playing);
  dom.iconPause.toggleAttribute('hidden', !state.playing);
  dom.btnPlay.setAttribute('aria-pressed', String(state.playing));
}

function setPlaying(playing, fromUser = false) {
  state.playing = playing;
  if (fromUser) state.userPaused = !playing;
  state.lastTickMs = performance.now();
  updatePlayUi();
  if (playing) requestRender();
}

function dismissOrbitHint() {
  dom.orbitHint.classList.add('is-hidden');
}

function applyWalkthroughTime(t) {
  if (!state.ready) return;
  const tc = clamp(t, 0, DURATION);
  state.t = tc;

  if (!state.userCameraOverride) {
    applyCameraForTime(tc);
  }

  // Smooth visibility envelopes across the 30.0s choreography
  const fullOut = 1 - smoothstep(tc, 3.3, 4.1);
  const fullBack = smoothstep(tc, 27.6, 28.5) * 0.85;
  const fullKeep = Math.max(fullOut, fullBack);

  let s1Keep = smoothstep(tc, 3.3, 4.1) * (1 - smoothstep(tc, 17.3, 18.2));
  if (tc >= 6.3 && tc < 17.3) {
    const dimEnc = smoothstep(tc, 6.3, 6.9) * (1 - smoothstep(tc, 11.7, 12.4));
    const denoiseCtx = smoothstep(tc, 11.7, 12.4);
    s1Keep *= lerp(1.0, 0.24, dimEnc) * lerp(1.0, 0.42, denoiseCtx);
  }

  const s1AncIn = smoothstep(tc, 6.3, 6.9);
  const s1AncDim = smoothstep(tc, 9.3, 9.9);
  const s1AncOut = 1 - smoothstep(tc, 11.7, 12.3);
  const s1AncScale = s1AncIn * lerp(1.0, 0.55, s1AncDim) * s1AncOut;
  const s1AncOpacity = s1AncIn * lerp(0.95, 0.32, s1AncDim) * s1AncOut;

  const s1InitEnv = smoothstep(tc, 9.3, 9.85) * (1 - smoothstep(tc, 11.7, 12.35));

  let hullAlpha = smoothstep(tc, 16.8, 17.5) * (1 - smoothstep(tc, 27.3, 28.1));
  if (tc >= 20.1) {
    hullAlpha *= lerp(1.0, 0.45, smoothstep(tc, 20.1, 20.8)) * lerp(1.0, 0.35, smoothstep(tc, 23.4, 24.4));
  }

  let s2Keep = smoothstep(tc, 17.4, 18.3) * (1 - smoothstep(tc, 27.6, 28.4));
  if (tc >= 20.1 && tc < 27.6) {
    const dimEnc2 = smoothstep(tc, 20.1, 20.7) * (1 - smoothstep(tc, 22.8, 23.5));
    const refCtx = smoothstep(tc, 22.8, 23.5);
    s2Keep *= lerp(1.0, 0.24, dimEnc2) * lerp(1.0, 0.55, refCtx);
  }

  const s2AncEnv = smoothstep(tc, 20.1, 20.7) * (1 - smoothstep(tc, 22.8, 23.45));
  const s2InitEnv = smoothstep(tc, 22.75, 23.15) * (1 - smoothstep(tc, 23.5, 24.05));

  let activeFrame = null;
  let predScale = 0.0;
  let metricText = '';

  if (tc >= 11.7 && tc < 20.7) {
    const u = clamp((tc - 11.7) / (16.2 - 11.7), 0, 1);
    const stepIdx = Math.min(s1Frames.length - 1, Math.floor(u * (s1Frames.length - 1) + 0.0001));
    activeFrame = s1Frames[stepIdx];
    predScale = 1.6 * smoothstep(tc, 11.7, 12.15) * (1 - smoothstep(tc, 20.1, 20.65));
    if (tc < 16.8) metricText = T.stepFmt(stepIdx, s1Frames.length - 1);
  } else if (tc >= 23.1 && tc < 27.6) {
    const u = clamp((tc - 23.25) / (27.1 - 23.25), 0, 1);
    const stepIdx = Math.min(s2Frames.length - 1, Math.floor(u * (s2Frames.length - 1) + 0.0001));
    activeFrame = u >= 0.999 ? finalFrame : s2Frames[stepIdx];
    predScale = 1.6 * smoothstep(tc, 23.1, 23.5);
    metricText = T.stepFmt(stepIdx, s2Frames.length - 1);
  } else if (tc >= 27.6) {
    activeFrame = finalFrame;
    predScale = 1.72;
    metricText = T.finalFmt(state.metrics.n_pred_v, state.metrics.n_pred_e);
  }

  setCloudKeep(fullColmap, fullKeep);
  setCloudKeep(fullDepth, fullKeep);
  setCloudKeep(s1Cloud, s1Keep);
  setCloudKeep(s2Cloud, s2Keep);

  const baseAnchorRad = clamp(state.houseRadius * 0.011, 0.09, 0.17);
  const baseInitRad = clamp(state.houseRadius * 0.0155, 0.13, 0.24);
  updateSpherePoints(s1Anchors, baseAnchorRad * s1AncScale, s1AncOpacity);
  updateSpherePoints(s2Anchors, baseAnchorRad * 0.88 * s2AncEnv, s2AncEnv * 0.95);
  updateSpherePoints(s1InitVerts, baseInitRad * s1InitEnv, s1InitEnv);
  updateSpherePoints(s2InitVerts, baseInitRad * 0.92 * s2InitEnv, s2InitEnv);
  applyWireframeFrame(predObj, activeFrame, predScale);

  if (hullObj) {
    if (hullAlpha > 0.01) {
      hullObj.group.visible = true;
      hullObj.fillMesh.material.opacity = 0.16 * hullAlpha;
      hullObj.edgeLines.material.opacity = 0.88 * hullAlpha;
    } else {
      hullObj.group.visible = false;
    }
  }

  const legend = [];
  if (s1AncScale > 0.12 || s2AncEnv > 0.12) {
    legend.push({ color: s2AncEnv > 0.12 ? '#4f46e5' : '#2563eb', kind: 'dot', label: T.legAnchors });
  }
  if (s1InitEnv > 0.12) legend.push({ color: '#f59e0b', kind: 'dot', label: T.legInitSlots });
  if (s2InitEnv > 0.12) {
    legend.push({ color: '#22c55e', kind: 'dot', label: T.legS1Seeded });
    legend.push({ color: '#f59e0b', kind: 'dot', label: T.legPadded });
  }
  if (hullAlpha > 0.12) legend.push({ color: '#15803d', kind: 'box', label: T.legHull });
  if (predScale > 0.15) legend.push({ color: '#16a34a', kind: 'line', label: T.legWire });
  updateLegendUi(legend);

  const phaseIdx = getPhaseIndex(tc);
  const phase = PHASES[phaseIdx];
  if (phaseIdx !== state.lastPhaseIdx) {
    state.lastPhaseIdx = phaseIdx;
    dom.stageBadge.textContent = phase.badge;
    dom.stageBadge.style.background = phase.badgeBg;
    dom.stageBadge.style.color = phase.badgeFg;
    dom.stageTitle.textContent = phase.title;
    dom.stageSub.textContent = phase.subtitle;
    state.segItems.forEach((el, idx) => el.classList.toggle('is-active', idx === phaseIdx));
  }
  dom.stageMetric.textContent = metricText;

  // Notify parent page when active 1..5 step changes
  if (IS_EMBEDDED && phase.pageStep !== state.lastPageStep) {
    state.lastPageStep = phase.pageStep;
    window.parent.postMessage({ type: 'wt-step', step: phase.pageStep, phaseIdx }, '*');
  }

  // Update 9-segment progress bar via GPU-composited scaleX (zero layout reflow)
  for (let i = 0; i < PHASES.length; i += 1) {
    const p = PHASES[i];
    const frac = Math.round(clamp((tc - p.start) / (p.end - p.start), 0, 1) * 500) / 500;
    if (state.segFracCache[i] !== frac) {
      state.segFracCache[i] = frac;
      state.segFills[i].style.transform = `scaleX(${frac})`;
    }
  }
  const timeStr = `${tc.toFixed(1).padStart(4, '0')} / ${DURATION.toFixed(1)} s`;
  if (timeStr !== state.lastTimeStr) {
    state.lastTimeStr = timeStr;
    dom.timeText.textContent = timeStr;
    dom.segTrack.setAttribute('aria-valuenow', tc.toFixed(1));
  }

  requestRender();
}

function jumpToPhase(idx, autoPlay = false) {
  const clamped = clamp(idx, 0, PHASES.length - 1);
  const p = PHASES[clamped];
  // For denoising phases start right at beginning; for static reveals settle past fade-in
  const isDenoise = p.id === 's1_denoise' || p.id === 's2_denoise';
  const settleOffset = p.id === 'hull' ? 1.55 : 0.9;
  const targetT = clamped === 0 ? 0.0 : isDenoise ? p.start : Math.min(p.end - 0.2, p.start + settleOffset);
  applyWalkthroughTime(targetT);
  setPlaying(autoPlay, !autoPlay);
}

function jumpToPageStep(stepNum) {
  // 1: Subsample, 2: Encode 1024, 3: S1 Denoise (play), 4: Hull Crop, 5: S2 Refine (play)
  const map = {
    1: { phase: 1, play: false },
    2: { phase: 2, play: false },
    3: { phase: 4, play: true },
    4: { phase: 5, play: false },
    5: { phase: 7, play: true },
  };
  const spec = map[stepNum];
  if (!spec) return;
  jumpToPhase(spec.phase, spec.play);
}

function wireInteractions() {
  dom.btnPlay.addEventListener('click', () => {
    if (!state.playing && state.t >= DURATION - 0.05) applyWalkthroughTime(0.0);
    setPlaying(!state.playing, true);
  });

  dom.btnPrev.addEventListener('click', () => {
    const idx = getPhaseIndex(state.t);
    jumpToPhase(idx > 0 ? idx - 1 : PHASES.length - 1, false);
  });

  dom.btnNext.addEventListener('click', () => {
    const idx = getPhaseIndex(state.t);
    jumpToPhase((idx + 1) % PHASES.length, false);
  });

  dom.btnResetCam.addEventListener('click', () => {
    state.userCameraOverride = false;
    state.lastLegendKey = '';
    applyWalkthroughTime(state.t);
    requestRender();
  });

  // Pointer scrubbing & clicking on the 9-segment progress bar
  let scrubbing = false;
  const scrubFromEvent = (e) => {
    const rect = dom.segTrack.getBoundingClientRect();
    const u = clamp((e.clientX - rect.left) / Math.max(rect.width, 1), 0, 1);
    applyWalkthroughTime(u * DURATION);
  };
  dom.segTrack.addEventListener('pointerdown', (e) => {
    scrubbing = true;
    dom.segTrack.setPointerCapture(e.pointerId);
    setPlaying(false, true);
    scrubFromEvent(e);
  });
  dom.segTrack.addEventListener('pointermove', (e) => {
    if (scrubbing) scrubFromEvent(e);
  });
  dom.segTrack.addEventListener('pointerup', () => { scrubbing = false; });
  dom.segTrack.addEventListener('pointercancel', () => { scrubbing = false; });

  // User dragging the 3D scene yields camera control & unlocks wheel zoom cleanly
  controls.addEventListener('start', () => {
    dismissOrbitHint();
    controls.enableZoom = true;
    if (!state.userCameraOverride) {
      state.userCameraOverride = true;
      state.lastLegendKey = '';
      applyWalkthroughTime(state.t);
    }
    requestRender();
  });
  controls.addEventListener('change', () => {
    requestRender();
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(getDpr());
    renderer.setSize(window.innerWidth, window.innerHeight);
    syncPointSizes();
    requestRender();
  });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
      e.preventDefault();
      dom.btnPlay.click();
    } else if (e.key === 'ArrowLeft') {
      dom.btnPrev.click();
    } else if (e.key === 'ArrowRight') {
      dom.btnNext.click();
    } else if (e.key === 'r' || e.key === 'R') {
      dom.btnResetCam.click();
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && state.playing) {
      state.lastTickMs = performance.now();
      requestRender();
    }
  });

  // Parent-page bridge (scroll autoplay + clickable 5-step sync)
  window.addEventListener('message', (e) => {
    const msg = e.data;
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'wt-visible') {
      state.inView = Boolean(msg.visible);
      if (!state.ready) return;
      if (state.inView) {
        if (!state.userPaused) setPlaying(true, false);
      } else {
        state.userPaused = false;
        setPlaying(false, false);
      }
    } else if (msg.type === 'wt-jump-step') {
      jumpToPageStep(Number(msg.step));
    }
  });
}

function tick(now) {
  rafId = null;
  isTicking = true;
  let keepGoing = false;

  try {
    if (state.playing && state.ready && !document.hidden) {
      const dt = Math.min(Math.max((now - state.lastTickMs) / 1000, 0), 0.1);
      state.lastTickMs = now;
      let nextT = state.t + dt;
      if (nextT >= DURATION) {
        nextT -= DURATION;
        state.orbitPhaseOffset = (state.orbitPhaseOffset + THREE.MathUtils.degToRad(ORBIT_DEG_PER_SEC * DURATION)) % (Math.PI * 2);
      }
      applyWalkthroughTime(nextT);
      keepGoing = true;
    }

    if (state.userCameraOverride && controls.update()) {
      renderNeeded = true;
      keepGoing = true;
    }

    if (renderNeeded) {
      renderNeeded = false;
      renderer.render(scene, camera);
    }
  } finally {
    isTicking = false;
  }

  if (keepGoing || renderNeeded) {
    rafId = requestAnimationFrame(tick);
  }
}

async function init() {
  buildSegmentedBar();
  wireInteractions();

  try {
    const [sceneRes, wtRes] = await Promise.all([
      fetch('./scenes/validation_0000_cad034481c0.bin'),
      fetch('./scenes/walkthrough_val0.bin'),
    ]);
    if (!sceneRes.ok) throw new Error(`Failed loading scene (${sceneRes.status})`);
    if (!wtRes.ok) throw new Error(`Failed loading walkthrough (${wtRes.status})`);

    const [sceneBuf, wtBuf] = await Promise.all([sceneRes.arrayBuffer(), wtRes.arrayBuffer()]);
    const full = parseS23W(sceneBuf);
    const wt = parseS23P(wtBuf);

    const center = full.header.center;
    state.center = center;
    state.metrics = wt.header.metrics;

    // Downsampled 8 cm full scene clouds (reused from main viewer)
    fullColmap = buildQuantizedPointCloud({
      xyzBytes: full.colXyz,
      rgbBytes: full.colRgb,
      count: full.header.counts.colmap,
      center,
      size: 4.0,
      bboxMin: full.header.encoding.colmap_bbox_min,
      bboxMax: full.header.encoding.colmap_bbox_max,
    });
    fullDepth = buildQuantizedPointCloud({
      xyzBytes: full.depXyz,
      rgbBytes: full.depRgb,
      count: full.header.counts.depth,
      center,
      size: 2.6,
      bboxMin: full.header.encoding.depth_bbox_min,
      bboxMax: full.header.encoding.depth_bbox_max,
    });

    // Stage 1 (8,177) & Stage 2 (16,384) authentic subsampled clouds
    s1Cloud = buildQuantizedPointCloud({
      xyzBytes: wt.s1Xyz,
      rgbBytes: wt.s1Rgb,
      count: wt.header.stage1.cloud.count,
      center,
      size: 4.5,
      bboxMin: wt.header.stage1.cloud.bbox_min,
      bboxMax: wt.header.stage1.cloud.bbox_max,
    });
    s2Cloud = buildQuantizedPointCloud({
      xyzBytes: wt.s2Xyz,
      rgbBytes: wt.s2Rgb,
      count: wt.header.stage2.cloud.count,
      center,
      size: 4.1,
      bboxMin: wt.header.stage2.cloud.bbox_min,
      bboxMax: wt.header.stage2.cloud.bbox_max,
    });
    contentGroup.add(fullColmap, fullDepth, s1Cloud, s2Cloud);

    // 1,024 spatial anchors (Stage 1 & Stage 2) — perspective-correct sphere billboards
    s1Anchors = buildSpherePoints(wt.header.stage1.anchors, center, PALETTE.anchorS1);
    s2Anchors = buildSpherePoints(wt.header.stage2.anchors, center, PALETTE.anchorS2);
    contentGroup.add(s1Anchors.mesh, s2Anchors.mesh);

    // 64 initial vertex slots
    s1InitVerts = buildSpherePoints(wt.header.stage1.init_verts, center, PALETTE.initSlot);
    const s2SlotColors = wt.header.stage2.init_from_stage1.map((f) => (f ? PALETTE.initSeeded : PALETTE.initSlot));
    s2InitVerts = buildSpherePoints(wt.header.stage2.init_verts, center, PALETTE.initSlot, s2SlotColors);
    contentGroup.add(s1InitVerts.mesh, s2InitVerts.mesh);

    // Inflated +0.5 m convex hull
    hullObj = buildHullMeshObj(wt.header.hull.inflated || wt.header.hull.tight, center);
    contentGroup.add(hullObj.group);

    // Denoising frames & wireframe pool
    let maxV = wt.header.final.v.length;
    let maxE = wt.header.final.e.length;
    s1Frames = wt.header.stage1.steps.map((s) => {
      maxV = Math.max(maxV, s.v.length);
      maxE = Math.max(maxE, s.e.length);
      return { verts: centerArray(s.v, center), edges: packEdges(s.e) };
    });
    s2Frames = wt.header.stage2.steps.map((s) => {
      maxV = Math.max(maxV, s.v.length);
      maxE = Math.max(maxE, s.e.length);
      return { verts: centerArray(s.v, center), edges: packEdges(s.e) };
    });
    finalFrame = { verts: centerArray(wt.header.final.v, center), edges: packEdges(wt.header.final.e) };
    predObj = buildWireframePool(maxV, maxE);
    contentGroup.add(predObj.group);

    // Ground grid
    const radius = full.header.radius;
    const gridSize = Math.max(Math.ceil(radius * 2.6), 4);
    const grid = new THREE.GridHelper(gridSize, 20, PALETTE.gridMajor, PALETTE.gridMinor);
    grid.position.set(0, full.header.bbox_min[1] - center[1], 0);
    helpersGroup.add(grid);

    computeDefaultStartCamera();
    syncPointSizes();

    state.ready = true;
    dom.loadingPill.hidden = true;
    applyWalkthroughTime(0.0);

    // Auto-dismiss orbit hint after 4.5 s
    setTimeout(dismissOrbitHint, 4500);

    if (state.inView && !state.userPaused) {
      setPlaying(true, false);
    }
    if (IS_EMBEDDED) {
      window.parent.postMessage({ type: 'wt-ready' }, '*');
    }
  } catch (err) {
    console.error(err);
    dom.loadingPill.hidden = true;
    dom.errorText.textContent = err instanceof Error ? err.message : String(err);
    dom.errorBanner.hidden = false;
  }
}

init();
