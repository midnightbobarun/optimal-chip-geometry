import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { SMAAPass } from "three/addons/postprocessing/SMAAPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { SSAOPass } from "three/addons/postprocessing/SSAOPass.js";
import { BokehPass } from "three/addons/postprocessing/BokehPass.js";
import { Reflector } from "three/addons/objects/Reflector.js";
import "./style.css";
import {
  ANTI_CHEESE_RULES,
  BASELINES,
  buildChipGeometry,
  type ChipParams,
} from "./sim/chip";
import {
  evaluateCandidate,
  runEvolution,
  runHoldoutEvaluation,
  type Candidate,
  type GenerationRecord,
  type HoldoutResult,
  type RunControl,
} from "./sim/ga";
import {
  runTrial,
  SALSA_PRESETS,
  type ParticleFate,
  type SalsaKind,
  type TrialResult,
} from "./sim/salsa";
import { chipToOBJ, chipToSTL, holdoutToCSV, leaderboardToCSV } from "./sim/export";
import { hashSeed, mulberry32 } from "./sim/rng";

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const num = (x: number, digits = 2) => x.toFixed(digits);

interface Settings {
  seed: number;
  salsa: SalsaKind;
  populationSize: number;
  generations: number;
  trialsPerCandidate: number;
  cohesionScale: number;
  shakeIntensity: number;
}

function readSettings(): Settings {
  return {
    seed: Number($<HTMLInputElement>("seed-input").value) || 20261226,
    salsa: $<HTMLSelectElement>("salsa-select").value as SalsaKind,
    populationSize: Math.max(6, Number($<HTMLInputElement>("population-input").value) || 24),
    generations: Math.max(1, Number($<HTMLInputElement>("generations-input").value) || 18),
    trialsPerCandidate: Math.max(1, Number($<HTMLInputElement>("trials-input").value) || 3),
    cohesionScale: Number($<HTMLInputElement>("cohesion-input").value) || 1,
    shakeIntensity: Number($<HTMLInputElement>("shake-input").value) || 0,
  };
}

function setStatus(message: string): void {
  $("status").textContent = message;
}

function download(filename: string, content: string, type = "text/plain"): void {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

let champion: Candidate | null = null;
let leaderboard: Candidate[] = [];
let history: GenerationRecord[] = [];
let holdout: HoldoutResult | null = null;
let lastEvolutionSettings: Settings | null = null;
const control: RunControl = { cancelled: false, paused: false };

interface ReplayChoice {
  name: string;
  params: ChipParams;
}
let replayChoices: ReplayChoice[] = BASELINES.map((b) => ({ name: b.name, params: b.params }));
let currentReplay: ReplayChoice = replayChoices[2];

// ---------------------------------------------------------------------------
// Three.js replay viewer (z-up, matching the simulation)
// ---------------------------------------------------------------------------

const viewer = $("viewer");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf6efe3);
scene.fog = new THREE.Fog(0xf6efe3, 10, 20);
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
camera.up.set(0, 0, 1);
camera.position.set(3.6, -4.8, 3.2);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.95;
viewer.appendChild(renderer.domElement);

// Image-based lighting so the glazed bowl and glossy salsa have something
// worth reflecting. This is a snack experiment, not a cave painting.
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 0.25);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.55;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.45;
renderer.domElement.addEventListener(
  "pointerdown",
  () => {
    controls.autoRotate = false;
  },
  { once: true },
);

// Post: a whisper of bloom on the highlights. Unnecessarily good, as ordered.
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
// SSAO + depth of field: the full "someone has something to prove" stack.
// Skipped on narrow viewports so phones do not melt for a chip experiment.
if (viewer.clientWidth >= 700) {
  const ssao = new SSAOPass(scene, camera, 640, 430);
  ssao.kernelRadius = 10;
  ssao.minDistance = 0.004;
  ssao.maxDistance = 0.09;
  composer.addPass(ssao);
}
const bloom = new UnrealBloomPass(new THREE.Vector2(640, 430), 0.16, 0.6, 0.9);
composer.addPass(bloom);
if (viewer.clientWidth >= 700) {
  const bokeh = new BokehPass(scene, camera, {
    focus: 6.6,
    aperture: 0.00055,
    maxblur: 0.005,
  });
  composer.addPass(bokeh);
}
composer.addPass(new SMAAPass());
const gradePass = new ShaderPass({
  uniforms: { tDiffuse: { value: null }, uTime: { value: 0 } },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }`,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uTime;
    varying vec2 vUv;
    float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
    void main() {
      vec2 centred = vUv - 0.5;
      float dist = length(centred);
      // Chromatic aberration, because lenses. Apparently.
      vec2 offset = centred * dist * 0.012;
      vec3 colour;
      colour.r = texture2D(tDiffuse, vUv + offset).r;
      colour.g = texture2D(tDiffuse, vUv).g;
      colour.b = texture2D(tDiffuse, vUv - offset).b;
      // Vibrance: salsa should look like it means it.
      float luma = dot(colour, vec3(0.299, 0.587, 0.114));
      colour = mix(vec3(luma), colour, 1.2);
      colour = smoothstep(vec3(-0.06), vec3(1.06), colour);
      // Warm the highlights, cool the shadows. Cinema.
      colour += vec3(0.035, 0.012, -0.02) * smoothstep(0.45, 1.0, luma);
      colour += vec3(-0.012, 0.0, 0.025) * smoothstep(0.45, 0.0, luma);
      // Film grain, subtle enough to deny in interviews.
      colour += (hash(vUv * vec2(1920.0, 1080.0) + uTime) - 0.5) * 0.028;
      gl_FragColor = vec4(colour, 1.0);
    }`,
});
composer.addPass(gradePass);
composer.addPass(new OutputPass());

const sun = new THREE.DirectionalLight(0xfff1da, 2.1);
sun.position.set(3.5, -2.5, 6.5);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -4;
sun.shadow.camera.right = 4;
sun.shadow.camera.top = 4;
sun.shadow.camera.bottom = -4;
sun.shadow.camera.near = 1;
sun.shadow.camera.far = 16;
sun.shadow.bias = -0.0004;
sun.shadow.radius = 4;
scene.add(sun);
const rimLight = new THREE.DirectionalLight(0xffd9a0, 0.9);
rimLight.position.set(-4, 4, 2.5);
scene.add(rimLight);
const fill = new THREE.DirectionalLight(0xdde8ff, 0.45);
fill.position.set(-3, -4, 3);
scene.add(fill);
// Fake Lumen: hemisphere bounce plus a warm point light pretending the
// table is bouncing sunlight back into the bowl. Shameless, effective.
scene.add(new THREE.HemisphereLight(0xfff4e0, 0x8a6238, 0.5));
const bounce = new THREE.PointLight(0xffb36b, 3, 7, 2);
bounce.position.set(0.6, -2.2, 0.4);
scene.add(bounce);

/** Deterministic procedural canvas texture (seeded, like everything else). */
function canvasTexture(
  size: number,
  draw: (ctx: CanvasRenderingContext2D, rng: () => number) => void,
  seed = 7,
): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d") as CanvasRenderingContext2D;
  draw(ctx, mulberry32(seed));
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

const tortillaTexture = canvasTexture(512, (ctx, rng) => {
  const base = ctx.createRadialGradient(256, 256, 40, 256, 256, 300);
  base.addColorStop(0, "#e8bd76");
  base.addColorStop(0.75, "#d9a855");
  base.addColorStop(1, "#b97c36");
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 512, 512);
  // Toasted spots.
  for (let i = 0; i < 260; i++) {
    const x = rng() * 512;
    const y = rng() * 512;
    const r = 3 + rng() * 22;
    const spot = ctx.createRadialGradient(x, y, 0, x, y, r);
    const alpha = 0.05 + rng() * 0.22;
    spot.addColorStop(0, `rgba(146, 92, 32, ${alpha})`);
    spot.addColorStop(1, "rgba(146, 92, 32, 0)");
    ctx.fillStyle = spot;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  // Cornmeal speckle.
  for (let i = 0; i < 5200; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(120, 74, 24, 0.35)" : "rgba(255, 240, 200, 0.4)";
    ctx.fillRect(rng() * 512, rng() * 512, 1.6, 1.6);
  }
  // Salt.
  for (let i = 0; i < 420; i++) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
    ctx.beginPath();
    ctx.arc(rng() * 512, rng() * 512, 0.9 + rng() * 1.1, 0, Math.PI * 2);
    ctx.fill();
  }
});

const salsaTexture = canvasTexture(512, (ctx, rng) => {
  ctx.fillStyle = "#7f0f18";
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 700; i++) {
    const x = rng() * 512;
    const y = rng() * 512;
    const r = 4 + rng() * 20;
    const blob = ctx.createRadialGradient(x, y, 0, x, y, r);
    const hue = rng();
    const color =
      hue > 0.88
        ? "rgba(46, 125, 50, 0.8)" // cilantro
        : hue > 0.8
          ? "rgba(245, 240, 225, 0.75)" // onion
          : `rgba(${150 + rng() * 80}, ${18 + rng() * 26}, ${22 + rng() * 20}, 0.75)`;
    blob.addColorStop(0, color);
    blob.addColorStop(1, "rgba(120, 10, 18, 0)");
    ctx.fillStyle = blob;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
}, 13);

const tableTexture = canvasTexture(512, (ctx, rng) => {
  ctx.fillStyle = "#8a6238";
  ctx.fillRect(0, 0, 512, 512);
  const plankH = 512 / 5;
  for (let plank = 0; plank < 5; plank++) {
    const shade = 0.9 + rng() * 0.22;
    ctx.fillStyle = `rgb(${Math.round(148 * shade)}, ${Math.round(104 * shade)}, ${Math.round(64 * shade)})`;
    ctx.fillRect(0, plank * plankH, 512, plankH);
    // Grain.
    for (let i = 0; i < 46; i++) {
      ctx.strokeStyle = `rgba(110, 72, 38, ${0.08 + rng() * 0.16})`;
      ctx.lineWidth = 0.8 + rng() * 1.6;
      ctx.beginPath();
      const y = plank * plankH + rng() * plankH;
      ctx.moveTo(0, y);
      ctx.bezierCurveTo(150, y + (rng() - 0.5) * 9, 350, y + (rng() - 0.5) * 9, 512, y);
      ctx.stroke();
    }
    ctx.fillStyle = "rgba(70, 44, 20, 0.55)";
    ctx.fillRect(0, plank * plankH, 512, 2);
  }
}, 29);
tableTexture.wrapS = THREE.RepeatWrapping;
tableTexture.wrapT = THREE.RepeatWrapping;
tableTexture.repeat.set(3, 3);

const placematTexture = canvasTexture(512, (ctx, rng) => {
  ctx.fillStyle = "#c8a165";
  ctx.fillRect(0, 0, 512, 512);
  for (let ring = 26; ring > 0; ring--) {
    ctx.fillStyle = ring % 3 === 0 ? "#a34d2d" : ring % 2 === 0 ? "#d9b47c" : "#bd9257";
    ctx.beginPath();
    ctx.arc(256, 256, ring * 10, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.strokeStyle = "rgba(90, 58, 26, 0.35)";
  for (let i = 0; i < 72; i++) {
    const angle = (i / 72) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(256 + Math.cos(angle) * 30, 256 + Math.sin(angle) * 30);
    ctx.lineTo(256 + Math.cos(angle) * 256, 256 + Math.sin(angle) * 256);
    ctx.stroke();
  }
  for (let i = 0; i < 3000; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(90,58,26,0.25)" : "rgba(255,240,210,0.25)";
    ctx.fillRect(rng() * 512, rng() * 512, 2, 1);
  }
}, 41);

const bowlTexture = canvasTexture(512, (ctx, rng) => {
  const base = ctx.createLinearGradient(0, 0, 0, 512);
  base.addColorStop(0, "#2a655f");
  base.addColorStop(0.55, "#1f4d4a");
  base.addColorStop(1, "#173a38");
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 4200; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(220, 245, 235, 0.16)" : "rgba(6, 30, 28, 0.22)";
    ctx.beginPath();
    ctx.arc(rng() * 512, rng() * 512, 0.7 + rng() * 1.6, 0, Math.PI * 2);
    ctx.fill();
  }
}, 53);
bowlTexture.wrapS = THREE.RepeatWrapping;
bowlTexture.repeat.set(4, 1);

const limeTexture = canvasTexture(256, (ctx) => {
  ctx.fillStyle = "#e8f3b8";
  ctx.fillRect(0, 0, 256, 256);
  ctx.fillStyle = "#b7d94e";
  for (let segment = 0; segment < 8; segment++) {
    const a0 = (segment / 8) * Math.PI * 2 + 0.05;
    const a1 = ((segment + 1) / 8) * Math.PI * 2 - 0.05;
    ctx.beginPath();
    ctx.moveTo(128, 128);
    ctx.arc(128, 128, 104, a0, a1);
    ctx.closePath();
    ctx.fill();
  }
  ctx.strokeStyle = "#4e7d1e";
  ctx.lineWidth = 22;
  ctx.beginPath();
  ctx.arc(128, 128, 116, 0, Math.PI * 2);
  ctx.stroke();
}, 67);

// Ground (the table; splash zone).
const tableReflection = new Reflector(new THREE.CircleGeometry(9, 64), {
  clipBias: 0.003,
  textureWidth: 1024,
  textureHeight: 1024,
  color: 0x9a8f80,
});
tableReflection.position.z = -0.738;
scene.add(tableReflection);
const ground = new THREE.Mesh(
  new THREE.CircleGeometry(9, 64),
  new THREE.MeshPhysicalMaterial({
    map: tableTexture,
    roughness: 0.42,
    metalness: 0,
    clearcoat: 0.55,
    clearcoatRoughness: 0.3,
    transparent: true,
    opacity: 0.84,
    envMapIntensity: 0.5,
  }),
);
ground.position.z = -0.73;
ground.receiveShadow = true;
scene.add(ground);

// Studio cyclorama backdrop, because a plain clear colour is for prototypes.
const backdrop = new THREE.Mesh(
  new THREE.SphereGeometry(16, 32, 20),
  new THREE.MeshBasicMaterial({
    map: canvasTexture(256, (ctx) => {
      const gradient = ctx.createLinearGradient(0, 0, 0, 256);
      gradient.addColorStop(0, "#fbf6ea");
      gradient.addColorStop(0.55, "#f3e7d2");
      gradient.addColorStop(1, "#e2cdaa");
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 256, 256);
    }, 71),
    side: THREE.BackSide,
    fog: false,
  }),
);
backdrop.position.z = 2;
scene.add(backdrop);

// Woven placemat under the bowl.
const placemat = new THREE.Mesh(
  new THREE.CircleGeometry(2.4, 72),
  new THREE.MeshStandardMaterial({ map: placematTexture, roughness: 0.95 }),
);
placemat.position.z = -0.722;
placemat.receiveShadow = true;
scene.add(placemat);

// Set dressing: crumbs, salt, cilantro. Nobody asked. Everybody notices.
{
  const scatterRng = mulberry32(97);
  const crumbs = new THREE.InstancedMesh(
    new THREE.TetrahedronGeometry(1),
    new THREE.MeshStandardMaterial({ roughness: 0.9 }),
    150,
  );
  const dummy = new THREE.Object3D();
  const crumbColour = new THREE.Color();
  for (let i = 0; i < 150; i++) {
    const angle = scatterRng() * Math.PI * 2;
    const radius = 1.85 + scatterRng() * 1.7;
    dummy.position.set(Math.cos(angle) * radius, Math.sin(angle) * radius, -0.71);
    dummy.rotation.set(scatterRng() * 3, scatterRng() * 3, scatterRng() * 3);
    const scale = 0.012 + scatterRng() * 0.03;
    dummy.scale.set(scale, scale, scale * 0.6);
    dummy.updateMatrix();
    crumbs.setMatrixAt(i, dummy.matrix);
    crumbColour.set(scatterRng() > 0.72 ? 0xffffff : 0xd9a855);
    crumbs.setColorAt(i, crumbColour);
  }
  crumbs.receiveShadow = true;
  scene.add(crumbs);

  const cilantro = new THREE.InstancedMesh(
    new THREE.SphereGeometry(1, 10, 6),
    new THREE.MeshStandardMaterial({ color: 0x2e7d32, roughness: 0.55 }),
    46,
  );
  for (let i = 0; i < 46; i++) {
    const angle = scatterRng() * Math.PI * 2;
    const radius = 1.8 + scatterRng() * 1.5;
    dummy.position.set(Math.cos(angle) * radius, Math.sin(angle) * radius, -0.712);
    dummy.rotation.set(0, 0, scatterRng() * Math.PI * 2);
    dummy.scale.set(0.055 + scatterRng() * 0.04, 0.032 + scatterRng() * 0.025, 0.008);
    dummy.updateMatrix();
    cilantro.setMatrixAt(i, dummy.matrix);
  }
  cilantro.castShadow = true;
  scene.add(cilantro);
}

// A lime wedge, for scale and for clout.
{
  const lime = new THREE.Mesh(
    new THREE.CylinderGeometry(0.42, 0.42, 0.17, 40, 1, false, 0, Math.PI),
    [
      new THREE.MeshPhysicalMaterial({ color: 0x4e7d1e, roughness: 0.35, clearcoat: 0.5 }),
      new THREE.MeshPhysicalMaterial({ map: limeTexture, roughness: 0.25, clearcoat: 0.7 }),
      new THREE.MeshPhysicalMaterial({ map: limeTexture, roughness: 0.25, clearcoat: 0.7 }),
    ],
  );
  lime.rotation.x = Math.PI / 2;
  lime.rotation.z = 0.7;
  lime.position.set(2.25, -1.25, -0.63);
  lime.castShadow = true;
  lime.receiveShadow = true;
  scene.add(lime);
}

// Fake volumetric light cone. AAA games have god rays; so do we, sort of.
{
  const cone = new THREE.Mesh(
    new THREE.ConeGeometry(2.5, 7, 40, 1, true),
    new THREE.MeshBasicMaterial({
      color: 0xffe6b8,
      transparent: true,
      opacity: 0.035,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      fog: false,
    }),
  );
  cone.position.set(1.5, -1.1, 2.6);
  cone.rotation.set(0.42, 0.24, 0);
  scene.add(cone);
}

// Animated fake caustics dancing on the placemat. Physics was not consulted.
const causticsTexture = canvasTexture(256, (ctx, rng) => {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = "rgba(255, 230, 180, 0.8)";
  for (let i = 0; i < 90; i++) {
    ctx.lineWidth = 0.8 + rng() * 2.2;
    ctx.beginPath();
    const x = rng() * 256;
    const y = rng() * 256;
    const r = 8 + rng() * 30;
    ctx.arc(x, y, r, rng() * Math.PI, rng() * Math.PI + 1.6);
    ctx.stroke();
  }
}, 83);
causticsTexture.wrapS = THREE.RepeatWrapping;
causticsTexture.wrapT = THREE.RepeatWrapping;
causticsTexture.repeat.set(2, 2);
const caustics = new THREE.Mesh(
  new THREE.CircleGeometry(2.7, 48),
  new THREE.MeshBasicMaterial({
    map: causticsTexture,
    transparent: true,
    opacity: 0.16,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  }),
);
caustics.position.z = -0.714;
scene.add(caustics);

// Dust motes drifting in the light cone. Niagara could never (it could).
const DUST_COUNT = 340;
const dustBase = new Float32Array(DUST_COUNT * 3);
const dustPhase = new Float32Array(DUST_COUNT);
{
  const dustRng = mulberry32(101);
  for (let i = 0; i < DUST_COUNT; i++) {
    dustBase[i * 3] = (dustRng() - 0.5) * 4.6;
    dustBase[i * 3 + 1] = (dustRng() - 0.5) * 4.6;
    dustBase[i * 3 + 2] = dustRng() * 3.4 - 0.4;
    dustPhase[i] = dustRng() * Math.PI * 2;
  }
}
const dustGeometry = new THREE.BufferGeometry();
dustGeometry.setAttribute(
  "position",
  new THREE.BufferAttribute(new Float32Array(dustBase), 3),
);
const dust = new THREE.Points(
  dustGeometry,
  new THREE.PointsMaterial({
    color: 0xffe9c4,
    size: 0.035,
    transparent: true,
    opacity: 0.4,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    sizeAttenuation: true,
  }),
);
scene.add(dust);

// Lens flare + anamorphic streak, because the sun is also showing off.
{
  const flareTexture = canvasTexture(256, (ctx) => {
    const gradient = ctx.createRadialGradient(128, 128, 0, 128, 128, 128);
    gradient.addColorStop(0, "rgba(255, 244, 214, 1)");
    gradient.addColorStop(0.25, "rgba(255, 214, 150, 0.45)");
    gradient.addColorStop(1, "rgba(255, 200, 120, 0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 256, 256);
  }, 103);
  const flare = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: flareTexture,
      transparent: true,
      opacity: 0.5,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }),
  );
  flare.position.set(4.4, -3.2, 5.2);
  flare.scale.set(3.2, 3.2, 1);
  scene.add(flare);
  const streak = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: flareTexture,
      color: 0x9fc4ff,
      transparent: true,
      opacity: 0.22,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }),
  );
  streak.position.copy(flare.position);
  streak.scale.set(7.5, 0.32, 1);
  scene.add(streak);
}

// More props. A tortilla stack, jalapeno slices, tomato dice. The bowl has
// an entourage now.
{
  const propRng = mulberry32(107);
  for (let i = 0; i < 4; i++) {
    const tortilla = new THREE.Mesh(
      new THREE.CylinderGeometry(0.85, 0.85, 0.035, 48),
      [
        new THREE.MeshStandardMaterial({ color: 0xd9a855, roughness: 0.9 }),
        new THREE.MeshStandardMaterial({ map: tortillaTexture, roughness: 0.85 }),
        new THREE.MeshStandardMaterial({ map: tortillaTexture, roughness: 0.85 }),
      ],
    );
    tortilla.rotation.x = Math.PI / 2;
    tortilla.rotation.z = propRng() * Math.PI;
    tortilla.position.set(-2.55 + (propRng() - 0.5) * 0.08, -1.15 + (propRng() - 0.5) * 0.08, -0.7 + i * 0.037);
    tortilla.castShadow = true;
    tortilla.receiveShadow = true;
    scene.add(tortilla);
  }
  for (let i = 0; i < 5; i++) {
    const slice = new THREE.Group();
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.13, 0.045, 14, 36),
      new THREE.MeshPhysicalMaterial({ color: 0x2f7d1e, roughness: 0.3, clearcoat: 0.6 }),
    );
    const centre = new THREE.Mesh(
      new THREE.CircleGeometry(0.13, 28),
      new THREE.MeshStandardMaterial({ color: 0xd7e8a8, roughness: 0.6 }),
    );
    ring.castShadow = true;
    slice.add(ring, centre);
    slice.position.set(1.95 + propRng() * 0.9, 0.75 + propRng() * 0.8, -0.685);
    slice.rotation.z = propRng() * Math.PI;
    scene.add(slice);
  }
  const dice = new THREE.InstancedMesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshPhysicalMaterial({ color: 0xc1271b, roughness: 0.28, clearcoat: 0.7 }),
    22,
  );
  const dummy = new THREE.Object3D();
  for (let i = 0; i < 22; i++) {
    const angle = propRng() * Math.PI * 2;
    const radius = 1.9 + propRng() * 1.3;
    dummy.position.set(Math.cos(angle) * radius, Math.sin(angle) * radius, -0.69);
    dummy.rotation.set(propRng() * 0.6, propRng() * 0.6, propRng() * Math.PI);
    const scale = 0.05 + propRng() * 0.045;
    dummy.scale.set(scale, scale * 0.85, scale * 0.7);
    dummy.updateMatrix();
    dice.setMatrixAt(i, dummy.matrix);
  }
  dice.castShadow = true;
  scene.add(dice);
}

// Bowl as a lathe profile (lathe rotates about Y; rotate mesh so Y becomes Z).
const bowlProfile: THREE.Vector2[] = [
  new THREE.Vector2(0.02, -0.7),
  new THREE.Vector2(0.75, -0.68),
  new THREE.Vector2(1.28, -0.34),
  new THREE.Vector2(1.55, 0.18),
  new THREE.Vector2(1.47, 0.18),
  new THREE.Vector2(1.22, -0.22),
  new THREE.Vector2(0.7, -0.55),
  new THREE.Vector2(0.02, -0.62),
];
const bowl = new THREE.Mesh(
  new THREE.LatheGeometry(bowlProfile, 96),
  new THREE.MeshPhysicalMaterial({
    map: bowlTexture,
    roughness: 0.18,
    clearcoat: 1,
    clearcoatRoughness: 0.12,
    envMapIntensity: 0.65,
    side: THREE.DoubleSide,
  }),
);
bowl.rotation.x = Math.PI / 2;
bowl.castShadow = true;
bowl.receiveShadow = true;
scene.add(bowl);

// Brass rim ring, because the bowl also deserves to show off.
const bowlRim = new THREE.Mesh(
  new THREE.TorusGeometry(1.51, 0.032, 20, 128),
  new THREE.MeshStandardMaterial({
    color: 0xc9a24b,
    metalness: 1,
    roughness: 0.28,
    envMapIntensity: 1.4,
  }),
);
bowlRim.position.z = 0.18;
bowlRim.castShadow = true;
scene.add(bowlRim);
for (const [ringRadius, ringZ] of [
  [1.462, -0.05],
  [1.295, -0.35],
] as const) {
  const pinstripe = new THREE.Mesh(
    new THREE.TorusGeometry(ringRadius, 0.011, 12, 128),
    new THREE.MeshStandardMaterial({ color: 0xc9a24b, metalness: 1, roughness: 0.32 }),
  );
  pinstripe.position.z = ringZ;
  scene.add(pinstripe);
}

// Salsa surface in the bowl.
const salsaSurface = new THREE.Mesh(
  new THREE.CircleGeometry(1.3, 64),
  new THREE.MeshPhysicalMaterial({
    map: salsaTexture,
    roughness: 0.52,
    clearcoat: 0.08,
    clearcoatRoughness: 0.6,
    envMapIntensity: 0.12,
  }),
);
salsaSurface.position.z = -0.015;
salsaSurface.receiveShadow = true;
scene.add(salsaSurface);

const chipGroup = new THREE.Group();
chipGroup.rotation.order = "YXZ";
scene.add(chipGroup);
let chipMesh: THREE.Mesh | null = null;

const FATE_COLORS: Record<ParticleFate, THREE.Color> = {
  retained: new THREE.Color(0xc1121f),
  splashed: new THREE.Color(0xe07b1f),
  dripped: new THREE.Color(0x2563eb),
  inBowl: new THREE.Color(0x7a2e1d),
};

let particleMesh: THREE.InstancedMesh | null = null;
let realisticColors = false;
let fateColorSet: THREE.Color[] = [];
let realisticColorSet: THREE.Color[] = [];

function applyParticleColors(): void {
  if (!particleMesh) return;
  const colors = realisticColors ? realisticColorSet : fateColorSet;
  colors.forEach((color, i) => particleMesh?.setColorAt(i, color));
  if (particleMesh.instanceColor) particleMesh.instanceColor.needsUpdate = true;
  const legend = document.getElementById("fate-legend");
  if (legend) {
    legend.style.opacity = realisticColors ? "0.45" : "1";
    legend.title = realisticColors
      ? "Realistic colours: fate legend does not apply"
      : "Particle colour encodes final fate";
  }
}
let particleScales: Float32Array = new Float32Array(0);
let particleRotations: Float32Array = new Float32Array(0);
let trial: TrialResult | null = null;
let frameFloat = 0;
let replayPlaying = true;

function setReplay(choice: ReplayChoice): void {
  currentReplay = choice;
  const settings = readSettings();
  trial = runTrial(choice.params, {
    seed: hashSeed(settings.seed, "replay"),
    salsa: settings.salsa,
    cohesionScale: settings.cohesionScale,
    shakeIntensity: settings.shakeIntensity,
    record: true,
  });
  frameFloat = 0;

  // Chip mesh from the same pure geometry used for OBJ/STL export.
  if (chipMesh) {
    chipGroup.remove(chipMesh);
    chipMesh.geometry.dispose();
  }
  const geo = buildChipGeometry(choice.params);
  const bufferGeo = new THREE.BufferGeometry();
  bufferGeo.setAttribute("position", new THREE.BufferAttribute(geo.positions, 3));
  // Planar UVs from chip-space coordinates so the tortilla texture (toasted
  // spots, cornmeal speckle, salt) maps across the whole chip.
  const uvs = new Float32Array((geo.positions.length / 3) * 2);
  for (let i = 0; i < geo.positions.length / 3; i++) {
    uvs[i * 2] = geo.positions[i * 3] / 3 + 0.5;
    uvs[i * 2 + 1] = geo.positions[i * 3 + 1] / 3 + 0.5;
  }
  bufferGeo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  const vertexColours = new Float32Array((geo.positions.length / 3) * 3);
  for (let i = 0; i < geo.positions.length / 3; i++) {
    const radial = Math.sqrt(geo.positions[i * 3] ** 2 + geo.positions[i * 3 + 1] ** 2);
    const toast = 1 - 0.34 * Math.max(0, Math.min(1, (radial - 0.72) / 0.55));
    vertexColours[i * 3] = toast;
    vertexColours[i * 3 + 1] = toast * 0.94;
    vertexColours[i * 3 + 2] = toast * 0.86;
  }
  bufferGeo.setAttribute("color", new THREE.BufferAttribute(vertexColours, 3));
  bufferGeo.setIndex(new THREE.BufferAttribute(geo.indices, 1));
  bufferGeo.computeVertexNormals();
  chipMesh = new THREE.Mesh(
    bufferGeo,
    new THREE.MeshStandardMaterial({
      map: tortillaTexture,
      bumpMap: tortillaTexture,
      bumpScale: 0.6,
      vertexColors: true,
      roughness: 0.82,
      envMapIntensity: 0.35,
      side: THREE.DoubleSide,
    }),
  );
  chipMesh.castShadow = true;
  chipMesh.receiveShadow = true;
  chipGroup.add(chipMesh);

  // Particles coloured by final fate: glossy instanced spheres, sized by
  // the salsa preset, with deterministic per-particle size variation.
  if (particleMesh) {
    scene.remove(particleMesh);
    particleMesh.geometry.dispose();
    particleMesh.dispose();
  }
  const count = trial.fates.length;
  const radius = SALSA_PRESETS[settings.salsa].particleRadius;
  const scaleRng = mulberry32(hashSeed(settings.seed, "particle-scales"));
  particleScales = new Float32Array(count);
  particleRotations = new Float32Array(count * 3);
  // Irregular displaced-icosahedron chunks with flat shading and a matte
  // finish. Spheres with clearcoat read as pearls/caviar; salsa is neither.
  const chunkGeometry = new THREE.IcosahedronGeometry(1, 2);
  {
    const pos = chunkGeometry.getAttribute("position") as THREE.BufferAttribute;
    const vertex = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      vertex.fromBufferAttribute(pos, i);
      const lump =
        1 +
        0.16 * Math.sin(vertex.x * 5.1 + vertex.y * 3.3) +
        0.13 * Math.sin(vertex.y * 6.7 + vertex.z * 4.2) +
        0.1 * Math.sin(vertex.z * 7.9 + vertex.x * 2.6);
      vertex.multiplyScalar(lump);
      pos.setXYZ(i, vertex.x, vertex.y, vertex.z);
    }
    chunkGeometry.computeVertexNormals();
  }
  particleMesh = new THREE.InstancedMesh(
    chunkGeometry,
    new THREE.MeshStandardMaterial({
      roughness: 0.64,
      envMapIntensity: 0.12,
      flatShading: true,
    }),
    count,
  );
  particleMesh.castShadow = true;
  particleMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  fateColorSet = [];
  realisticColorSet = [];
  trial.fates.forEach((fate, i) => {
    particleScales[i] = radius * (0.82 + scaleRng() * 0.45);
    particleRotations[i * 3] = scaleRng() * Math.PI * 2;
    particleRotations[i * 3 + 1] = scaleRng() * Math.PI * 2;
    particleRotations[i * 3 + 2] = scaleRng() * Math.PI * 2;
    const varied = FATE_COLORS[fate].clone();
    varied.offsetHSL((scaleRng() - 0.5) * 0.02, (scaleRng() - 0.5) * 0.08, (scaleRng() - 0.5) * 0.09);
    fateColorSet.push(varied);
    // Realistic salsa palette: tomato reds, some dark roasted pieces, and
    // the occasional cilantro or onion fleck. No blue. Blue was destiny.
    const roll = scaleRng();
    const realistic =
      roll > 0.93
        ? new THREE.Color(0xe9e2c8)
        : roll > 0.86
          ? new THREE.Color(0x2e7d32)
          : roll > 0.72
            ? new THREE.Color(0x7a1f16)
            : new THREE.Color(0xb3231b);
    realistic.offsetHSL((scaleRng() - 0.5) * 0.025, (scaleRng() - 0.5) * 0.1, (scaleRng() - 0.5) * 0.1);
    realisticColorSet.push(realistic);
  });
  applyParticleColors();
  scene.add(particleMesh);

  const m = trial.metrics;
  $("replay-metrics").textContent =
    `${choice.name}, one seeded ${settings.salsa} trial: captured ${m.captured}, ` +
    `retained ${m.retained} (${pct(m.retainedFrac)}), splashed ${m.splashed}, ` +
    `dripped ${m.dripped}, breakage risk ${pct(m.breakageRisk)}, fitness ${num(m.fitness)}.`;
  syncReplaySelect();
}

function syncReplaySelect(): void {
  const select = $<HTMLSelectElement>("replay-select");
  select.innerHTML = "";
  replayChoices.forEach((choice, i) => {
    const option = document.createElement("option");
    option.value = String(i);
    option.textContent = choice.name;
    if (choice === currentReplay) option.selected = true;
    select.appendChild(option);
  });
}

function resizeViewer(): void {
  const width = viewer.clientWidth || 640;
  const height = viewer.clientHeight || 430;
  renderer.setSize(width, height);
  composer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resizeViewer);
resizeViewer();

const clock = new THREE.Clock();
function animate(): void {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  if (trial && trial.frames.length > 0 && particleMesh) {
    if (replayPlaying) {
      // Frames are recorded at 20 fps of simulation time; play at 0.55x.
      frameFloat = (frameFloat + dt * 20 * 0.55) % trial.frames.length;
    }
    const idx = Math.floor(frameFloat);
    const next = (idx + 1) % trial.frames.length;
    const frac = frameFloat - idx;
    const frame = trial.frames[idx];
    const frameNext = trial.frames[next];
    chipGroup.position.set(
      frame.chipPos[0] + (frameNext.chipPos[0] - frame.chipPos[0]) * frac,
      frame.chipPos[1] + (frameNext.chipPos[1] - frame.chipPos[1]) * frac,
      frame.chipPos[2] + (frameNext.chipPos[2] - frame.chipPos[2]) * frac,
    );
    chipGroup.rotation.x = frame.tilt + (frameNext.tilt - frame.tilt) * frac;
    chipGroup.rotation.y = frame.roll + (frameNext.roll - frame.roll) * frac;

    const dummy = new THREE.Object3D();
    const count = particleScales.length;
    for (let i = 0; i < count; i++) {
      dummy.position.set(
        frame.positions[i * 3] + (frameNext.positions[i * 3] - frame.positions[i * 3]) * frac,
        frame.positions[i * 3 + 1] +
          (frameNext.positions[i * 3 + 1] - frame.positions[i * 3 + 1]) * frac,
        frame.positions[i * 3 + 2] +
          (frameNext.positions[i * 3 + 2] - frame.positions[i * 3 + 2]) * frac,
      );
      const scale = particleScales[i];
      dummy.scale.set(scale * 1.16, scale * 0.9, scale * 0.68);
      dummy.rotation.set(
        particleRotations[i * 3],
        particleRotations[i * 3 + 1],
        particleRotations[i * 3 + 2],
      );
      dummy.updateMatrix();
      particleMesh.setMatrixAt(i, dummy.matrix);
    }
    particleMesh.instanceMatrix.needsUpdate = true;
  }
  gradePass.uniforms.uTime.value = clock.elapsedTime;
  causticsTexture.offset.set(
    Math.sin(clock.elapsedTime * 0.11) * 0.08,
    clock.elapsedTime * 0.016,
  );
  caustics.rotation.z = clock.elapsedTime * 0.02;
  {
    const attr = dustGeometry.getAttribute("position") as THREE.BufferAttribute;
    const arr = attr.array as Float32Array;
    for (let i = 0; i < DUST_COUNT; i++) {
      const phase = dustPhase[i] + clock.elapsedTime * 0.24;
      arr[i * 3] = dustBase[i * 3] + Math.sin(phase) * 0.16;
      arr[i * 3 + 1] = dustBase[i * 3 + 1] + Math.cos(phase * 0.8) * 0.16;
      arr[i * 3 + 2] =
        dustBase[i * 3 + 2] + Math.sin(phase * 0.55) * 0.22 + Math.sin(clock.elapsedTime * 0.07 + i) * 0.05;
    }
    attr.needsUpdate = true;
  }
  if (controls.autoRotate) {
    // Handheld cinematic sway. A tripod is for people without a vision.
    camera.position.z += Math.sin(clock.elapsedTime * 0.6) * 0.0009;
  }
  controls.update();
  composer.render();
}
animate();

// ---------------------------------------------------------------------------
// Leaderboard, chart, results
// ---------------------------------------------------------------------------

function renderLeaderboard(): void {
  const tbody = $<HTMLTableElement>("leaderboard").querySelector("tbody") as HTMLElement;
  tbody.innerHTML = "";
  leaderboard.forEach((candidate, i) => {
    const m = candidate.metrics;
    const p = candidate.params;
    const row = document.createElement("tr");
    if (champion && candidate.name === champion.name && candidate.generation === champion.generation) {
      row.className = "champion-row";
    }
    row.innerHTML =
      `<td>${i + 1}</td><td>${candidate.name}</td><td>${candidate.generation + 1}</td>` +
      `<td>${num(candidate.fitness)}</td><td>${pct(m.retainedFrac)}</td>` +
      `<td>${pct(m.splashFrac)}</td><td>${pct(m.dripFrac)}</td>` +
      `<td>${pct(m.breakageRisk)}</td><td>${num(p.cupDepth, 3)}</td>` +
      `<td>${num(p.rimHeight, 3)}</td><td>${num(p.friction)}</td><td>${num(p.aspect)}</td>`;
    row.title = "Click to replay this chip";
    row.addEventListener("click", () => {
      const choice = { name: candidate.name, params: candidate.params };
      replayChoices = [choice, ...replayChoices.filter((c) => c.name !== choice.name)];
      setReplay(choice);
    });
    tbody.appendChild(row);
  });
}

function drawChart(): void {
  const canvas = $<HTMLCanvasElement>("fitness-chart");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.font = "13px Georgia, serif";
  ctx.fillStyle = "#5c554b";
  if (history.length === 0) {
    ctx.fillText("No evolution run yet. The controls are the whole story so far.", 24, height / 2);
    return;
  }
  const pad = { left: 52, right: 16, top: 18, bottom: 34 };
  const values = history.flatMap((h) => [h.bestFitness, h.meanFitness]);
  const minY = Math.min(0, ...values);
  const maxY = Math.max(...values) * 1.08 + 1;
  const x = (gen: number) =>
    pad.left + (gen / Math.max(1, history.length - 1)) * (width - pad.left - pad.right);
  const y = (v: number) =>
    height - pad.bottom - ((v - minY) / (maxY - minY)) * (height - pad.top - pad.bottom);

  ctx.strokeStyle = "#ddd5c7";
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.lineTo(width - pad.right, height - pad.bottom);
  ctx.stroke();
  ctx.fillText(num(maxY, 0), 14, y(maxY) + 12);
  ctx.fillText(num(minY, 0), 14, y(minY));
  ctx.fillText("generation", width / 2 - 30, height - 8);
  ctx.fillText("fitness", 8, pad.top - 4);

  const series: Array<{ pick: (h: GenerationRecord) => number; color: string; label: string }> = [
    { pick: (h) => h.bestFitness, color: "#b3271e", label: "best" },
    { pick: (h) => h.meanFitness, color: "#37505c", label: "mean" },
  ];
  series.forEach(({ pick, color, label }, seriesIdx) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    history.forEach((h, i) => {
      if (i === 0) ctx.moveTo(x(h.generation), y(pick(h)));
      else ctx.lineTo(x(h.generation), y(pick(h)));
    });
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.fillText(label, width - pad.right - 44, pad.top + 14 + seriesIdx * 16);
  });
}

function renderHoldout(): void {
  if (!holdout) return;
  $("results-panel").hidden = false;
  const tbody = $<HTMLTableElement>("holdout-table").querySelector("tbody") as HTMLElement;
  tbody.innerHTML = "";
  for (const row of holdout.rows) {
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td>${row.name}</td><td>${row.salsa}</td><td>${row.trials}</td>` +
      `<td>${pct(row.retainedMean)} &plusmn; ${pct(row.retainedCi95)}</td>` +
      `<td>${pct(row.splashMean)}</td><td>${pct(row.dripMean)}</td>` +
      `<td>${num(row.fitnessMean)} &plusmn; ${num(row.fitnessCi95)}</td>` +
      `<td>${pct(row.breakageRiskMean)}</td>`;
    tbody.appendChild(tr);
  }
  $("effect-size").textContent =
    `Effect size vs. best baseline on retained fraction (Cohen's d): ` +
    `chunky d = ${num(holdout.effectSizeVsBestBaseline.chunky)} vs. ${holdout.bestBaselineName.chunky}; ` +
    `smooth d = ${num(holdout.effectSizeVsBestBaseline.smooth)} vs. ${holdout.bestBaselineName.smooth}. ` +
    `Positive d means the champion retained more under the model.`;
}

function updateChampionPanel(): void {
  if (!champion) return;
  $("champion-params").textContent =
    `${champion.name} (generation ${champion.generation + 1}, training fitness ${num(champion.fitness)})\n` +
    JSON.stringify(champion.params, null, 2);
}

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

async function evaluateBaselines(): Promise<void> {
  const settings = readSettings();
  const seeds = Array.from({ length: 12 }, (_, i) => hashSeed(settings.seed, "baseline-check", i));
  leaderboard = BASELINES.map((b) =>
    evaluateCandidate(b.name, b.params, seeds, {
      salsa: settings.salsa,
      cohesionScale: settings.cohesionScale,
      shakeIntensity: settings.shakeIntensity,
    }),
  ).sort((a, b) => b.fitness - a.fitness);
  renderLeaderboard();
  const scoop = leaderboard.find((c) => c.name === "Commercial scoop");
  const triangle = leaderboard.find((c) => c.name === "Flat triangle");
  if (scoop && triangle) {
    setStatus(
      `Controls (${settings.salsa}, 12 trials each): scoop retained ${pct(scoop.metrics.retainedFrac)}, ` +
        `flat triangle ${pct(triangle.metrics.retainedFrac)}. ` +
        (scoop.metrics.retainedFrac > triangle.metrics.retainedFrac
          ? "Baseline ordering is sensible; evolution may proceed."
          : "Warning: baseline ordering is not sensible under these settings."),
    );
  }
}

async function runEvolutionAction(): Promise<void> {
  const settings = readSettings();
  lastEvolutionSettings = settings;
  control.cancelled = false;
  control.paused = false;
  history = [];
  holdout = null;
  $("results-panel").hidden = true;
  drawChart();

  const runBtn = $<HTMLButtonElement>("run-evolution");
  const pauseBtn = $<HTMLButtonElement>("pause-evolution");
  const cancelBtn = $<HTMLButtonElement>("cancel-evolution");
  runBtn.disabled = true;
  pauseBtn.disabled = false;
  cancelBtn.disabled = false;
  pauseBtn.textContent = "Pause";

  try {
    const result = await runEvolution(
      {
        seed: settings.seed,
        populationSize: settings.populationSize,
        generations: settings.generations,
        trialsPerCandidate: settings.trialsPerCandidate,
        salsa: settings.salsa,
        cohesionScale: settings.cohesionScale,
        shakeIntensity: settings.shakeIntensity,
      },
      {
        control,
        onProgress: (message) => setStatus(message),
        onGeneration: (record) => {
          history.push(record);
          leaderboard = record.leaderboard;
          renderLeaderboard();
          drawChart();
          setStatus(
            `Generation ${record.generation + 1}: best fitness ${num(record.bestFitness)} ` +
              `(${record.bestName}), population mean ${num(record.meanFitness)}.`,
          );
        },
      },
    );
    champion = result.champion;
    updateChampionPanel();
    renderLeaderboard();
    const choice = { name: `Champion (${champion.name})`, params: champion.params };
    replayChoices = [choice, ...BASELINES.map((b) => ({ name: b.name, params: b.params }))];
    setReplay(choice);
    setStatus(
      control.cancelled
        ? `Evolution cancelled. Best so far: ${champion.name}, fitness ${num(champion.fitness)}.`
        : `Evolution complete. Champion: ${champion.name}, training fitness ${num(champion.fitness)}. ` +
            `Run the holdout final evaluation before believing it.`,
    );
  } finally {
    runBtn.disabled = false;
    pauseBtn.disabled = true;
    cancelBtn.disabled = true;
  }
}

async function runHoldoutAction(): Promise<void> {
  // Scientific hygiene: the holdout evaluation must use the same seed,
  // cohesion, and shake the champion was evolved under, not whatever the
  // sliders happen to say now. (Training salsa is the one deliberate
  // exception: holdout always tests both salsas.)
  const settings = champion && lastEvolutionSettings ? lastEvolutionSettings : readSettings();
  const contender = champion
    ? { name: champion.name, params: champion.params }
    : { name: "Commercial scoop (no evolution run)", params: BASELINES[2].params };
  const btn = $<HTMLButtonElement>("run-holdout");
  btn.disabled = true;
  try {
    holdout = await runHoldoutEvaluation(contender, {
      seed: settings.seed,
      trialsPerCandidate: 120,
      cohesionScale: settings.cohesionScale,
      shakeIntensity: settings.shakeIntensity,
      onProgress: (message) => setStatus(message),
    });
    renderHoldout();
    setStatus("Holdout final evaluation complete. Table 2 is the result; Table 1 was training.");
  } finally {
    btn.disabled = false;
  }
}

function championOrScoop(): ReplayChoice {
  return champion
    ? { name: "champion-chip", params: champion.params }
    : { name: "commercial-scoop", params: BASELINES[2].params };
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

$("anti-cheese").innerHTML = ANTI_CHEESE_RULES.map((rule) => `<li>${rule}</li>`).join("");

$<HTMLSelectElement>("replay-select").addEventListener("change", (event) => {
  const idx = Number((event.target as HTMLSelectElement).value);
  if (replayChoices[idx]) setReplay(replayChoices[idx]);
});
$("replay-toggle").addEventListener("click", () => {
  replayPlaying = !replayPlaying;
  $("replay-toggle").textContent = replayPlaying ? "Pause replay" : "Play replay";
});
$<HTMLSelectElement>("color-mode-select").addEventListener("change", (event) => {
  realisticColors = (event.target as HTMLSelectElement).value === "realistic";
  applyParticleColors();
});
$("replay-restart").addEventListener("click", () => {
  frameFloat = 0;
  replayPlaying = true;
  $("replay-toggle").textContent = "Pause replay";
});

$("run-evolution").addEventListener("click", () => void runEvolutionAction());
$("pause-evolution").addEventListener("click", () => {
  control.paused = !control.paused;
  $("pause-evolution").textContent = control.paused ? "Resume" : "Pause";
  setStatus(control.paused ? "Evolution paused." : "Evolution resumed.");
});
$("cancel-evolution").addEventListener("click", () => {
  control.cancelled = true;
  control.paused = false;
  setStatus("Cancelling evolution after the current candidate.");
});
$("run-holdout").addEventListener("click", () => void runHoldoutAction());

for (const [inputId, labelId] of [
  ["cohesion-input", "cohesion-value"],
  ["shake-input", "shake-value"],
] as const) {
  $<HTMLInputElement>(inputId).addEventListener("input", (event) => {
    $(labelId).textContent = num(Number((event.target as HTMLInputElement).value));
  });
  $<HTMLInputElement>(inputId).addEventListener("change", () => setReplay(currentReplay));
}
$<HTMLSelectElement>("salsa-select").addEventListener("change", () => {
  void evaluateBaselines();
  setReplay(currentReplay);
});

$("export-json").addEventListener("click", () => {
  const settings = readSettings();
  download(
    "chip-geometry-results.json",
    JSON.stringify(
      {
        title: "Optimal Chip Geometry for Salsa Retention",
        settings,
        evolutionSettings: lastEvolutionSettings,
        champion,
        history: history.map((h) => ({
          generation: h.generation,
          bestFitness: h.bestFitness,
          meanFitness: h.meanFitness,
          medianFitness: h.medianFitness,
          bestName: h.bestName,
        })),
        leaderboard,
        holdout: holdout
          ? {
              ...holdout,
              rows: holdout.rows.map(({ retainedSamples, fitnessSamples, ...row }) => row),
            }
          : null,
      },
      null,
      2,
    ),
    "application/json",
  );
});
$("export-csv").addEventListener("click", () =>
  download("chip-leaderboard.csv", leaderboardToCSV(leaderboard), "text/csv"),
);
$("export-holdout-csv").addEventListener("click", () => {
  if (!holdout) {
    setStatus("Run the holdout final evaluation first; there is nothing honest to export yet.");
    return;
  }
  download("chip-holdout.csv", holdoutToCSV(holdout), "text/csv");
});
$("export-obj").addEventListener("click", () => {
  const c = championOrScoop();
  download(`${c.name}.obj`, chipToOBJ(c.params, c.name));
});
$("export-stl").addEventListener("click", () => {
  const c = championOrScoop();
  download(`${c.name}.stl`, chipToSTL(c.params, c.name));
});

// Initial state: controls first, then the scoop replay.
drawChart();
void evaluateBaselines().then(() => setReplay(replayChoices[2]));
