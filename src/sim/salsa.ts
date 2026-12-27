import { ChipModel, validateChip, type ChipParams } from "./chip";
import { clamp, hashSeed, lerp, mulberry32, smoothstep } from "./rng";

/**
 * Particle salsa + the fixed scoop maneuver.
 *
 * Salsa is a few hundred particles. Particles resting in the bowl are
 * effectively viscous: they do not flow until the chip interacts with them.
 * During the dip, particles above the chip surface (and below the salsa
 * surface) are captured onto the chip; particles the chip body displaces are
 * pushed aside and may splash out of the bowl. Captured particles then slide
 * on the chip heightfield under gravity (through the world-height gradient),
 * surface friction, viscosity damping, neighbour cohesion/repulsion, and the
 * standardized shake. Particles that cross the outline after the dip are
 * dripped; particles still aboard at the end are retained.
 *
 * The maneuver is identical for every chip. Only the chip changes.
 */

export type SalsaKind = "chunky" | "smooth";

export interface SalsaPreset {
  kind: SalsaKind;
  label: string;
  particleCount: number;
  particleRadius: number;
  /** Neighbour attraction strength. */
  cohesion: number;
  /** Flow resistance: damping + static-friction bonus. */
  viscosity: number;
}

export const SALSA_PRESETS: Record<SalsaKind, SalsaPreset> = {
  chunky: {
    kind: "chunky",
    label: "Chunky (large particles, low cohesion)",
    particleCount: 230,
    particleRadius: 0.08,
    cohesion: 0.55,
    viscosity: 0.75,
  },
  smooth: {
    kind: "smooth",
    label: "Smooth (small particles, high cohesion)",
    particleCount: 300,
    particleRadius: 0.055,
    cohesion: 1.25,
    viscosity: 1.7,
  },
};

export interface SimOptions {
  seed: number;
  salsa: SalsaKind;
  /** Multiplier on preset cohesion (UI slider). */
  cohesionScale?: number;
  /** Multiplier on the standardized shake (UI slider). 1 = walk to couch. */
  shakeIntensity?: number;
  /** Record replay frames (positions + pose). Off for batch evaluation. */
  record?: boolean;
}

export interface TrialMetrics {
  valid: boolean;
  errors: string[];
  particleCount: number;
  captured: number;
  retained: number;
  splashed: number;
  dripped: number;
  inBowl: number;
  retainedFrac: number;
  splashFrac: number;
  dripFrac: number;
  /** Peak bending-stress proxy (dimensionless; ~1 = worrying). */
  breakageStress: number;
  /** Logistic breakage-risk proxy in [0, 1]. */
  breakageRisk: number;
  /** Composite fitness: roughly retained particles minus penalties. */
  fitness: number;
  /** Diagnostics: how the load was gained and lost during the dip. */
  captureEvents: number;
  spillEvents: number;
  dipSlideOffEvents: number;
  displacedEvents: number;
}

export type ParticleFate = "retained" | "splashed" | "dripped" | "inBowl";

export interface ReplayFrame {
  t: number;
  chipPos: [number, number, number];
  tilt: number;
  roll: number;
  /** World-space particle positions, xyz interleaved. */
  positions: Float32Array;
}

export interface TrialResult {
  metrics: TrialMetrics;
  /** Final fate per particle (index-aligned with frames). */
  fates: ParticleFate[];
  frames: ReplayFrame[];
}

export const BOWL = {
  radius: 1.55,
  rimZ: 0.18,
  bottomZ: -0.62,
  salsaTopZ: 0,
  salsaRadius: 1.3,
} as const;

export function bowlSurfaceZ(r: number): number {
  const t = clamp(r / BOWL.radius, 0, 1);
  return BOWL.bottomZ + (BOWL.rimZ - BOWL.bottomZ) * t * t;
}

export interface ChipPose {
  pos: [number, number, number];
  /** Rotation about x: positive raises the trailing (+v) edge. */
  tilt: number;
  /** Rotation about y. */
  roll: number;
}

interface Keyframe {
  t: number;
  pos: [number, number, number];
  tilt: number;
}

export const TRIAL_DURATION = 5.0;
const DIP_END = 1.9;
const SHAKE_START = 3.0;
const SHAKE_END = 4.2;

const KEYFRAMES: Keyframe[] = [
  { t: 0.0, pos: [0, -0.55, 1.05], tilt: 0.5 },
  { t: 1.1, pos: [0, -0.1, -0.18], tilt: 0.38 },
  { t: 1.7, pos: [0, 0.16, -0.02], tilt: 0.12 },
  { t: 2.6, pos: [0, 0.25, 1.15], tilt: 0.26 },
  { t: 5.0, pos: [0, 0.25, 1.15], tilt: 0.22 },
];

/** The fixed scoop maneuver: dip, sweep, lift, transport tilt, shake, hold. */
export function poseAt(t: number, shakeIntensity = 1): ChipPose {
  let a = KEYFRAMES[0];
  let b = KEYFRAMES[KEYFRAMES.length - 1];
  for (let i = 0; i < KEYFRAMES.length - 1; i++) {
    if (t >= KEYFRAMES[i].t && t <= KEYFRAMES[i + 1].t) {
      a = KEYFRAMES[i];
      b = KEYFRAMES[i + 1];
      break;
    }
  }
  const span = Math.max(b.t - a.t, 1e-9);
  const s = smoothstep((t - a.t) / span);
  const pos: [number, number, number] = [
    lerp(a.pos[0], b.pos[0], s),
    lerp(a.pos[1], b.pos[1], s),
    lerp(a.pos[2], b.pos[2], s),
  ];
  let tilt = lerp(a.tilt, b.tilt, s);
  let roll = 0;

  if (t >= SHAKE_START && t <= SHAKE_END) {
    const phase = (t - SHAKE_START) / (SHAKE_END - SHAKE_START);
    const envelope = Math.sin(Math.PI * phase);
    const w = 2 * Math.PI * 2.2 * (t - SHAKE_START);
    pos[0] += 0.07 * shakeIntensity * envelope * Math.sin(w);
    pos[2] += 0.045 * shakeIntensity * envelope * Math.abs(Math.sin(w));
    tilt += 0.07 * shakeIntensity * envelope * Math.sin(w + 1.1);
    roll += 0.09 * shakeIntensity * envelope * Math.sin(w + 0.4);
  }
  return { pos, tilt, roll };
}

type ParticleState = "inBowl" | "onChip" | "ballistic" | "gone";

interface Particle {
  state: ParticleState;
  fate: ParticleFate | null;
  /** World position (inBowl / ballistic). */
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  /** Chip-space position and velocity (onChip). */
  u: number;
  v: number;
  vu: number;
  vv: number;
  /** Height of this particle's layer above the chip surface. */
  layer: number;
  /** Pre-assigned deterministic jitter direction for splash impulses. */
  jitter: number;
  displacedAt: number;
  captureCooldownUntil: number;
}

const DT = 1 / 60;
const G_SLIDE = 2.2;
const G_BALLISTIC = 5.5;

export function runTrial(params: ChipParams, options: SimOptions): TrialResult {
  const preset = SALSA_PRESETS[options.salsa];
  const cohesionScale = options.cohesionScale ?? 1;
  const shakeIntensity = options.shakeIntensity ?? 1;
  const validation = validateChip(params);
  if (!validation.valid) {
    return {
      metrics: {
        valid: false,
        errors: validation.errors,
        particleCount: preset.particleCount,
        captured: 0, retained: 0, splashed: 0, dripped: 0, inBowl: 0,
        retainedFrac: 0, splashFrac: 0, dripFrac: 0,
        breakageStress: 0, breakageRisk: 1, fitness: -999,
        captureEvents: 0, spillEvents: 0, dipSlideOffEvents: 0, displacedEvents: 0,
      },
      fates: [],
      frames: [],
    };
  }

  const chip = new ChipModel(params);
  const rng = mulberry32(hashSeed(options.seed, options.salsa));
  const n = preset.particleCount;
  const particles: Particle[] = [];
  for (let i = 0; i < n; i++) {
    const r = BOWL.salsaRadius * Math.sqrt(rng());
    const theta = rng() * Math.PI * 2;
    const bottom = bowlSurfaceZ(r) + preset.particleRadius;
    const top = BOWL.salsaTopZ - preset.particleRadius * 0.4;
    const z = lerp(bottom, Math.max(top, bottom), Math.pow(rng(), 0.85));
    particles.push({
      state: "inBowl",
      fate: null,
      x: r * Math.cos(theta),
      y: r * Math.sin(theta),
      z,
      vx: 0, vy: 0, vz: 0,
      u: 0, v: 0, vu: 0, vv: 0,
      layer: preset.particleRadius,
      jitter: rng() * Math.PI * 2,
      displacedAt: -10,
      captureCooldownUntil: 0,
    });
  }

  let captured = 0;
  let captureEvents = 0;
  let spillEvents = 0;
  let dipSlideOffEvents = 0;
  let displacedEvents = 0;
  const frames: ReplayFrame[] = [];
  const steps = Math.round(TRIAL_DURATION / DT);
  const grid = new Map<number, number[]>();

  const worldFromChip = (pose: ChipPose, u: number, v: number, w: number): [number, number, number] => {
    // Roll about y, then tilt about x.
    const x1 = u * Math.cos(pose.roll) + w * Math.sin(pose.roll);
    const w1 = -u * Math.sin(pose.roll) + w * Math.cos(pose.roll);
    const y2 = v * Math.cos(pose.tilt) - w1 * Math.sin(pose.tilt);
    const z2 = v * Math.sin(pose.tilt) + w1 * Math.cos(pose.tilt);
    return [pose.pos[0] + x1, pose.pos[1] + y2, pose.pos[2] + z2];
  };

  for (let step = 0; step <= steps; step++) {
    const t = step * DT;
    const pose = poseAt(t, shakeIntensity);
    const cosT = Math.cos(pose.tilt);
    const sinT = Math.sin(pose.tilt);

    // --- Interaction between the chip and salsa still in the bowl. ---
    if (t >= 0.45 && t <= DIP_END) {
      for (const p of particles) {
        if (p.state !== "inBowl" || t < p.captureCooldownUntil) continue;
        const dx = p.x - pose.pos[0];
        const dy = p.y - pose.pos[1];
        const dz = p.z - pose.pos[2];
        const u = dx;
        const v = cosT * dy + sinT * dz;
        const w = -sinT * dy + cosT * dz;
        const surf = chip.surface(u, v);
        if (surf.rho > 1.05) continue;
        if (surf.rho <= 0.99 && w >= surf.floorHeight - 0.02 && w <= surf.floorHeight + 0.52 && p.z <= 0.03) {
          // Captured: this particle is now riding the chip.
          p.state = "onChip";
          p.u = u;
          p.v = v;
          p.vu = 0;
          p.vv = 0;
          p.layer = clamp(w - surf.floorHeight, preset.particleRadius * 0.6, 0.52);
          captured++;
          captureEvents++;
        } else if (
          w < surf.height - 0.02 &&
          w > surf.height - 0.38 &&
          t - p.displacedAt > 0.8
        ) {
          // Displaced by the chip body: salsa flows around the chip, fastest
          // near the edge. Rough, deep, high-rimmed chips drag more salsa
          // with them and splash more.
          const radial = Math.sqrt(dx * dx + dy * dy) || 1;
          const push =
            (0.38 +
              0.9 * params.rimHeight +
              0.35 * params.cupDepth +
              0.25 * params.friction +
              0.12 * Math.sin(p.jitter)) *
            (0.35 + 0.85 * surf.rho) *
            // The downward dip squirts salsa up around the chip edge;
            // the slower sweep mostly lets it flow back.
            (t < 1.15 && surf.rho > 0.75 ? 1.7 : 1);
          p.state = "ballistic";
          displacedEvents++;
          p.displacedAt = t;
          p.vx = (dx / radial) * push + 0.18 * Math.cos(p.jitter);
          p.vy = (dy / radial) * push + 0.18 * Math.sin(p.jitter);
          p.vz = 0.8 * push;
        }
      }
    }

    // --- Particles riding the chip. ---
    const onChip: Particle[] = [];
    for (const p of particles) if (p.state === "onChip") onChip.push(p);

    if (onChip.length > 0) {
      // Neighbour cohesion/repulsion via a spatial hash in chip space.
      grid.clear();
      const cell = 0.22;
      for (let i = 0; i < onChip.length; i++) {
        const p = onChip[i];
        const key = Math.floor(p.u / cell) * 1000 + Math.floor(p.v / cell);
        const bucket = grid.get(key);
        if (bucket) bucket.push(i);
        else grid.set(key, [i]);
      }
      const cohesion = preset.cohesion * cohesionScale;
      const attractR = 0.26;
      const repelR = preset.particleRadius * 1.7;

      const shakePhase =
        t >= SHAKE_START && t <= SHAKE_END
          ? Math.sin(Math.PI * ((t - SHAKE_START) / (SHAKE_END - SHAKE_START)))
          : 0;
      const shakeW = 2 * Math.PI * 2.2 * Math.max(0, t - SHAKE_START);
      const pseudoAx = -1.4 * shakeIntensity * shakePhase * Math.sin(shakeW);
      const pseudoAy = -0.8 * shakeIntensity * shakePhase * Math.sin(shakeW + 1.1);

      for (let i = 0; i < onChip.length; i++) {
        const p = onChip[i];
        const surf = chip.surface(p.u, p.v);
        // World-height gradient: gravity pulls particles downhill.
        const gradU = surf.dHdu + Math.sin(pose.roll);
        const gradV = sinT + surf.dHdv * cosT;
        const layerFactor = 1 + 2.0 * p.layer;
        let ax = -G_SLIDE * gradU * layerFactor + pseudoAx;
        let ay = -G_SLIDE * gradV * layerFactor + pseudoAy;

        // Neighbour forces. Repulsion only acts within a layer: particles
        // stacked at different heights above the surface are not overlapping,
        // however close their (u, v) projections are.
        let nax = 0;
        let nay = 0;
        const cx = Math.floor(p.u / cell);
        const cy = Math.floor(p.v / cell);
        for (let gx = cx - 1; gx <= cx + 1; gx++) {
          for (let gy = cy - 1; gy <= cy + 1; gy++) {
            const bucket = grid.get(gx * 1000 + gy);
            if (!bucket) continue;
            for (const j of bucket) {
              if (j === i) continue;
              const q = onChip[j];
              const du = q.u - p.u;
              const dv = q.v - p.v;
              const d2 = du * du + dv * dv;
              if (d2 > attractR * attractR || d2 < 1e-9) continue;
              const d = Math.sqrt(d2);
              const layerGap = Math.abs(p.layer - q.layer);
              if (d < repelR && layerGap < preset.particleRadius * 1.2) {
                const push = (1.2 * (repelR - d)) / repelR;
                nax -= (du / d) * push;
                nay -= (dv / d) * push;
              } else {
                const pull =
                  cohesion * 2.4 * (1 - d / attractR) * Math.exp(-layerGap * 2);
                nax += (du / d) * pull * 0.35;
                nay += (dv / d) * pull * 0.35;
              }
            }
          }
        }

        const neighbourAccel = Math.sqrt(nax * nax + nay * nay);
        if (neighbourAccel > 1.5) {
          nax *= 1.5 / neighbourAccel;
          nay *= 1.5 / neighbourAccel;
        }
        ax += nax;
        ay += nay;

        // Static friction: a sufficiently grippy chip holds its load still.
        const speed = Math.sqrt(p.vu * p.vu + p.vv * p.vv);
        const accel = Math.sqrt(ax * ax + ay * ay);
        const staticLimit =
          (params.friction * (0.55 + 0.5 * preset.viscosity) * 1.9) / (1 + 3.0 * p.layer);
        if (speed < 0.035 && accel < staticLimit && t > DIP_END) {
          p.vu = 0;
          p.vv = 0;
        } else {
          p.vu += ax * DT;
          p.vv += ay * DT;
          const damping =
            0.7 + preset.viscosity * 1.05 + (params.friction * 2.4) / (1 + 3.0 * p.layer);
          const dampFactor = Math.exp(-damping * DT);
          p.vu *= dampFactor;
          p.vv *= dampFactor;
          // Coulomb friction opposes sliding outright; without it every
          // load creeps off every chip given enough transport time.
          const muKinetic =
            (params.friction * (0.75 + 0.55 * preset.viscosity)) / (1 + 2.2 * p.layer);
          const speedNow = Math.sqrt(p.vu * p.vu + p.vv * p.vv);
          const frictionStep = muKinetic * DT;
          if (speedNow <= frictionStep) {
            if (accel < staticLimit * 1.6) {
              p.vu = 0;
              p.vv = 0;
            }
          } else {
            const scale = (speedNow - frictionStep) / speedNow;
            p.vu *= scale;
            p.vv *= scale;
          }
          p.u += p.vu * DT;
          p.v += p.vv * DT;
        }

        // Thick loads settle toward a single layer as the trial proceeds.
        p.layer += (preset.particleRadius - p.layer) * Math.min(1, DT * (0.18 + preset.viscosity * 0.15));

        // Capacity spill during the dip/sweep (see above).
        if (t > 0.9 && t <= DIP_END) {
          const surfCap = chip.surface(p.u, p.v);
          const capacity = 0.16 + Math.max(0, params.rimHeight - surfCap.floorHeight);
          if (p.layer > capacity) {
            const [wx, wy, wz] = worldFromChip(pose, p.u, p.v, surfCap.floorHeight + p.layer);
            p.x = wx;
            p.y = wy;
            p.z = Math.min(wz, -0.02);
            p.state = "inBowl";
            p.vx = 0; p.vy = 0; p.vz = 0;
            p.captureCooldownUntil = t + 0.6;
            spillEvents++;
            captured = Math.max(0, captured - 1);
            continue;
          }
        }

        // Crossing the outline: back to the bowl during the dip, dripped after.
        const rho = chip.normalised(p.u, p.v).rho;
        if (rho > 1.0) {
          const surfNow = chip.surface(p.u, p.v);
          const [wx, wy, wz] = worldFromChip(pose, p.u, p.v, surfNow.floorHeight + p.layer);
          p.x = wx;
          p.y = wy;
          p.z = wz;
          if (t <= DIP_END) {
            dipSlideOffEvents++;
            p.state = "inBowl";
            p.vx = 0; p.vy = 0; p.vz = 0;
            captured = Math.max(0, captured - 1);
          } else {
            p.state = "ballistic";
            p.fate = "dripped";
            p.vx = p.vu;
            p.vy = p.vv * cosT;
            p.vz = p.vv * sinT - 0.1;
          }
        }
      }
    }

    // --- Ballistic particles (displaced, splashed, dripped). ---
    for (const p of particles) {
      if (p.state !== "ballistic") continue;
      p.vz -= G_BALLISTIC * DT;
      p.x += p.vx * DT;
      p.y += p.vy * DT;
      p.z += p.vz * DT;
      const r = Math.sqrt(p.x * p.x + p.y * p.y);
      if (!p.fate && r > BOWL.radius - 0.1 && p.z > -0.35) {
        p.fate = "splashed";
        p.state = "gone";
        continue;
      }
      const floor = r < BOWL.radius ? bowlSurfaceZ(r) + preset.particleRadius : -1.4;
      if (p.z <= floor) {
        p.z = floor;
        if (p.fate) {
          p.state = "gone";
        } else if (Math.abs(p.vz) > 0.9 && r < BOWL.radius) {
          p.vz = -p.vz * 0.25;
          p.vx *= 0.6;
          p.vy *= 0.6;
        } else {
          p.state = "inBowl";
          p.vx = 0; p.vy = 0; p.vz = 0;
        }
      }
    }

    if (options.record && step % 3 === 0) {
      const positions = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const p = particles[i];
        if (p.state === "onChip") {
          const surf = chip.surface(p.u, p.v);
          const [wx, wy, wz] = worldFromChip(pose, p.u, p.v, surf.floorHeight + p.layer);
          positions[i * 3] = wx;
          positions[i * 3 + 1] = wy;
          positions[i * 3 + 2] = wz;
        } else {
          positions[i * 3] = p.x;
          positions[i * 3 + 1] = p.y;
          positions[i * 3 + 2] = p.z;
        }
      }
      frames.push({ t, chipPos: [...pose.pos], tilt: pose.tilt, roll: pose.roll, positions });
    }
  }

  let retained = 0;
  let splashed = 0;
  let dripped = 0;
  let inBowl = 0;
  const fates: ParticleFate[] = particles.map((p) => {
    if (p.state === "onChip") {
      retained++;
      return "retained";
    }
    if (p.fate === "splashed") {
      splashed++;
      return "splashed";
    }
    if (p.fate === "dripped") {
      dripped++;
      return "dripped";
    }
    inBowl++;
    return "inBowl";
  });

  const capturedFrac = captured / n;
  const rimSharpness = Math.max(0, params.rimHeight / Math.max(params.rimWidth, 1e-6) - 0.8);
  const breakageStress =
    (2.6 * capturedFrac * Math.pow(0.045 / params.thickness, 2) * (1 + 0.35 * shakeIntensity)) /
    (1 + 2.2 * params.cupDepth + 1.4 * params.rimHeight) *
    (1 + 0.55 * rimSharpness);
  const breakageRisk = 1 / (1 + Math.exp(-(breakageStress - 1) * 4));
  const massPenalty = 18 * Math.max(0, params.thickness - 0.055) / 0.035;
  const roughnessPenalty = 4 * Math.max(0, params.friction - 0.6) / 0.4;

  const retainedFrac = retained / n;
  const splashFrac = splashed / n;
  const dripFrac = dripped / n;
  const fitness =
    240 * retainedFrac - 90 * splashFrac - 70 * dripFrac - 12 * breakageRisk - massPenalty - roughnessPenalty;

  return {
    metrics: {
      valid: true,
      errors: [],
      particleCount: n,
      captured,
      retained,
      splashed,
      dripped,
      inBowl,
      retainedFrac,
      splashFrac,
      dripFrac,
      breakageStress,
      breakageRisk,
      fitness,
      captureEvents,
      spillEvents,
      dipSlideOffEvents,
      displacedEvents,
    },
    fates,
    frames,
  };
}
