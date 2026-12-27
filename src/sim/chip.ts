import { clamp, smoothstep } from "./rng";

/**
 * Parametric tortilla chip.
 *
 * The outline is a radial-harmonic curve r(theta) = R * f(theta), where
 * f(theta) = 1 + h2*cos(2t) + h3*cos(3t) + h4*cos(4t), stretched by an
 * aspect ratio. R is renormalised for every candidate so the plan-view area
 * is (to numerical precision) the same pi * R0^2 for every chip, baselines
 * included: evolution cannot win by simply being a bigger chip.
 *
 * The surface is a heightfield over the outline: a parabolic cup whose
 * centre may be offset toward one edge, plus a smoothstep rim near the
 * boundary. Height is a function of normalised radius rho in [0, 1].
 *
 * Units are toy units: nominal chip radius R0 = 1 (call it ~3 cm if it helps
 * you sleep). All constraint limits below are in these units.
 */

export interface ChipParams {
  /** 2nd outline harmonic: ovalness / elongation. */
  harm2: number;
  /** 3rd outline harmonic: triangularity. */
  harm3: number;
  /** 4th outline harmonic: squareness. */
  harm4: number;
  /** Depth of the concave cup below the chip plane. */
  cupDepth: number;
  /** Height of the raised rim above the chip plane. */
  rimHeight: number;
  /** Rim width as a fraction of normalised radius. */
  rimWidth: number;
  /** Chip thickness. */
  thickness: number;
  /** Surface friction coefficient (capped at a plausible tortilla value). */
  friction: number;
  /** Aspect ratio (width / depth of the outline, area-preserving). */
  aspect: number;
  /** Cup centre offset along the scoop axis (-1 = leading edge, +1 = trailing). */
  cupOffset: number;
}

export type GeneKey = keyof ChipParams;

export interface GeneDef {
  key: GeneKey;
  min: number;
  max: number;
  label: string;
}

export const GENE_DEFS: GeneDef[] = [
  { key: "harm2", min: -0.35, max: 0.35, label: "Outline harmonic 2 (oval)" },
  { key: "harm3", min: -0.35, max: 0.35, label: "Outline harmonic 3 (triangle)" },
  { key: "harm4", min: -0.25, max: 0.25, label: "Outline harmonic 4 (square)" },
  { key: "cupDepth", min: 0, max: 0.38, label: "Cup depth" },
  { key: "rimHeight", min: 0, max: 0.3, label: "Rim height" },
  { key: "rimWidth", min: 0.08, max: 0.4, label: "Rim width" },
  { key: "thickness", min: 0.025, max: 0.09, label: "Thickness" },
  { key: "friction", min: 0.2, max: 1.0, label: "Surface friction" },
  { key: "aspect", min: 0.72, max: 1.4, label: "Aspect ratio" },
  { key: "cupOffset", min: -0.4, max: 0.4, label: "Cup offset" },
];

/** Anti-cheese limits. Enforced by validateChip; listed verbatim in the UI. */
export const CONSTRAINTS = {
  nominalRadius: 1,
  /** Plan-view area is renormalised to pi * nominalRadius^2 for everyone. */
  targetArea: Math.PI,
  /** Maximum bite-size dimension (largest outline diameter). */
  maxDiameter: 2.85,
  maxCupDepth: 0.38,
  maxRimHeight: 0.3,
  /** Rim slope cap: a near-vertical wall is a ladle, not a chip. */
  maxRimSlope: 2.0,
  minThickness: 0.025,
  maxThickness: 0.09,
  /** No glue, no Velcro. */
  maxFriction: 1.0,
  /** Outline must stay star-convex and manufacturable. */
  minOutlineFactor: 0.45,
  maxOutlineFactor: 1.5,
  maxOutlineSlope: 1.9,
} as const;

export const ANTI_CHEESE_RULES: string[] = [
  "Fixed area/mass budget: every candidate (baselines included) is renormalised to the same plan-view area, and thickness above the budget is penalised in fitness.",
  "Maximum bite-size dimensions: the largest outline diameter may not exceed 2.85 nominal radii.",
  `Maximum cup depth (${CONSTRAINTS.maxCupDepth}) and rim height (${CONSTRAINTS.maxRimHeight}), with a rim-slope cap: it must remain a chip, not a bowl, spoon, or ladle.`,
  `Minimum thickness (${CONSTRAINTS.minThickness}); friction capped at ${CONSTRAINTS.maxFriction}, a plausible tortilla value. No glue, no Velcro.`,
  "No self-intersecting or non-manufacturable geometry: outlines that pinch, spike, or fold are rejected, not scored.",
];

export interface Baseline {
  id: string;
  name: string;
  description: string;
  params: ChipParams;
}

export const BASELINES: Baseline[] = [
  {
    id: "flat-triangle",
    name: "Flat triangle",
    description: "Control A. The standard triangular tortilla chip, modelled with a strong 3rd harmonic and no cup or rim.",
    params: {
      harm2: 0, harm3: 0.32, harm4: 0, cupDepth: 0, rimHeight: 0,
      rimWidth: 0.2, thickness: 0.04, friction: 0.55, aspect: 1, cupOffset: 0,
    },
  },
  {
    id: "flat-round",
    name: "Flat round",
    description: "Control B. A flat circular chip. No cup, no rim, no excuses.",
    params: {
      harm2: 0, harm3: 0, harm4: 0, cupDepth: 0, rimHeight: 0,
      rimWidth: 0.2, thickness: 0.04, friction: 0.55, aspect: 1, cupOffset: 0,
    },
  },
  {
    id: "scoop",
    name: "Commercial scoop",
    description: "Control C. A commercial-style scoop chip: deep cup, raised rim, slightly thicker shell.",
    params: {
      harm2: 0.05, harm3: 0, harm4: 0.04, cupDepth: 0.3, rimHeight: 0.22,
      rimWidth: 0.22, thickness: 0.05, friction: 0.6, aspect: 1.05, cupOffset: 0,
    },
  },
];

export function outlineFactor(p: ChipParams, theta: number): number {
  return (
    1 +
    p.harm2 * Math.cos(2 * theta) +
    p.harm3 * Math.cos(3 * theta) +
    p.harm4 * Math.cos(4 * theta)
  );
}

const OUTLINE_SAMPLES = 256;

/**
 * A chip with precomputed outline table and area renormalisation, so the
 * particle sim can query radius/height cheaply and identically everywhere.
 */
export class ChipModel {
  readonly params: ChipParams;
  /** Area-renormalised nominal radius. */
  readonly radius: number;
  readonly area: number;
  readonly maxDiameter: number;
  private readonly outline: Float64Array;

  constructor(params: ChipParams) {
    this.params = { ...params };
    this.outline = new Float64Array(OUTLINE_SAMPLES);
    let meanF2 = 0;
    let maxR = 0;
    const sqrtAspect = Math.sqrt(params.aspect);
    for (let i = 0; i < OUTLINE_SAMPLES; i++) {
      const theta = (i / OUTLINE_SAMPLES) * Math.PI * 2;
      const f = outlineFactor(params, theta);
      this.outline[i] = f;
      meanF2 += f * f;
      // Physical radius in direction theta, including aspect stretch.
      const stretch = Math.sqrt(
        (Math.cos(theta) * sqrtAspect) ** 2 + (Math.sin(theta) / sqrtAspect) ** 2,
      );
      maxR = Math.max(maxR, f * stretch);
    }
    meanF2 /= OUTLINE_SAMPLES;
    this.radius = CONSTRAINTS.nominalRadius / Math.sqrt(meanF2);
    this.area = Math.PI * this.radius * this.radius * meanF2;
    this.maxDiameter = 2 * this.radius * maxR;
  }

  private outlineAt(theta: number): number {
    let t = theta % (Math.PI * 2);
    if (t < 0) t += Math.PI * 2;
    const idx = Math.floor((t / (Math.PI * 2)) * OUTLINE_SAMPLES) % OUTLINE_SAMPLES;
    return this.outline[idx];
  }

  /**
   * Normalised coordinates for a point (u, v) in chip space.
   * rho <= 1 means inside the outline. qx/qy are aspect-corrected
   * coordinates in units of the renormalised radius.
   */
  normalised(u: number, v: number): { rho: number; theta: number; qx: number; qy: number } {
    const sqrtAspect = Math.sqrt(this.params.aspect);
    const qx = u / (this.radius * sqrtAspect);
    const qy = (v * sqrtAspect) / this.radius;
    const rho0 = Math.sqrt(qx * qx + qy * qy);
    const theta = Math.atan2(qy, qx);
    const f = this.outlineAt(theta);
    return { rho: rho0 / Math.max(f, 1e-6), theta, qx, qy };
  }

  /** Surface height at normalised radius rho (cup + rim profile). */
  heightAtRho(rho: number, rhoCup: number): number {
    const p = this.params;
    const cup = -p.cupDepth * Math.max(0, 1 - rhoCup * rhoCup);
    const rimT = clamp((rho - (1 - p.rimWidth)) / p.rimWidth, 0, 1);
    const rim = p.rimHeight * smoothstep(rimT);
    return cup + rim;
  }

  /** d(height)/d(rho), the radial slope that retains or sheds salsa. */
  slopeAtRho(rho: number, rhoCup: number): number {
    const p = this.params;
    let slope = 0;
    if (rhoCup < 1) slope += 2 * p.cupDepth * rhoCup;
    const rimT = clamp((rho - (1 - p.rimWidth)) / p.rimWidth, 0, 1);
    if (rimT > 0 && rimT < 1) {
      slope += (p.rimHeight * 6 * rimT * (1 - rimT)) / p.rimWidth;
    }
    return slope;
  }

  /**
   * Full surface query at chip-space point (u, v). `floorHeight` is the cup
   * floor without the rim: salsa can sit inside the rim wall below rim-top
   * height, which a pure heightfield would otherwise treat as solid chip.
   */
  surface(u: number, v: number): {
    rho: number;
    height: number;
    floorHeight: number;
    dHdu: number;
    dHdv: number;
  } {
    const { rho, qx, qy } = this.normalised(u, v);
    const p = this.params;
    const dqCup = Math.sqrt(qx * qx + (qy - p.cupOffset) ** 2);
    const rho0 = Math.sqrt(qx * qx + qy * qy);
    const f = rho0 > 1e-9 ? rho0 / Math.max(rho, 1e-9) : 1;
    const rhoCup = dqCup / Math.max(f, 1e-6);
    const height = this.heightAtRho(rho, rhoCup);
    const floorHeight = -p.cupDepth * Math.max(0, 1 - rhoCup * rhoCup);
    const slope = this.slopeAtRho(rho, rhoCup);
    const dist = Math.sqrt(u * u + v * v);
    // Radial gradient in chip space (harmonic derivative neglected: it is a
    // second-order effect next to cup/rim slope, and neglecting it keeps the
    // model honest about what drives retention).
    const scale = dist > 1e-6 ? slope / (this.radius * Math.max(f, 1e-6) * dist) : 0;
    return { rho, height, floorHeight, dHdu: u * scale, dHdv: v * scale };
  }

  /** Outline point at angle theta, scaled to normalised radius rho. */
  outlinePoint(theta: number, rho: number): { u: number; v: number; height: number } {
    const p = this.params;
    const sqrtAspect = Math.sqrt(p.aspect);
    const f = outlineFactor(p, theta);
    const qx = Math.cos(theta) * f * rho;
    const qy = Math.sin(theta) * f * rho;
    const u = qx * this.radius * sqrtAspect;
    const v = (qy * this.radius) / sqrtAspect;
    const rhoCup = Math.sqrt(qx * qx + (qy - p.cupOffset) ** 2) / Math.max(f, 1e-6);
    return { u, v, height: this.heightAtRho(rho, rhoCup) };
  }
}

export interface ValidationResult {
  valid: boolean;
  errors: string[];
}

/**
 * Anti-cheese constraint checks. Invalid candidates are rejected outright
 * (fitness -Infinity in the GA), never scored.
 */
export function validateChip(p: ChipParams): ValidationResult {
  const errors: string[] = [];
  for (const def of GENE_DEFS) {
    const value = p[def.key];
    if (!Number.isFinite(value)) errors.push(`${def.label} is not finite`);
    else if (value < def.min - 1e-9 || value > def.max + 1e-9) {
      errors.push(`${def.label} ${value.toFixed(3)} outside [${def.min}, ${def.max}]`);
    }
  }
  if (p.cupDepth > CONSTRAINTS.maxCupDepth) {
    errors.push(`Cup depth ${p.cupDepth.toFixed(3)} exceeds ${CONSTRAINTS.maxCupDepth}: that is a bowl.`);
  }
  if (p.rimHeight > CONSTRAINTS.maxRimHeight) {
    errors.push(`Rim height ${p.rimHeight.toFixed(3)} exceeds ${CONSTRAINTS.maxRimHeight}: that is a ladle.`);
  }
  if (p.rimWidth > 0 && p.rimHeight / p.rimWidth > CONSTRAINTS.maxRimSlope) {
    errors.push(
      `Rim slope ${(p.rimHeight / p.rimWidth).toFixed(2)} exceeds ${CONSTRAINTS.maxRimSlope}: near-vertical walls are not manufacturable as a chip.`,
    );
  }
  if (p.thickness < CONSTRAINTS.minThickness) {
    errors.push(`Thickness ${p.thickness.toFixed(3)} below minimum ${CONSTRAINTS.minThickness}.`);
  }
  if (p.friction > CONSTRAINTS.maxFriction) {
    errors.push(`Friction ${p.friction.toFixed(2)} exceeds ${CONSTRAINTS.maxFriction}: no glue, no Velcro.`);
  }

  let minF = Infinity;
  let maxF = -Infinity;
  let maxSlope = 0;
  for (let i = 0; i < 360; i++) {
    const theta = (i / 360) * Math.PI * 2;
    const f = outlineFactor(p, theta);
    minF = Math.min(minF, f);
    maxF = Math.max(maxF, f);
    const df =
      -2 * p.harm2 * Math.sin(2 * theta) -
      3 * p.harm3 * Math.sin(3 * theta) -
      4 * p.harm4 * Math.sin(4 * theta);
    maxSlope = Math.max(maxSlope, Math.abs(df));
  }
  if (minF < CONSTRAINTS.minOutlineFactor) {
    errors.push(`Outline pinches to ${minF.toFixed(2)} of nominal radius: self-intersecting / non-manufacturable.`);
  }
  if (maxF > CONSTRAINTS.maxOutlineFactor) {
    errors.push(`Outline spikes to ${maxF.toFixed(2)} of nominal radius: non-manufacturable.`);
  }
  if (maxSlope > CONSTRAINTS.maxOutlineSlope) {
    errors.push(`Outline slope ${maxSlope.toFixed(2)} exceeds ${CONSTRAINTS.maxOutlineSlope}: outline folds back on itself.`);
  }

  if (errors.length === 0) {
    const model = new ChipModel(p);
    if (model.maxDiameter > CONSTRAINTS.maxDiameter) {
      errors.push(
        `Largest diameter ${model.maxDiameter.toFixed(2)} exceeds bite-size limit ${CONSTRAINTS.maxDiameter}.`,
      );
    }
    if (Math.abs(model.area - CONSTRAINTS.targetArea) > 0.05) {
      errors.push(`Area ${model.area.toFixed(3)} deviates from the fixed budget ${CONSTRAINTS.targetArea.toFixed(3)}.`);
    }
  }

  return { valid: errors.length === 0, errors };
}

export interface ChipGeometry {
  positions: Float32Array;
  indices: Uint32Array;
}

/**
 * Closed solid mesh (top surface, underside offset by thickness, edge skirt)
 * in chip space: x = u, y = v, z = height. Pure data, no three.js, so the
 * same geometry feeds the renderer and the OBJ/STL exporters.
 */
export function buildChipGeometry(p: ChipParams, rings = 26, sectors = 96): ChipGeometry {
  const model = new ChipModel(p);
  const positions: number[] = [];
  const indices: number[] = [];

  const addVertex = (u: number, v: number, z: number): number => {
    positions.push(u, v, z);
    return positions.length / 3 - 1;
  };

  // Top surface: centre vertex + polar rings.
  const centre = model.outlinePoint(0, 0);
  const topCentre = addVertex(0, 0, centre.height);
  const topRings: number[][] = [];
  for (let r = 1; r <= rings; r++) {
    const rho = r / rings;
    const ring: number[] = [];
    for (let s = 0; s < sectors; s++) {
      const theta = (s / sectors) * Math.PI * 2;
      const pt = model.outlinePoint(theta, rho);
      ring.push(addVertex(pt.u, pt.v, pt.height));
    }
    topRings.push(ring);
  }
  for (let s = 0; s < sectors; s++) {
    const next = (s + 1) % sectors;
    indices.push(topCentre, topRings[0][s], topRings[0][next]);
  }
  for (let r = 0; r < rings - 1; r++) {
    for (let s = 0; s < sectors; s++) {
      const next = (s + 1) % sectors;
      const a = topRings[r][s];
      const b = topRings[r][next];
      const c = topRings[r + 1][s];
      const d = topRings[r + 1][next];
      indices.push(a, c, b, b, c, d);
    }
  }

  // Underside: same polar grid, offset down by thickness, wound in reverse.
  const botCentre = addVertex(0, 0, centre.height - p.thickness);
  const botRings: number[][] = [];
  for (let r = 1; r <= rings; r++) {
    const rho = r / rings;
    const ring: number[] = [];
    for (let s = 0; s < sectors; s++) {
      const theta = (s / sectors) * Math.PI * 2;
      const pt = model.outlinePoint(theta, rho);
      ring.push(addVertex(pt.u, pt.v, pt.height - p.thickness));
    }
    botRings.push(ring);
  }
  for (let s = 0; s < sectors; s++) {
    const next = (s + 1) % sectors;
    indices.push(botCentre, botRings[0][next], botRings[0][s]);
  }
  for (let r = 0; r < rings - 1; r++) {
    for (let s = 0; s < sectors; s++) {
      const next = (s + 1) % sectors;
      const a = botRings[r][s];
      const b = botRings[r][next];
      const c = botRings[r + 1][s];
      const d = botRings[r + 1][next];
      indices.push(a, b, c, b, d, c);
    }
  }

  // Edge skirt between outer rings.
  const topOuter = topRings[rings - 1];
  const botOuter = botRings[rings - 1];
  for (let s = 0; s < sectors; s++) {
    const next = (s + 1) % sectors;
    indices.push(topOuter[s], botOuter[s], topOuter[next]);
    indices.push(topOuter[next], botOuter[s], botOuter[next]);
  }

  return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}
