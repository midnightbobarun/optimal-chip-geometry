import { BASELINES, GENE_DEFS, validateChip, type ChipParams } from "./chip";
import { runTrial, type SalsaKind, type TrialMetrics } from "./salsa";
import { clamp, gaussian, hashSeed, mulberry32, type Rng } from "./rng";

/**
 * Genetic algorithm over chip parameters, plus batch evaluation and the
 * holdout final evaluation. Fitness is always a mean over several seeded
 * trials, so a candidate cannot win on one lucky bowl of salsa.
 */

export interface Candidate {
  id: string;
  name: string;
  params: ChipParams;
  valid: boolean;
  /** Mean composite fitness over evaluation trials. -999 if invalid. */
  fitness: number;
  /** Mean metrics over evaluation trials. */
  metrics: TrialMetrics;
  generation: number;
}

export interface EvalSettings {
  salsa: SalsaKind;
  cohesionScale?: number;
  shakeIntensity?: number;
}

export function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

export function sd(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1));
}

/** 95% confidence interval half-width for a mean. */
export function ci95(xs: number[]): number {
  if (xs.length < 2) return 0;
  return (1.96 * sd(xs)) / Math.sqrt(xs.length);
}

/** Cohen's d effect size of a vs b. */
export function cohensD(a: number[], b: number[]): number {
  const pooled = Math.sqrt((sd(a) ** 2 + sd(b) ** 2) / 2);
  if (pooled === 0) return 0;
  return (mean(a) - mean(b)) / pooled;
}

function averageMetrics(trials: TrialMetrics[]): TrialMetrics {
  const avg = (pick: (m: TrialMetrics) => number) => mean(trials.map(pick));
  return {
    valid: trials.every((m) => m.valid),
    errors: trials[0]?.errors ?? [],
    particleCount: trials[0]?.particleCount ?? 0,
    captured: avg((m) => m.captured),
    retained: avg((m) => m.retained),
    splashed: avg((m) => m.splashed),
    dripped: avg((m) => m.dripped),
    inBowl: avg((m) => m.inBowl),
    retainedFrac: avg((m) => m.retainedFrac),
    splashFrac: avg((m) => m.splashFrac),
    dripFrac: avg((m) => m.dripFrac),
    breakageStress: avg((m) => m.breakageStress),
    breakageRisk: avg((m) => m.breakageRisk),
    fitness: avg((m) => m.fitness),
    captureEvents: avg((m) => m.captureEvents),
    spillEvents: avg((m) => m.spillEvents),
    dipSlideOffEvents: avg((m) => m.dipSlideOffEvents),
    displacedEvents: avg((m) => m.displacedEvents),
  };
}

/** Evaluate one candidate over the given trial seeds. Invalid = rejected. */
export function evaluateCandidate(
  name: string,
  params: ChipParams,
  seeds: number[],
  settings: EvalSettings,
  generation = 0,
): Candidate {
  const validation = validateChip(params);
  if (!validation.valid) {
    const rejected = runTrial(params, { seed: seeds[0] ?? 0, salsa: settings.salsa }).metrics;
    return {
      id: `${name}-invalid`,
      name,
      params: { ...params },
      valid: false,
      fitness: -999,
      metrics: rejected,
      generation,
    };
  }
  const trials = seeds.map(
    (seed) =>
      runTrial(params, {
        seed,
        salsa: settings.salsa,
        cohesionScale: settings.cohesionScale,
        shakeIntensity: settings.shakeIntensity,
      }).metrics,
  );
  const metrics = averageMetrics(trials);
  return {
    id: name,
    name,
    params: { ...params },
    valid: true,
    fitness: metrics.fitness,
    metrics,
    generation,
  };
}

export function randomParams(rng: Rng): ChipParams {
  const p = {} as ChipParams;
  for (const def of GENE_DEFS) {
    p[def.key] = def.min + rng() * (def.max - def.min);
  }
  return p;
}

export function mutateParams(params: ChipParams, rng: Rng, strength = 1): ChipParams {
  const child = { ...params };
  for (const def of GENE_DEFS) {
    if (rng() < 0.3) {
      const sigma = (def.max - def.min) * 0.11 * strength;
      child[def.key] = clamp(child[def.key] + gaussian(rng) * sigma, def.min, def.max);
    }
  }
  return child;
}

export function crossoverParams(a: ChipParams, b: ChipParams, rng: Rng): ChipParams {
  const child = {} as ChipParams;
  for (const def of GENE_DEFS) {
    // Blend crossover: somewhere on (or slightly beyond) the line between parents.
    const t = -0.15 + rng() * 1.3;
    child[def.key] = clamp(a[def.key] + (b[def.key] - a[def.key]) * t, def.min, def.max);
  }
  return child;
}

export interface EvolutionSettings extends EvalSettings {
  seed: number;
  populationSize: number;
  generations: number;
  /** Seeded trials per candidate during evolution. */
  trialsPerCandidate: number;
}

export interface GenerationRecord {
  generation: number;
  bestFitness: number;
  meanFitness: number;
  medianFitness: number;
  bestName: string;
  leaderboard: Candidate[];
}

export interface EvolutionResult {
  history: GenerationRecord[];
  champion: Candidate;
  settings: EvolutionSettings;
}

export interface RunControl {
  cancelled: boolean;
  paused: boolean;
}

const defaultYield = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/**
 * Run evolution. Async and chunked (yields between candidates) so the UI
 * stays responsive; pass `yieldFn: async () => {}` headlessly for speed.
 * The initial population contains the three baselines, mutations of them,
 * and random candidates: evolution starts from the commercial design and
 * from scratch at the same time, and must beat both.
 */
export async function runEvolution(
  settings: EvolutionSettings,
  options: {
    onGeneration?: (record: GenerationRecord) => void;
    onProgress?: (message: string) => void;
    control?: RunControl;
    yieldFn?: () => Promise<void>;
  } = {},
): Promise<EvolutionResult> {
  const yieldFn = options.yieldFn ?? defaultYield;
  const control = options.control ?? { cancelled: false, paused: false };
  const rng = mulberry32(hashSeed(settings.seed, "evolution"));
  const popSize = Math.max(6, settings.populationSize);

  const trialSeedsFor = (generation: number): number[] =>
    Array.from({ length: settings.trialsPerCandidate }, (_, i) =>
      hashSeed(settings.seed, "train", generation, i),
    );

  // Initial population.
  let population: ChipParams[] = BASELINES.map((b) => ({ ...b.params }));
  const names: string[] = BASELINES.map((b) => b.name);
  while (population.length < popSize) {
    const i = population.length;
    if (i % 2 === 0) {
      const parent = BASELINES[Math.floor(rng() * BASELINES.length)];
      population.push(mutateParams(parent.params, rng, 1.4));
      names.push(`Mutant of ${parent.name}`);
    } else {
      population.push(randomParams(rng));
      names.push("Random candidate");
    }
  }
  population = population.slice(0, popSize);

  const history: GenerationRecord[] = [];
  let champion: Candidate | null = null;

  for (let generation = 0; generation < settings.generations; generation++) {
    if (control.cancelled) break;
    const seeds = trialSeedsFor(generation);
    const evaluated: Candidate[] = [];
    for (let i = 0; i < population.length; i++) {
      while (control.paused && !control.cancelled) await yieldFn();
      if (control.cancelled) break;
      const name =
        generation === 0 && i < names.length ? names[i] : `Gen ${generation} candidate ${i + 1}`;
      evaluated.push(evaluateCandidate(name, population[i], seeds, settings, generation));
      options.onProgress?.(
        `Generation ${generation + 1}/${settings.generations}: evaluated ${i + 1}/${population.length}`,
      );
      await yieldFn();
    }
    if (evaluated.length === 0) break;

    const sorted = [...evaluated].sort((a, b) => b.fitness - a.fitness);
    const validFitness = evaluated.filter((c) => c.valid).map((c) => c.fitness);
    const record: GenerationRecord = {
      generation,
      bestFitness: sorted[0].fitness,
      meanFitness: mean(validFitness),
      medianFitness: [...validFitness].sort((a, b) => a - b)[Math.floor(validFitness.length / 2)] ?? 0,
      bestName: sorted[0].name,
      leaderboard: sorted.slice(0, 10),
    };
    history.push(record);
    options.onGeneration?.(record);
    if (!champion || sorted[0].fitness > champion.fitness) champion = sorted[0];
    if (generation === settings.generations - 1) break;

    // Breed the next generation: elitism + tournament selection.
    const next: ChipParams[] = sorted.slice(0, 2).map((c) => ({ ...c.params }));
    const tournament = (): Candidate => {
      let best: Candidate | null = null;
      for (let k = 0; k < 3; k++) {
        const contender = evaluated[Math.floor(rng() * evaluated.length)];
        if (!best || contender.fitness > best.fitness) best = contender;
      }
      return best as Candidate;
    };
    while (next.length < popSize) {
      const parentA = tournament();
      const parentB = tournament();
      let child =
        rng() < 0.75
          ? crossoverParams(parentA.params, parentB.params, rng)
          : { ...parentA.params };
      child = mutateParams(child, rng, 1);
      next.push(child);
    }
    population = next;
  }

  if (!champion) throw new Error("Evolution produced no candidates");
  return { history, champion, settings };
}

export interface HoldoutRow {
  name: string;
  salsa: SalsaKind;
  trials: number;
  retainedMean: number;
  retainedCi95: number;
  splashMean: number;
  dripMean: number;
  fitnessMean: number;
  fitnessCi95: number;
  breakageRiskMean: number;
  /** Raw per-trial retained fractions, for effect sizes. */
  retainedSamples: number[];
  fitnessSamples: number[];
}

export interface HoldoutResult {
  rows: HoldoutRow[];
  /** Cohen's d of champion vs best baseline, per salsa, on retained fraction. */
  effectSizeVsBestBaseline: Record<SalsaKind, number>;
  bestBaselineName: Record<SalsaKind, string>;
  trialsPerCandidate: number;
}

/**
 * Final evaluation on holdout seeds (never used during evolution) under both
 * salsa conditions. This is the only comparison the UI presents as a result.
 */
export async function runHoldoutEvaluation(
  champion: { name: string; params: ChipParams },
  options: {
    seed: number;
    trialsPerCandidate?: number;
    cohesionScale?: number;
    shakeIntensity?: number;
    onProgress?: (message: string) => void;
    yieldFn?: () => Promise<void>;
  },
): Promise<HoldoutResult> {
  const yieldFn = options.yieldFn ?? defaultYield;
  const trials = options.trialsPerCandidate ?? 120;
  const contenders = [
    { name: `Champion (${champion.name})`, params: champion.params },
    ...BASELINES.map((b) => ({ name: b.name, params: b.params })),
  ];
  const rows: HoldoutRow[] = [];

  for (const salsa of ["chunky", "smooth"] as SalsaKind[]) {
    for (const contender of contenders) {
      const retainedSamples: number[] = [];
      const fitnessSamples: number[] = [];
      const splashSamples: number[] = [];
      const dripSamples: number[] = [];
      const riskSamples: number[] = [];
      for (let i = 0; i < trials; i++) {
        const seed = hashSeed(options.seed, "holdout", salsa, i);
        const m = runTrial(contender.params, {
          seed,
          salsa,
          cohesionScale: options.cohesionScale,
          shakeIntensity: options.shakeIntensity,
        }).metrics;
        retainedSamples.push(m.retainedFrac);
        fitnessSamples.push(m.fitness);
        splashSamples.push(m.splashFrac);
        dripSamples.push(m.dripFrac);
        riskSamples.push(m.breakageRisk);
        if (i % 10 === 9) {
          options.onProgress?.(`Holdout (${salsa}): ${contender.name}, trial ${i + 1}/${trials}`);
          await yieldFn();
        }
      }
      rows.push({
        name: contender.name,
        salsa,
        trials,
        retainedMean: mean(retainedSamples),
        retainedCi95: ci95(retainedSamples),
        splashMean: mean(splashSamples),
        dripMean: mean(dripSamples),
        fitnessMean: mean(fitnessSamples),
        fitnessCi95: ci95(fitnessSamples),
        breakageRiskMean: mean(riskSamples),
        retainedSamples,
        fitnessSamples,
      });
    }
  }

  const effectSizeVsBestBaseline = {} as Record<SalsaKind, number>;
  const bestBaselineName = {} as Record<SalsaKind, string>;
  for (const salsa of ["chunky", "smooth"] as SalsaKind[]) {
    const champ = rows.find((r) => r.salsa === salsa && r.name.startsWith("Champion")) as HoldoutRow;
    const baselines = rows.filter((r) => r.salsa === salsa && !r.name.startsWith("Champion"));
    const best = [...baselines].sort((a, b) => b.retainedMean - a.retainedMean)[0];
    bestBaselineName[salsa] = best.name;
    effectSizeVsBestBaseline[salsa] = cohensD(champ.retainedSamples, best.retainedSamples);
  }

  return { rows, effectSizeVsBestBaseline, bestBaselineName, trialsPerCandidate: trials };
}
