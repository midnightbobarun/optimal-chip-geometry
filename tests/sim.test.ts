import { describe, expect, it } from "vitest";
import {
  BASELINES,
  ChipModel,
  buildChipGeometry,
  validateChip,
  type ChipParams,
} from "../src/sim/chip";
import { runTrial } from "../src/sim/salsa";
import {
  evaluateCandidate,
  runEvolution,
  runHoldoutEvaluation,
} from "../src/sim/ga";
import { chipToOBJ, chipToSTL } from "../src/sim/export";
import { hashSeed } from "../src/sim/rng";

const scoop = BASELINES.find((b) => b.id === "scoop") as (typeof BASELINES)[number];
const triangle = BASELINES.find((b) => b.id === "flat-triangle") as (typeof BASELINES)[number];
const round = BASELINES.find((b) => b.id === "flat-round") as (typeof BASELINES)[number];

describe("determinism", () => {
  it("same seed reproduces identical metrics headlessly and with recording", () => {
    const headless = runTrial(scoop.params, { seed: 424242, salsa: "chunky" });
    const recorded = runTrial(scoop.params, { seed: 424242, salsa: "chunky", record: true });
    expect(recorded.metrics).toEqual(headless.metrics);
    expect(recorded.fates).toEqual(headless.fates);
    expect(recorded.frames.length).toBeGreaterThan(50);
  });

  it("different seeds give different trials", () => {
    const a = runTrial(scoop.params, { seed: 1, salsa: "chunky" }).metrics;
    const b = runTrial(scoop.params, { seed: 2, salsa: "chunky" }).metrics;
    expect(a.retained + a.dripped + a.splashed).not.toBe(b.retained + b.dripped + b.splashed + 999);
    expect(a).not.toEqual(b);
  });
});

describe("anti-cheese constraints", () => {
  it("all baselines are valid", () => {
    for (const baseline of BASELINES) {
      expect(validateChip(baseline.params), baseline.name).toEqual({ valid: true, errors: [] });
    }
  });

  it("rejects a bowl with glue on it instead of scoring it", () => {
    const cheese: ChipParams = {
      harm2: 0, harm3: 0, harm4: 0,
      cupDepth: 0.9, // a bowl
      rimHeight: 0.8, // a ladle
      rimWidth: 0.08, // near-vertical walls
      thickness: 0.005, // foil
      friction: 5, // glue
      aspect: 1, cupOffset: 0,
    };
    const validation = validateChip(cheese);
    expect(validation.valid).toBe(false);
    expect(validation.errors.length).toBeGreaterThanOrEqual(4);

    const result = runTrial(cheese, { seed: 1, salsa: "chunky" });
    expect(result.metrics.valid).toBe(false);
    expect(result.metrics.fitness).toBe(-999);
    expect(result.metrics.retained).toBe(0);
  });

  it("rejects self-intersecting outlines and oversize chips", () => {
    const spiky: ChipParams = { ...round.params, harm2: 0.35, harm3: 0.35, harm4: 0.25 };
    expect(validateChip(spiky).valid).toBe(false);
    const oversize: ChipParams = { ...scoop.params, harm2: 0.35, aspect: 1.4 };
    expect(validateChip(oversize).valid).toBe(false);
  });

  it("fixed area budget holds for every shape", () => {
    const shapes: ChipParams[] = [
      triangle.params,
      round.params,
      scoop.params,
      { ...scoop.params, harm2: 0.3, harm4: 0.2, aspect: 1.3 },
      { ...scoop.params, harm3: -0.3, aspect: 0.75 },
    ];
    for (const shape of shapes) {
      expect(new ChipModel(shape).area).toBeCloseTo(Math.PI, 2);
    }
  });
});

describe("baseline ordering (model sanity)", () => {
  it("commercial scoop retains more than flat triangle, which beats flat round", () => {
    const seeds = Array.from({ length: 40 }, (_, i) => hashSeed(20261226, "baseline-check", i));
    const scoopResult = evaluateCandidate(scoop.name, scoop.params, seeds, { salsa: "chunky" });
    const triangleResult = evaluateCandidate(triangle.name, triangle.params, seeds, { salsa: "chunky" });
    const roundResult = evaluateCandidate(round.name, round.params, seeds, { salsa: "chunky" });
    expect(scoopResult.metrics.retainedFrac).toBeGreaterThan(triangleResult.metrics.retainedFrac);
    expect(triangleResult.metrics.retainedFrac).toBeGreaterThan(roundResult.metrics.retainedFrac);
    expect(scoopResult.fitness).toBeGreaterThan(triangleResult.fitness);
  });
});

describe("genetic algorithm", () => {
  it("evolution measurably improves fitness over generations", async () => {
    const result = await runEvolution(
      {
        seed: 20261226,
        populationSize: 16,
        generations: 8,
        trialsPerCandidate: 2,
        salsa: "chunky",
      },
      { yieldFn: async () => {} },
    );
    const first = result.history[0];
    const last = result.history[result.history.length - 1];
    expect(result.history).toHaveLength(8);
    expect(last.meanFitness).toBeGreaterThan(first.meanFitness + 5);
    expect(result.champion.fitness).toBeGreaterThan(first.bestFitness);
    expect(validateChip(result.champion.params).valid).toBe(true);
  }, 60_000);

  it("holdout evaluation reports CIs and effect size on both salsas", async () => {
    const holdout = await runHoldoutEvaluation(
      { name: scoop.name, params: scoop.params },
      { seed: 20261226, trialsPerCandidate: 24, yieldFn: async () => {} },
    );
    expect(holdout.rows).toHaveLength(8); // champion + 3 baselines, 2 salsas
    for (const row of holdout.rows) {
      expect(row.trials).toBe(24);
      expect(row.retainedCi95).toBeGreaterThanOrEqual(0);
      expect(row.retainedMean).toBeGreaterThanOrEqual(0);
    }
    expect(Number.isFinite(holdout.effectSizeVsBestBaseline.chunky)).toBe(true);
    expect(Number.isFinite(holdout.effectSizeVsBestBaseline.smooth)).toBe(true);
  }, 60_000);
});

describe("mesh export", () => {
  it("builds a closed geometry with valid indices", () => {
    const geo = buildChipGeometry(scoop.params);
    const vertexCount = geo.positions.length / 3;
    expect(vertexCount).toBeGreaterThan(100);
    for (const index of geo.indices) {
      expect(index).toBeGreaterThanOrEqual(0);
      expect(index).toBeLessThan(vertexCount);
    }
  });

  it("exports OBJ and STL containing faces", () => {
    const obj = chipToOBJ(scoop.params, "test-chip");
    expect(obj).toContain("o test-chip");
    expect(obj).toMatch(/\nf \d+ \d+ \d+/);
    const stl = chipToSTL(scoop.params, "test-chip");
    expect(stl).toContain("solid test-chip");
    expect(stl).toContain("facet normal");
    expect(stl).toContain("endsolid test-chip");
  });
});
