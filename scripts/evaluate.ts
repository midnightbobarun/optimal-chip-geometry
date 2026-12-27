/**
 * Headless reproduction of the headline comparison.
 *
 *   npm run evaluate            # defaults: seed 20261226, pop 24, 18 gens
 *   npm run evaluate -- 42      # different master seed
 *
 * Prints baseline ordering, evolution progress, and the holdout final
 * evaluation (champion vs baselines, both salsas, holdout seeds only).
 */
import { BASELINES } from "../src/sim/chip";
import { evaluateCandidate, runEvolution, runHoldoutEvaluation } from "../src/sim/ga";
import { hashSeed } from "../src/sim/rng";

const seed = Number(process.argv[2] ?? 20261226);
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

console.log(`Optimal Chip Geometry for Salsa Retention — headless evaluation (seed ${seed})\n`);

console.log("Baselines, chunky salsa, 40 seeded trials each:");
for (const baseline of BASELINES) {
  const seeds = Array.from({ length: 40 }, (_, i) => hashSeed(seed, "baseline-check", i));
  const c = evaluateCandidate(baseline.name, baseline.params, seeds, { salsa: "chunky" });
  console.log(
    `  ${baseline.name.padEnd(18)} retained ${pct(c.metrics.retainedFrac)}  ` +
      `splash ${pct(c.metrics.splashFrac)}  drip ${pct(c.metrics.dripFrac)}  ` +
      `breakage risk ${pct(c.metrics.breakageRisk)}  fitness ${c.fitness.toFixed(2)}`,
  );
}

console.log("\nEvolution (chunky training salsa, population 24, 18 generations, 3 trials/candidate):");
const started = Date.now();
const evolution = await runEvolution(
  { seed, populationSize: 24, generations: 18, trialsPerCandidate: 3, salsa: "chunky" },
  {
    yieldFn: async () => {},
    onGeneration: (r) =>
      console.log(
        `  gen ${String(r.generation + 1).padStart(2)}  best ${r.bestFitness.toFixed(2)}  ` +
          `mean ${r.meanFitness.toFixed(2)}  (${r.bestName})`,
      ),
  },
);
console.log(`  evolution took ${((Date.now() - started) / 1000).toFixed(1)}s`);
console.log(`  champion params: ${JSON.stringify(evolution.champion.params, null, 2)}`);

console.log("\nHoldout final evaluation (120 trials/candidate/salsa, holdout seeds):");
const holdout = await runHoldoutEvaluation(
  { name: evolution.champion.name, params: evolution.champion.params },
  { seed, trialsPerCandidate: 120, yieldFn: async () => {} },
);
for (const salsa of ["chunky", "smooth"] as const) {
  console.log(`  ${salsa}:`);
  for (const row of holdout.rows.filter((r) => r.salsa === salsa)) {
    console.log(
      `    ${row.name.padEnd(34)} retained ${pct(row.retainedMean)} ± ${pct(row.retainedCi95)}  ` +
        `splash ${pct(row.splashMean)}  drip ${pct(row.dripMean)}  fitness ${row.fitnessMean.toFixed(2)} ± ${row.fitnessCi95.toFixed(2)}`,
    );
  }
  console.log(
    `    effect size vs best baseline (${holdout.bestBaselineName[salsa]}): ` +
      `Cohen's d = ${holdout.effectSizeVsBestBaseline[salsa].toFixed(2)}`,
  );
}
