# Optimal Chip Geometry for Salsa Retention

A browser-based, humorous-but-rigorous simulation experiment: a genetic
algorithm evolves a tortilla chip shape that scoops and retains the most salsa
with the least splash, drip loss, and breakage risk, then honestly compares
the evolved champion against real chip shapes on holdout conditions.

The comedy is in the rigor. The presentation is deadpan. The salsa is
particles.

**Live:** https://midnightbobarun.github.io/optimal-chip-geometry/

## TL;DR, in plain language

We taught a computer to design a tortilla chip by trial and error: invent
chip shapes, test each in a fake scoop of fake salsa (hundreds of little
balls), keep the shapes that hold the most without splashing or dripping,
mix them, repeat for many generations. Rules prevent cheating — same amount
of tortilla for everyone, bite-sized, no turning into a bowl or spoon, no
glue. The winner is then re-tested on fresh scoops it has never seen, in
chunky and smooth salsa, against a flat triangle, a flat round chip, and a
store-bought scoop chip. A wide, squarish chip with a deep cup and small
rim won, holding about twice as much as the scoop chip *in the simulation*.
That last phrase matters: real salsa is not little balls and real chips
snap, so this is a well-measured result inside a toy universe and a
hypothesis for the real one. The web page carries both this plain version
and the full scientific explanation with an audit of threats to validity.

## Run it

```bash
npm install
npm run dev
```

Then open the URL Vite prints (default http://localhost:5173).

- **Run evolution** evolves chip geometry against the fixed scoop maneuver.
- **Run holdout final evaluation** re-scores the champion and the three
  control chips on holdout seeds under chunky and smooth salsa (120 trials
  each). No claim about the champion is displayed until this has run.
- Click any leaderboard row to replay that chip in slow motion, particles
  coloured by final fate (retained / splashed / dripped / remained in bowl).
- Export results as JSON/CSV and the champion mesh as OBJ/STL.

## Deploying to GitHub Pages

Live at https://midnightbobarun.github.io/optimal-chip-geometry/ — the
repository is public, Pages source is "GitHub Actions", and
`.github/workflows/deploy-pages.yml` (manual trigger) tests, builds, and
deploys. The build uses relative asset paths (`base: "./"` in
`vite.config.ts`), so it works from the Pages project subpath. Re-run the
workflow from the Actions tab to redeploy after changes.

## Reproduce the headline comparison

Headlessly, with the default master seed (`20261226`):

```bash
npm install
npm run evaluate
```

This prints baseline ordering, evolution progress (population 24, 18
generations, 3 seeded trials per candidate, chunky training salsa), and the
holdout final evaluation. Same seed, same result: all randomness in the
simulation core and the GA goes through a seeded RNG, and the core is pure
TypeScript decoupled from rendering, so headless metrics and the visual
replay agree exactly. `npm run evaluate -- 42` runs a different master seed.

Tests (determinism, anti-cheese rejection, baseline ordering, evolution
improvement, holdout statistics, mesh export):

```bash
npm test
npm run build
```

## Headline result (default seed, this model)

Baselines, chunky salsa, 40 seeded trials each:

| Chip | Retained | Splashed | Dripped | Breakage risk | Fitness |
|---|---|---|---|---|---|
| Flat triangle | 13.3% | 0.0% | 2.1% | 22.6% | 27.60 |
| Flat round | 8.2% | 0.0% | 1.6% | 9.7% | 17.30 |
| Commercial scoop | 15.8% | 0.1% | 0.0% | 4.9% | 37.21 |

Evolution improved best training fitness from 40.6 (generation 1) to 82.2,
and population mean fitness from 27.9 to the mid-60s/70s. The champion is a
wide, squarish chip (4th harmonic ≈ 0.24, aspect ≈ 1.26) with maximum-depth
cup (0.379), a low wide rim (height 0.070, width 0.329), and comparatively
low surface friction (0.37): under this model, cup depth and a wide outline
that submerges well during the fixed maneuver drive capture and retention,
rim height is marginal once the cup is deep, and a rougher surface mostly
drags salsa around during the dip.

Holdout final evaluation, 120 trials per candidate per salsa, seeds never
used during evolution:

| Candidate | Salsa | Retained (mean ± 95% CI) | Fitness (mean ± 95% CI) |
|---|---|---|---|
| Champion | chunky | 33.5% ± 0.6% | 78.51 ± 1.30 |
| Flat triangle | chunky | 13.1% ± 0.4% | 27.50 ± 0.75 |
| Flat round | chunky | 8.2% ± 0.3% | 17.27 ± 0.72 |
| Commercial scoop | chunky | 16.0% ± 0.5% | 37.58 ± 1.13 |
| Champion | smooth | 30.4% ± 0.5% | 71.48 ± 1.22 |
| Flat triangle | smooth | 13.9% ± 0.4% | 30.68 ± 0.87 |
| Flat round | smooth | 9.5% ± 0.3% | 21.13 ± 0.67 |
| Commercial scoop | smooth | 14.2% ± 0.4% | 32.12 ± 0.84 |

Effect size vs. the best baseline (commercial scoop) on retained fraction:
Cohen's d = 6.00 (chunky), 6.45 (smooth). These are enormous because the
model is a toy with low trial-to-trial variance, not because the champion is
six standard deviations of real-world better. See Limitations.

## The experiment

**Chip.** Parametric: outline from radial harmonics (2nd/3rd/4th) plus an
area-preserving aspect ratio, renormalised so every candidate has identical
plan-view area; surface is a heightfield with a parabolic cup (offset centre)
and a smoothstep rim. Genes: three harmonics, cup depth, rim height/width,
thickness, surface friction, aspect ratio, cup offset. Baselines (flat
triangle, flat round, commercial scoop) are modelled with the same
parameterization as control conditions.

**Salsa.** A few hundred particles. Chunky vs. smooth = particle size,
neighbour cohesion, and viscosity. Particles in the bowl are viscous until
the chip interacts: particles above the cup floor during the dip are
captured, load thicker than the cup-and-rim well spills back, displaced
particles flow aside and may splash out. Captured particles slide on the
heightfield under gravity, static/kinetic friction, viscosity damping,
neighbour cohesion/repulsion, and the standardized shake.

**Maneuver.** Identical for every chip: dip at a set angle and speed, sweep,
lift, tilt to transport angle, hold with a standardized shake (the
walk-to-the-couch test), score. Metrics per trial: retained, splashed,
dripped, breakage-risk proxy (bending stress from load, thickness, curvature
stiffening, rim sharpness), and a composite fitness that is always reported
alongside its components.

**Genetic algorithm.** Tournament selection, blend crossover, Gaussian
mutation, elitism. Initial population contains the three controls, their
mutants, and random candidates. Fitness is a mean over multiple seeded
trials. Final evaluation is on holdout seeds under both salsa conditions,
with means, 95% confidence intervals, and effect size vs. the best baseline.

**Anti-cheese rules** (enforced in `validateChip`, listed in the UI): fixed
area/mass budget with bite-size dimension limit; maximum cup depth and rim
height with a rim-slope cap (it must remain a chip, not a bowl, spoon, or
ladle); minimum thickness; friction capped at a plausible tortilla value (no
glue, no Velcro); self-intersecting or non-manufacturable outlines are
rejected, not scored. The test suite includes a bowl-with-glue candidate
proving rejection.

## Cross-condition check: training on smooth salsa

Re-running evolution with identical settings but smooth training salsa
produces a different champion: triangular outline (3rd harmonic ≈ 0.31),
maximum-depth cup (0.38), no rim at all, cup centre offset toward the
leading edge (−0.13), aspect ≈ 1.10, friction ≈ 0.45. It still dominates
the controls on holdout (retained 28.4% chunky / 26.7% smooth; Cohen's
d = 4.46 / 4.90 vs. the commercial scoop), so the result is not an artifact
of one training salsa. Head-to-head on holdout seeds, however, the
chunky-trained champion beats the smooth-trained champion on *both*
salsas, including smooth (30.4% vs. 26.7% retained): chunky training found
the more general geometry, and smooth evolution converged to a strong but
inferior local optimum rather than a smooth specialist. Cup depth at the
constraint limit is the one feature both champions agree on.

## Architecture

```
src/sim/rng.ts     seeded RNG (mulberry32), hashing, helpers
src/sim/chip.ts    parametric chip, baselines, constraints, mesh geometry
src/sim/salsa.ts   particle salsa, fixed maneuver, trial metrics, replay frames
src/sim/ga.ts      genetic algorithm, batch evaluation, holdout statistics
src/sim/export.ts  OBJ/STL mesh and CSV exporters (pure string builders)
src/main.ts        three.js replay UI, charts, controls, exports
scripts/evaluate.ts  headless headline reproduction
tests/sim.test.ts  acceptance-criteria tests
```

The simulation core (`src/sim/`) has no rendering dependency and runs
headlessly in batches; rendering is a view of the sim, never the source of
truth. Evolution and holdout evaluation in the UI are chunked asynchronously
so the page stays responsive, with pause/cancel.

## Limitations

Audit summary (full version on the web page): retained fraction is a
fraction of bowl particles, not grams, and depends on bowl size and
particle count; fitness weights are stated judgment calls; the breakage
proxy is uncalibrated; capture-on-contact during the dip partly rewards
wide outlines whose footprint sweeps more of the bowl (capacity spill
limits but does not eliminate this); "optimal" means optimal for one fixed
maneuver; the champion's cup depth sits at the constraint boundary; and
Cohen's d is inflated by the toy model's low trial variance. The defensible
claim is narrow: under this particle model and maneuver, cup depth and a
wide outline drive retention, rim height is marginal once the cup is deep,
and the evolved geometry generalizes across holdout seeds and to the other
salsa condition.

This is a toy particle model. There is no real fluid dynamics, no chip
fracture mechanics, no salsa rheology beyond cohesion and damping knobs, and
a single fixed maneuver performed by a hypothetical operator of perfect
consistency. Rankings are claims about the simulation, not proof about real
salsa. The interesting output is which shape features (cup, rim, outline,
friction) drive retention under the model, and whether the champion survives
holdout conditions it was not evolved on. Real-world validation would require
chips, salsa, a couch, and a cleaning budget.
