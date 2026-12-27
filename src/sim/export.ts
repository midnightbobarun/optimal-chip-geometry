import { buildChipGeometry, type ChipParams } from "./chip";
import type { Candidate, HoldoutResult } from "./ga";

/** Mesh and results exporters. Pure string builders, usable headlessly. */

export function chipToOBJ(params: ChipParams, name = "champion-chip"): string {
  const geo = buildChipGeometry(params, 32, 128);
  const lines: string[] = [
    `# Optimal Chip Geometry for Salsa Retention`,
    `# ${name}`,
    `# params ${JSON.stringify(params)}`,
    `o ${name}`,
  ];
  for (let i = 0; i < geo.positions.length; i += 3) {
    lines.push(
      `v ${geo.positions[i].toFixed(6)} ${geo.positions[i + 1].toFixed(6)} ${geo.positions[i + 2].toFixed(6)}`,
    );
  }
  for (let i = 0; i < geo.indices.length; i += 3) {
    lines.push(`f ${geo.indices[i] + 1} ${geo.indices[i + 1] + 1} ${geo.indices[i + 2] + 1}`);
  }
  return lines.join("\n") + "\n";
}

export function chipToSTL(params: ChipParams, name = "champion-chip"): string {
  const geo = buildChipGeometry(params, 32, 128);
  const pos = geo.positions;
  const lines: string[] = [`solid ${name}`];
  for (let i = 0; i < geo.indices.length; i += 3) {
    const [a, b, c] = [geo.indices[i], geo.indices[i + 1], geo.indices[i + 2]];
    const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2];
    const bx = pos[b * 3], by = pos[b * 3 + 1], bz = pos[b * 3 + 2];
    const cx = pos[c * 3], cy = pos[c * 3 + 1], cz = pos[c * 3 + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    nx /= len; ny /= len; nz /= len;
    lines.push(`  facet normal ${nx.toFixed(6)} ${ny.toFixed(6)} ${nz.toFixed(6)}`);
    lines.push("    outer loop");
    lines.push(`      vertex ${ax.toFixed(6)} ${ay.toFixed(6)} ${az.toFixed(6)}`);
    lines.push(`      vertex ${bx.toFixed(6)} ${by.toFixed(6)} ${bz.toFixed(6)}`);
    lines.push(`      vertex ${cx.toFixed(6)} ${cy.toFixed(6)} ${cz.toFixed(6)}`);
    lines.push("    endloop");
    lines.push("  endfacet");
  }
  lines.push(`endsolid ${name}`);
  return lines.join("\n") + "\n";
}

export function leaderboardToCSV(candidates: Candidate[]): string {
  const header =
    "rank,name,generation,fitness,retained_frac,splash_frac,drip_frac,breakage_risk," +
    "harm2,harm3,harm4,cup_depth,rim_height,rim_width,thickness,friction,aspect,cup_offset";
  const rows = candidates.map((c, i) => {
    const p = c.params;
    const m = c.metrics;
    return [
      i + 1,
      JSON.stringify(c.name),
      c.generation,
      c.fitness.toFixed(4),
      m.retainedFrac.toFixed(5),
      m.splashFrac.toFixed(5),
      m.dripFrac.toFixed(5),
      m.breakageRisk.toFixed(5),
      p.harm2.toFixed(5), p.harm3.toFixed(5), p.harm4.toFixed(5),
      p.cupDepth.toFixed(5), p.rimHeight.toFixed(5), p.rimWidth.toFixed(5),
      p.thickness.toFixed(5), p.friction.toFixed(5), p.aspect.toFixed(5),
      p.cupOffset.toFixed(5),
    ].join(",");
  });
  return [header, ...rows].join("\n") + "\n";
}

export function holdoutToCSV(result: HoldoutResult): string {
  const header =
    "candidate,salsa,trials,retained_mean,retained_ci95,splash_mean,drip_mean,fitness_mean,fitness_ci95,breakage_risk_mean";
  const rows = result.rows.map((r) =>
    [
      JSON.stringify(r.name),
      r.salsa,
      r.trials,
      r.retainedMean.toFixed(5),
      r.retainedCi95.toFixed(5),
      r.splashMean.toFixed(5),
      r.dripMean.toFixed(5),
      r.fitnessMean.toFixed(4),
      r.fitnessCi95.toFixed(4),
      r.breakageRiskMean.toFixed(5),
    ].join(","),
  );
  return [header, ...rows].join("\n") + "\n";
}
