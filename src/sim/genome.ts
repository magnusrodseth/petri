import type { Genome } from "./lenia";
import { gaussian } from "./rng";
import { MIN_RADIUS, MAX_RADIUS } from "./constants";

export type GeneKey = keyof Genome;

/**
 * Hard limits on parameter space.
 *
 * `mu` and `sigma` follow Chan's published sweep windows: his named species
 * span mu 0.11 to 0.40 and sigma 0.012 to 0.080. `radius` and `dt` are listed
 * for completeness but are no longer under selection (see FIXED_RADIUS and
 * FIXED_DT); their bounds only clamp hand-set values.
 */
export const GENE_BOUNDS: Record<GeneKey, readonly [number, number]> = {
  mu: [0.1, 0.5],
  sigma: [0.005, 0.1],
  // Upper bound is a hard shader constraint, not a preference: the compute
  // shader loads a fixed-size apron sized for MAX_RADIUS, and a larger radius
  // would read outside it.
  radius: [MIN_RADIUS, MAX_RADIUS],
  dt: [0.02, 0.15],
};

/**
 * Neighbourhood radius, fixed for the whole population.
 *
 * `R` is a spatial *resolution* parameter, not a rule parameter: Lenia is
 * approximately scale-invariant above R ~ 12, so mutating it mostly redraws
 * the same creature at another size while burning search budget. Every
 * published Lenia search fixes it. R=8 also satisfies the published guidance
 * that a world should be at least 8R across, which our 64-cell tiles are
 * exactly.
 */
export const FIXED_RADIUS = 8;

/**
 * Integration step, fixed for the whole population. Chan's T=10.
 *
 * Letting selection touch this is actively harmful. `dt` scales the very
 * quantities used as fitness, so a population scored on stability drives it
 * toward zero and one scored on speed-per-step drives it up. Either way you
 * get an optimiser that tunes the integrator instead of finding creatures.
 * Observed here directly: with dt free to 0.25, selection pushed it to 0.22
 * and every well collapsed into hard black and yellow.
 */
export const FIXED_DT = 0.1;

export const SEED_GENOME: Genome = {
  mu: 0.15,
  sigma: 0.017,
  radius: FIXED_RADIUS,
  dt: FIXED_DT,
};

function clampGene(key: GeneKey, value: number): number {
  const [lo, hi] = GENE_BOUNDS[key];
  return Math.min(hi, Math.max(lo, value));
}

/** Per-gene mutation step at `rate = 1`, from the spacing of Chan's species. */
const MU_STEP = 0.005;
const SIGMA_LOG_STEP = 0.08;

/**
 * Mutate the two rule parameters.
 *
 * `mu` moves additively, `sigma` multiplicatively. Neighbouring species in
 * Chan's table sit about 0.005 apart in `mu`, so an additive step is the right
 * shape there. `sigma` spans more than a decade, where additive noise big
 * enough to matter at 0.08 would wipe out a genome sitting at 0.005.
 */
export function mutate(
  genome: Genome,
  rnd: () => number,
  rate: number,
): Genome {
  const out = { ...genome, radius: FIXED_RADIUS, dt: FIXED_DT };
  if (rate === 0) return out;

  out.mu = clampGene("mu", genome.mu + gaussian(rnd) * rate * MU_STEP);
  out.sigma = clampGene(
    "sigma",
    genome.sigma * Math.exp(gaussian(rnd) * rate * SIGMA_LOG_STEP),
  );
  return out;
}

/**
 * A fresh genome on the band where Lenia actually lives.
 *
 * All twelve of Chan's rank-1 species satisfy `sigma/mu` between 0.10 and
 * 0.20. Sampling that ratio rather than sampling `sigma` independently puts a
 * new genome inside the life-bearing region instead of somewhere in a mostly
 * dead two-dimensional box (ASSUMPTIONS B5).
 */
export function randomGenome(rnd: () => number): Genome {
  const [muLo, muHi] = GENE_BOUNDS.mu;
  const mu = muLo + rnd() * (muHi - muLo);
  const ratio = 0.1 + rnd() * 0.1;
  return {
    mu,
    sigma: clampGene("sigma", mu * ratio),
    radius: FIXED_RADIUS,
    dt: FIXED_DT,
  };
}

/**
 * Flatten genomes for upload as `array<Genome>` in WGSL.
 *
 * Field order must match the struct in `lenia.wgsl`. Four f32 is exactly 16
 * bytes, which satisfies the storage-buffer array stride alignment with no
 * padding needed.
 */
export function packGenomes(
  genomes: readonly Genome[],
): Float32Array<ArrayBuffer> {
  const out = new Float32Array(genomes.length * 4);
  genomes.forEach((g, i) => {
    out[i * 4 + 0] = g.mu;
    out[i * 4 + 1] = g.sigma;
    out[i * 4 + 2] = g.radius;
    out[i * 4 + 3] = g.dt;
  });
  return out;
}
