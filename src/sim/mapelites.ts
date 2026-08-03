import type { Genome } from "./lenia";
import { mutate, randomGenome } from "./genome";

/**
 * MAP-Elites over the plate.
 *
 * Truncation selection kills anything that loses to the current best, so a
 * population of 64 collapses onto one rule within about ten generations. That
 * is not a tuning problem, it is what a single scalar objective does.
 *
 * Here the plate is an archive instead of a leaderboard. Each bin holds the
 * best creature *of its kind*, where "kind" is a coarse description of how it
 * behaves rather than how good it is. A mediocre but unusual creature keeps
 * its bin, because nothing else is competing for it. What you optimise is
 * coverage of the space, not a single number.
 */

/** How a creature behaves, in the two axes the archive is binned on. */
export interface Descriptor {
  /** Mean density of the world, 0 to 1. */
  density: number;
  /** Centre-of-mass drift, normalised so 1 is "briskly travelling". */
  movement: number;
}

export interface Candidate {
  genome: Genome;
  fitness: number;
  descriptor: Descriptor;
}

export interface Archive {
  cols: number;
  rows: number;
  bins: (Candidate | null)[];
}

export interface NextOptions {
  mutationRate: number;
}

export interface NextResult {
  /** One genome per tile, to run and evaluate this generation. */
  genomes: Genome[];
  /** Tiles needing their state cleared. Every tile, since all are re-run. */
  reseeded: number[];
  /** How many candidates earned a place in the archive this round. */
  accepted: number;
}

export function makeArchive(cols: number, rows: number): Archive {
  return { cols, rows, bins: Array.from({ length: cols * rows }, () => null) };
}

/**
 * Which bin a behaviour belongs to.
 *
 * Density runs along the row and movement down the column, so the archive
 * reads like a chart. Both axes clamp: `movement` is normalised against a
 * saturation constant and can legitimately exceed 1.
 */
export function binIndex(d: Descriptor, cols: number, rows: number): number {
  const col = clampBin(Math.floor(d.density * cols), cols);
  const row = clampBin(Math.floor(d.movement * rows), rows);
  return row * cols + col;
}

function clampBin(v: number, n: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(n - 1, v));
}

/** Offer a candidate to the archive. True if it took the bin. */
export function insert(archive: Archive, candidate: Candidate): boolean {
  const bin = binIndex(candidate.descriptor, archive.cols, archive.rows);
  const incumbent = archive.bins[bin];
  if (incumbent && incumbent.fitness >= candidate.fitness) return false;
  archive.bins[bin] = candidate;
  return true;
}

/** Number of occupied niches. The real progress measure for this search. */
export function coverage(archive: Archive): number {
  return archive.bins.reduce((n, b) => n + (b ? 1 : 0), 0);
}

/**
 * File this generation's results, then draw the next batch to evaluate.
 *
 * Every tile gets a fresh mutated child of some archive member, so the plate
 * shows the search in progress rather than a static museum. Nothing is lost by
 * doing so: the elites live in the archive, which the tiles cannot overwrite.
 */
export function nextGeneration(
  archive: Archive,
  evaluated: readonly Candidate[],
  rnd: () => number,
  opts: NextOptions,
): NextResult {
  let accepted = 0;
  for (const c of evaluated) {
    if (insert(archive, c)) accepted++;
  }

  const occupants = archive.bins.filter((b): b is Candidate => b !== null);
  const total = archive.cols * archive.rows;

  const genomes = Array.from({ length: total }, () => {
    // A brand new run has nothing to breed from yet.
    if (occupants.length === 0) return randomGenome(rnd);
    const parent = occupants[Math.floor(rnd() * occupants.length)]!;
    return mutate(parent.genome, rnd, opts.mutationRate);
  });

  return {
    genomes,
    reseeded: Array.from({ length: total }, (_, i) => i),
    accepted,
  };
}
