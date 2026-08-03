import { describe, it, expect } from "vitest";
import {
  binIndex,
  makeArchive,
  insert,
  nextGeneration,
  coverage,
  type Candidate,
} from "./mapelites";
import { mulberry32 } from "./rng";
import { SEED_GENOME } from "./genome";
import type { Genome } from "./lenia";

const COLS = 8;
const ROWS = 8;

const g = (mu: number): Genome => ({ ...SEED_GENOME, mu });

const cand = (
  mu: number,
  fitness: number,
  density: number,
  movement: number,
): Candidate => ({
  genome: g(mu),
  fitness,
  descriptor: { density, movement },
});

describe("binIndex", () => {
  it("puts the two descriptor extremes in opposite corners", () => {
    expect(binIndex({ density: 0, movement: 0 }, COLS, ROWS)).toBe(0);
    expect(binIndex({ density: 1, movement: 1 }, COLS, ROWS)).toBe(63);
  });

  it("varies density along the row and movement down the column", () => {
    // Column index is the fast axis, so a density change moves you by 1 and a
    // movement change moves you by a whole row.
    const a = binIndex({ density: 0.2, movement: 0.2 }, COLS, ROWS);
    const denser = binIndex({ density: 0.3, movement: 0.2 }, COLS, ROWS);
    const faster = binIndex({ density: 0.2, movement: 0.3 }, COLS, ROWS);

    expect(denser - a).toBe(1);
    expect(faster - a).toBe(COLS);
  });

  it("clamps out-of-range descriptors instead of indexing off the archive", () => {
    // Movement is normalised against a saturation constant, so it can exceed 1.
    expect(binIndex({ density: 2, movement: 5 }, COLS, ROWS)).toBe(63);
    expect(binIndex({ density: -1, movement: -1 }, COLS, ROWS)).toBe(0);
  });
});

describe("insert", () => {
  it("accepts anything into an empty bin", () => {
    const a = makeArchive(COLS, ROWS);
    expect(insert(a, cand(0.2, 0.1, 0.5, 0.5))).toBe(true);
  });

  it("files a candidate by its behaviour, not by where it was evaluated", () => {
    // This is the whole point of the archive: a tile that drifts into new
    // behaviour belongs to that behaviour's niche.
    const a = makeArchive(COLS, ROWS);
    insert(a, cand(0.2, 0.5, 0.9, 0.1));

    const bin = binIndex({ density: 0.9, movement: 0.1 }, COLS, ROWS);
    expect(a.bins[bin]?.genome.mu).toBeCloseTo(0.2, 6);
  });

  it("keeps the better occupant and rejects the worse", () => {
    const a = makeArchive(COLS, ROWS);
    insert(a, cand(0.2, 0.8, 0.5, 0.5));

    expect(insert(a, cand(0.3, 0.4, 0.5, 0.5))).toBe(false);
    expect(insert(a, cand(0.4, 0.9, 0.5, 0.5))).toBe(true);

    const bin = binIndex({ density: 0.5, movement: 0.5 }, COLS, ROWS);
    expect(a.bins[bin]?.genome.mu).toBeCloseTo(0.4, 6);
  });

  it("lets a weak candidate survive in a niche nobody else occupies", () => {
    // The reason MAP-Elites beats truncation selection: a mediocre but
    // DIFFERENT creature is kept, instead of being culled for losing to a
    // better creature that is nothing like it.
    const a = makeArchive(COLS, ROWS);
    insert(a, cand(0.2, 0.95, 0.1, 0.1));
    insert(a, cand(0.3, 0.20, 0.9, 0.9));

    expect(coverage(a)).toBe(2);
  });
});

describe("nextGeneration", () => {
  const evaluated: Candidate[] = Array.from({ length: 64 }, (_, i) =>
    cand(0.15 + i * 0.001, 0.3 + (i % 7) * 0.05, (i % 8) / 8, Math.floor(i / 8) / 8),
  );

  it("returns exactly one genome per tile", () => {
    const a = makeArchive(COLS, ROWS);
    const r = nextGeneration(a, evaluated, mulberry32(1), { mutationRate: 0.1 });

    expect(r.genomes.length).toBe(64);
  });

  it("fills the archive from the evaluated population", () => {
    const a = makeArchive(COLS, ROWS);
    nextGeneration(a, evaluated, mulberry32(1), { mutationRate: 0.1 });

    expect(coverage(a)).toBeGreaterThan(1);
  });

  it("never loses an archived elite, however bad the next generation is", () => {
    // Elites live in the archive, not in the tiles, so a catastrophic
    // generation cannot destroy earlier progress.
    const a = makeArchive(COLS, ROWS);
    insert(a, cand(0.42, 0.99, 0.5, 0.5));
    const bin = binIndex({ density: 0.5, movement: 0.5 }, COLS, ROWS);

    const awful: Candidate[] = Array.from({ length: 64 }, () =>
      cand(0.11, 0.0, 0.5, 0.5),
    );
    nextGeneration(a, awful, mulberry32(2), { mutationRate: 0.3 });

    expect(a.bins[bin]?.fitness).toBeCloseTo(0.99, 6);
    expect(a.bins[bin]?.genome.mu).toBeCloseTo(0.42, 6);
  });

  it("reports which tiles need their state cleared", () => {
    const a = makeArchive(COLS, ROWS);
    const r = nextGeneration(a, evaluated, mulberry32(3), { mutationRate: 0.1 });

    // Every tile gets a fresh genome to evaluate, so every tile is reseeded.
    expect(r.reseeded.length).toBe(64);
  });

  it("keeps exploring instead of parking on the archive", () => {
    // If every tile just re-ran its bin's elite, the search would stop dead.
    // Children must differ from their parents.
    const a = makeArchive(COLS, ROWS);
    nextGeneration(a, evaluated, mulberry32(4), { mutationRate: 0.1 });
    const r = nextGeneration(a, evaluated, mulberry32(5), { mutationRate: 0.1 });

    const archived = a.bins.filter(Boolean).map((b) => b!.genome.mu);
    const fresh = r.genomes.filter((x) => !archived.includes(x.mu));
    expect(fresh.length).toBeGreaterThan(0);
  });

  it("still produces genomes when the archive is completely empty", () => {
    // First call of a fresh run: nothing to sample from yet.
    const a = makeArchive(COLS, ROWS);
    const r = nextGeneration(a, [], mulberry32(6), { mutationRate: 0.1 });

    expect(r.genomes.length).toBe(64);
    expect(r.genomes.every((x) => Number.isFinite(x.mu))).toBe(true);
  });
});

describe("coverage", () => {
  it("counts occupied niches, which is the real measure of progress", () => {
    const a = makeArchive(COLS, ROWS);
    expect(coverage(a)).toBe(0);
    insert(a, cand(0.2, 0.5, 0.1, 0.1));
    insert(a, cand(0.3, 0.5, 0.1, 0.1)); // same bin, no new coverage
    expect(coverage(a)).toBe(1);
  });
});
