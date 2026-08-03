import { describe, it, expect } from "vitest";
import {
  mutate,
  randomGenome,
  packGenomes,
  GENE_BOUNDS,
  FIXED_RADIUS,
  FIXED_DT,
} from "./genome";
import { mulberry32 } from "./rng";
import type { Genome } from "./lenia";

const BASE: Genome = {
  mu: 0.15,
  sigma: 0.017,
  radius: FIXED_RADIUS,
  dt: FIXED_DT,
};

describe("mutate", () => {
  it("is the identity at rate zero", () => {
    expect(mutate(BASE, mulberry32(1), 0)).toEqual(BASE);
  });

  it("actually moves the genome at a normal rate", () => {
    const m = mutate(BASE, mulberry32(1), 0.1);
    expect(m).not.toEqual(BASE);
  });

  it("is reproducible from the same seed", () => {
    // Without this you cannot ever recover an organism you just watched.
    expect(mutate(BASE, mulberry32(42), 0.1)).toEqual(
      mutate(BASE, mulberry32(42), 0.1),
    );
  });

  it("never escapes the bounds, even at an absurd rate", () => {
    // Selection can and will push against the edges of parameter space; an
    // out-of-range sigma or a negative radius crashes or hangs the shader.
    const rnd = mulberry32(7);
    for (let i = 0; i < 500; i++) {
      const m = mutate(BASE, rnd, 50);
      for (const key of ["mu", "sigma", "radius", "dt"] as const) {
        const [lo, hi] = GENE_BOUNDS[key];
        expect(m[key]).toBeGreaterThanOrEqual(lo);
        expect(m[key]).toBeLessThanOrEqual(hi);
      }
    }
  });

  it("never touches radius or dt, which are not rule parameters", () => {
    // Chan shows Lenia is roughly scale-invariant in R, so mutating it just
    // redraws the same creature at another size. dt is worse: it is a
    // discretisation parameter, and since it scales the very quantities used
    // as fitness, selection will tune the integrator instead of finding
    // creatures. Observed directly: dt drifted to 0.22 and the plate went
    // binary. Both are fixed constants now.
    const rnd = mulberry32(3);
    for (let i = 0; i < 100; i++) {
      const m = mutate(BASE, rnd, 0.5);
      expect(m.radius).toBe(BASE.radius);
      expect(m.dt).toBe(BASE.dt);
    }
  });

  it("mutates sigma multiplicatively, so steps scale with its magnitude", () => {
    // sigma spans more than a decade. Additive noise that is sensible at
    // sigma=0.08 would obliterate a genome sitting at sigma=0.005.
    const rnd = mulberry32(11);
    const small = { ...BASE, sigma: 0.006 };
    const large = { ...BASE, sigma: 0.05 };

    const spread = (g: Genome) => {
      const r = mulberry32(99);
      const xs = Array.from({ length: 200 }, () => mutate(g, r, 1).sigma);
      const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
      return Math.sqrt(
        xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length,
      );
    };
    void rnd;

    expect(spread(large)).toBeGreaterThan(spread(small) * 3);
  });
});

describe("randomGenome", () => {
  it("stays within bounds", () => {
    const rnd = mulberry32(11);
    for (let i = 0; i < 200; i++) {
      const g = randomGenome(rnd);
      for (const key of ["mu", "sigma", "radius", "dt"] as const) {
        const [lo, hi] = GENE_BOUNDS[key];
        expect(g[key]).toBeGreaterThanOrEqual(lo);
        expect(g[key]).toBeLessThanOrEqual(hi);
      }
    }
  });

  it("samples on the sigma/mu band where Chan's species actually live", () => {
    // All twelve of Chan's rank-1 species satisfy sigma/mu in [0.10, 0.20].
    // Sampling the ratio rather than sigma independently puts new genomes
    // inside the life-bearing region instead of scattering them over a
    // mostly-dead 2D box (ASSUMPTIONS B5).
    const rnd = mulberry32(5);
    for (let i = 0; i < 300; i++) {
      const g = randomGenome(rnd);
      const ratio = g.sigma / g.mu;
      expect(ratio).toBeGreaterThanOrEqual(0.10);
      expect(ratio).toBeLessThanOrEqual(0.20);
    }
  });

  it("gives every fresh genome the same fixed radius and dt", () => {
    const rnd = mulberry32(6);
    const a = randomGenome(rnd);
    const b = randomGenome(rnd);
    expect(a.radius).toBe(b.radius);
    expect(a.dt).toBe(b.dt);
  });
});

describe("packGenomes", () => {
  it("lays out four floats per genome in declaration order", () => {
    // Must match the `Genome` struct in the WGSL exactly; a mismatch here is
    // silent and shows up as a world that simply refuses to come alive.
    const packed = packGenomes([BASE, { ...BASE, mu: 0.3 }]);

    expect(packed.length).toBe(8);
    expect(packed[0]).toBeCloseTo(0.15, 6);
    expect(packed[1]).toBeCloseTo(0.017, 6);
    expect(packed[2]).toBeCloseTo(FIXED_RADIUS, 6);
    expect(packed[3]).toBeCloseTo(0.1, 6);
    expect(packed[4]).toBeCloseTo(0.3, 6);
  });

  it("produces a buffer whose byte length is a multiple of 16", () => {
    // WebGPU requires 16-byte alignment for storage buffer array strides.
    const packed = packGenomes([BASE, BASE, BASE]);
    expect(packed.byteLength % 16).toBe(0);
  });
});
