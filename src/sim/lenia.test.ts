import { describe, it, expect } from "vitest";
import {
  makeKernel,
  leniaStep,
  neighbourhoodMean,
  type Genome,
} from "./lenia";

/** Chan 2018's canonical orbium-ish parameters; alive, not saturated. */
const ALIVE: Genome = { mu: 0.15, sigma: 0.017, radius: 13, dt: 0.1 };

describe("makeKernel", () => {
  it("normalises to unit sum so the neighbourhood mean is in [0,1]", () => {
    const k = makeKernel(13);
    const sum = k.weights.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 6);
  });

  it("is a ring: the heaviest weight sits near half the radius", () => {
    // Chan's kernel core is bell(r/R, 0.5, 0.15), so the continuous maximum is
    // at r = R/2. The discrete argmax is whichever lattice point lands nearest
    // that circle, which is usually a diagonal, so assert on its DISTANCE
    // rather than on a specific cell.
    const r = 13;
    const k = makeKernel(r);

    let best = -1;
    let bestIdx = 0;
    k.weights.forEach((w, i) => {
      if (w > best) {
        best = w;
        bestIdx = i;
      }
    });
    const dx = (bestIdx % k.size) - r;
    const dy = Math.floor(bestIdx / k.size) - r;

    expect(Math.hypot(dx, dy) / r).toBeCloseTo(0.5, 1);
  });

  it("suppresses the centre so cells do not simply feed on themselves", () => {
    const k = makeKernel(13);
    const centre = k.weights[13 * k.size + 13]!;
    expect(centre).toBeLessThan(Math.max(...k.weights) * 0.01);
  });

  it("is exactly zero beyond the radius, and nonzero exactly on it", () => {
    // The support is r/R <= 1, so a cell at distance exactly R is the last one
    // included (with a tiny weight); the corners are outside and cut to zero.
    const r = 6;
    const k = makeKernel(r);

    expect(k.weights[0]).toBe(0); // corner, distance r*sqrt(2) > r
    expect(k.weights[k.size * r]).toBeGreaterThan(0); // (-r, 0), distance == r
    expect(k.weights[k.size * r]).toBeLessThan(Math.max(...k.weights) * 0.01);
  });
});

describe("leniaStep", () => {
  it("leaves an empty world empty", () => {
    // With mu=0.15 the growth at u=0 is 2*bell(0,0.15,0.017)-1 which is -1,
    // and clamping at zero means nothing can appear from nothing.
    const field = new Float32Array(32 * 32);

    const next = leniaStep(field, 32, 32, ALIVE);

    expect(Math.max(...next)).toBe(0);
  });

  it("decays a fully saturated world instead of holding it", () => {
    // A field of all ones has neighbourhood mean 1, far above mu, so growth
    // is -1 everywhere and the world must lose mass.
    const field = new Float32Array(32 * 32).fill(1);

    const next = leniaStep(field, 32, 32, ALIVE);

    expect(next[0]).toBeCloseTo(1 - ALIVE.dt, 5);
  });

  it("preserves the 4-fold symmetry of a centred disc", () => {
    // Catches off-by-one and axis-swap bugs in the neighbourhood loop: an
    // isotropic rule acting on a symmetric seed must stay symmetric.
    const w = 32;
    const field = new Float32Array(w * w);
    const c = (w - 1) / 2;
    for (let y = 0; y < w; y++) {
      for (let x = 0; x < w; x++) {
        if (Math.hypot(x - c, y - c) < 6) field[y * w + x] = 0.5;
      }
    }

    const next = leniaStep(field, w, w, ALIVE);

    for (let y = 0; y < w; y++) {
      for (let x = 0; x < w; x++) {
        // rotate 90 degrees about the centre: (x,y) -> (w-1-y, x)
        expect(next[x * w + (w - 1 - y)]).toBeCloseTo(next[y * w + x]!, 6);
      }
    }
  });

});

describe("neighbourhoodMean", () => {
  it("wraps toroidally, so a corner seed reaches the opposite corner", () => {
    const w = 32;
    const field = new Float32Array(w * w);
    field[0] = 1; // single cell at the top-left corner
    const k = makeKernel(4);

    const u = neighbourhoodMean(field, w, w, k);

    // (w-2, w-2) is 2 cells from the seed across BOTH seams, inside radius 4,
    // so it must pick up weight. The middle of the world is far outside the
    // radius by every route and must stay exactly zero.
    expect(u[(w - 2) * w + (w - 2)]!).toBeGreaterThan(0);
    expect(u[(w / 2) * w + w / 2]!).toBe(0);
  });

  it("returns the field's mean everywhere when the field is uniform", () => {
    // Unit-sum kernel convolved with a constant must reproduce the constant,
    // which is an independent check that normalisation and wrapping agree.
    const w = 16;
    const field = new Float32Array(w * w).fill(0.37);

    const u = neighbourhoodMean(field, w, w, makeKernel(5));

    expect(u[0]).toBeCloseTo(0.37, 6);
    expect(u[8 * w + 8]).toBeCloseTo(0.37, 6);
  });
});
