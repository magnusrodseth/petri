import { describe, it, expect } from "vitest";
import { makeSeed } from "./seed";
import { mulberry32 } from "./rng";
import { structureScore } from "./fitness";

describe("makeSeed", () => {
  it("fills the whole tile with values in [0,1]", () => {
    const s = makeSeed(64, mulberry32(1));

    expect(s.length).toBe(64 * 64);
    for (const v of s) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
  });

  it("is reproducible from the same seed", () => {
    expect(Array.from(makeSeed(32, mulberry32(7)))).toEqual(
      Array.from(makeSeed(32, mulberry32(7))),
    );
  });

  it("is not empty and not saturated", () => {
    const s = makeSeed(64, mulberry32(3));
    const mean = s.reduce((a, b) => a + b, 0) / s.length;

    expect(mean).toBeGreaterThan(0.02);
    expect(mean).toBeLessThan(0.5);
  });

  it("is smooth rather than white noise", () => {
    // A white-noise seed gives Lenia nothing to grab: the neighbourhood mean is
    // flat everywhere near the field average, so the growth term is uniform and
    // the world dies on the first step regardless of genome.
    const s = makeSeed(64, mulberry32(9));

    expect(structureScore(s, 64, 64)).toBeGreaterThan(0.7);
  });
});
