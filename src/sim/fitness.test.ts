import { describe, it, expect } from "vitest";
import { massScore, activityScore, structureScore } from "./fitness";
import { mulberry32 } from "./rng";

function noise(n: number, seed = 1): Float32Array {
  const rnd = mulberry32(seed);
  const f = new Float32Array(n);
  for (let i = 0; i < n; i++) f[i] = rnd();
  return f;
}

/** Smooth blobby field: a low-frequency sine product, mapped into [0,1]. */
function smooth(w: number): Float32Array {
  const f = new Float32Array(w * w);
  for (let y = 0; y < w; y++) {
    for (let x = 0; x < w; x++) {
      const v =
        Math.sin((x / w) * Math.PI * 2) * Math.sin((y / w) * Math.PI * 2);
      f[y * w + x] = (v + 1) / 2;
    }
  }
  return f;
}

describe("massScore", () => {
  it("peaks inside the live band and dies at both extremes", () => {
    const empty = new Float32Array(256);
    const saturated = new Float32Array(256).fill(1);
    const healthy = new Float32Array(256).fill(0.25);

    expect(massScore(healthy)).toBeGreaterThan(0.9);
    expect(massScore(empty)).toBeLessThan(0.05);
    expect(massScore(saturated)).toBeLessThan(0.05);
  });

  it("is smooth, so selection has a gradient to climb", () => {
    // Approaching the band from below must increase monotonically.
    const at = (v: number) => massScore(new Float32Array(256).fill(v));
    expect(at(0.02)).toBeLessThan(at(0.06));
    expect(at(0.06)).toBeLessThan(at(0.15));
  });
});

describe("activityScore", () => {
  it("is zero for a frozen field and positive for a changing one", () => {
    const a = smooth(16);
    const b = new Float32Array(a).map((v) => Math.min(1, v + 0.1));

    expect(activityScore(a, a)).toBe(0);
    expect(activityScore(a, b)).toBeGreaterThan(0);
  });

  it("saturates for a field that completely rewrites itself", () => {
    const zeros = new Float32Array(256);
    const ones = new Float32Array(256).fill(1);
    expect(activityScore(zeros, ones)).toBeCloseTo(1, 6);
  });
});

describe("structureScore", () => {
  it("separates smooth organisms from white noise", () => {
    // This is the term that stops the population evolving into static.
    const w = 32;

    expect(structureScore(smooth(w), w, w)).toBeGreaterThan(0.9);
    expect(structureScore(noise(w * w), w, w)).toBeLessThan(0.2);
  });

  it("is defined (not NaN) for a completely uniform field", () => {
    // Zero variance would divide by zero; a flat field has no structure to
    // speak of, and must not poison the whole fitness sum with NaN.
    const flat = new Float32Array(256).fill(0.4);
    const s = structureScore(flat, 16, 16);

    expect(Number.isFinite(s)).toBe(true);
  });
});
