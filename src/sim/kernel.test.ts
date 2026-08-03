import { describe, it, expect } from "vitest";
import { makeKernelLut, lutWeight, kernelNorm, LUT_SIZE } from "./kernel";
import { makeKernel, neighbourhoodMean, bell } from "./lenia";
import { makeSeed } from "./seed";
import { mulberry32 } from "./rng";

describe("makeKernelLut", () => {
  it("is indexed by squared distance so the shader needs no sqrt", () => {
    // Entry i corresponds to d^2 = i/(N-1), so the value there is
    // bell(sqrt(d^2), 0.5, 0.15). Checking the midpoint pins the convention:
    // getting this backwards produces a kernel that still looks plausible.
    const lut = makeKernelLut();
    const i = Math.round(0.25 * (LUT_SIZE - 1)); // d^2 = 0.25 -> d = 0.5

    expect(lut[i]).toBeCloseTo(bell(0.5, 0.5, 0.15), 3);
  });

  it("peaks at d = 0.5, which is d^2 = 0.25", () => {
    const lut = makeKernelLut();
    let bestIdx = 0;
    lut.forEach((v, i) => {
      if (v > lut[bestIdx]!) bestIdx = i;
    });

    expect(bestIdx / (LUT_SIZE - 1)).toBeCloseTo(0.25, 2);
  });
});

describe("lutWeight", () => {
  it("approximates the exact kernel closely enough to be indistinguishable", () => {
    const lut = makeKernelLut();
    const r = 12;
    const exact = makeKernel(r);
    const exactNorm = 1; // makeKernel is already normalised
    const norm = kernelNorm(lut, r);

    let worst = 0;
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const a = exact.weights[(dy + r) * exact.size + (dx + r)]! / exactNorm;
        const b = lutWeight(lut, dx, dy, r) / norm;
        worst = Math.max(worst, Math.abs(a - b));
      }
    }

    expect(worst).toBeLessThan(1e-4);
  });

  it("is exactly zero outside the disc", () => {
    const lut = makeKernelLut();
    expect(lutWeight(lut, 13, 13, 12)).toBe(0);
  });
});

describe("kernelNorm", () => {
  it("normalises a uniform field back to its own value", () => {
    // The single property that matters: sum(w)/norm == 1, so a constant field
    // convolves to that same constant. If this drifts, every genome's
    // effective mu shifts and the whole parameter space moves under us.
    const lut = makeKernelLut();

    for (const r of [4, 7, 10, 12]) {
      const norm = kernelNorm(lut, r);
      let sum = 0;
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) sum += lutWeight(lut, dx, dy, r);
      }
      expect(sum / norm).toBeCloseTo(1, 6);
    }
  });

  it("agrees with the exact kernel on a real field", () => {
    // End-to-end: the LUT convolution must match the tested exact one.
    const n = 48;
    const field = makeSeed(n, mulberry32(4));
    const r = 10;
    const lut = makeKernelLut();
    const norm = kernelNorm(lut, r);

    const exact = neighbourhoodMean(field, n, n, makeKernel(r));

    let worst = 0;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        let u = 0;
        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++) {
            const w = lutWeight(lut, dx, dy, r);
            if (w === 0) continue;
            const sx = (((x + dx) % n) + n) % n;
            const sy = (((y + dy) % n) + n) % n;
            u += w * field[sy * n + sx]!;
          }
        }
        worst = Math.max(worst, Math.abs(u / norm - exact[y * n + x]!));
      }
    }

    expect(worst).toBeLessThan(1e-4);
  });
});
