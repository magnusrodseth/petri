import { bell } from "./lenia";

/**
 * Kernel lookup table shared by the CPU reference and the GPU shader.
 *
 * The inner neighbourhood loop runs (2R+1)^2 times per cell per step, which at
 * the sizes we run is hundreds of millions of iterations per frame. Evaluating
 * `sqrt` and `exp` in there is what turns this from a toy into a space heater.
 *
 * The table is indexed by *squared* normalised distance, so the shader needs
 * neither: `d2 = (dx*dx + dy*dy) / R^2` is pure integer arithmetic, and the
 * weight is one buffer read.
 */
// 512 entries left a worst-case convolution error of 1.6e-4. That sounds
// negligible until you remember sigma can be 0.001, which makes the growth
// curve steep enough to amplify it into a visible difference. 4096 entries is
// 16KB and drops the error by an order of magnitude.
export const LUT_SIZE = 4096;

/** Table of `bell(sqrt(t), 0.5, 0.15)` for `t` in `[0, 1]`. */
export function makeKernelLut(): Float32Array<ArrayBuffer> {
  const lut = new Float32Array(LUT_SIZE);
  for (let i = 0; i < LUT_SIZE; i++) {
    const d2 = i / (LUT_SIZE - 1);
    lut[i] = bell(Math.sqrt(d2), 0.5, 0.15);
  }
  return lut;
}

/**
 * Weight for a neighbour offset, looked up the same way the shader does it.
 * Anything strictly outside the disc is zero.
 */
export function lutWeight(
  lut: Float32Array,
  dx: number,
  dy: number,
  radius: number,
): number {
  const d2 = (dx * dx + dy * dy) / (radius * radius);
  if (d2 > 1) return 0;
  return lut[Math.round(d2 * (LUT_SIZE - 1))] ?? 0;
}

/**
 * Sum of the quantised weights over the disc, for one radius.
 *
 * Computed from the LUT rather than analytically so the normalisation matches
 * the quantisation exactly. Dividing by an "ideal" norm would leave a small
 * bias that shifts every genome's effective mu.
 */
export function kernelNorm(lut: Float32Array, radius: number): number {
  const r = Math.max(1, Math.floor(radius));
  let sum = 0;
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) sum += lutWeight(lut, dx, dy, r);
  }
  return sum;
}

/**
 * Normalisation constants for every radius the genome can take, packed for
 * upload. Index with `radius - minRadius`.
 */
export function kernelNorms(
  lut: Float32Array,
  minRadius: number,
  maxRadius: number,
): Float32Array<ArrayBuffer> {
  const out = new Float32Array(maxRadius - minRadius + 1);
  for (let r = minRadius; r <= maxRadius; r++) {
    out[r - minRadius] = kernelNorm(lut, r);
  }
  return out;
}
