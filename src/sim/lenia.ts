/**
 * Lenia: a continuous cellular automaton (Chan 2018).
 *
 * This is the CPU reference implementation. It exists to pin down the rule
 * with tests; the GPU port in `gpu/lenia.wgsl` must agree with it.
 */

/** The four evolvable parameters. This is the whole genome. */
export interface Genome {
  /** Growth centre: the neighbourhood density that grows fastest. */
  mu: number;
  /** Growth width: how tolerant the rule is around `mu`. */
  sigma: number;
  /** Neighbourhood radius in cells. */
  radius: number;
  /** Euler integration step. */
  dt: number;
}

export interface Kernel {
  /** Neighbourhood radius in cells. */
  radius: number;
  /** Side length of the square weight array, `2 * radius + 1`. */
  size: number;
  /** Row-major weights, normalised to sum to 1. */
  weights: Float32Array;
}

/** Gaussian bump, `1` at `x === m`, falling off over `s`. */
export function bell(x: number, m: number, s: number): number {
  const d = (x - m) / s;
  return Math.exp(-0.5 * d * d);
}

/**
 * Chan's kernel core: a ring peaking at half the radius, hard-clipped to a
 * disc, normalised to unit sum (see ASSUMPTIONS B2).
 */
export function makeKernel(radius: number): Kernel {
  const r = Math.max(1, Math.floor(radius));
  const size = 2 * r + 1;
  const weights = new Float32Array(size * size);

  let sum = 0;
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      const d = Math.hypot(dx, dy) / r;
      const w = d > 1 ? 0 : bell(d, 0.5, 0.15);
      weights[(dy + r) * size + (dx + r)] = w;
      sum += w;
    }
  }
  for (let i = 0; i < weights.length; i++) weights[i]! /= sum;

  return { radius: r, size, weights };
}

/**
 * Kernel-weighted neighbourhood mean over a toroidal field.
 *
 * Split out from `leniaStep` because it is the half the WGSL port is most
 * likely to get wrong (indexing, wrapping), and testing it through the growth
 * nonlinearity is useless: growth saturates to -1 for sparse fields and
 * clamping then erases the differences you were trying to observe.
 */
export function neighbourhoodMean(
  field: Float32Array,
  width: number,
  height: number,
  kernel: Kernel,
): Float32Array {
  const out = new Float32Array(field.length);
  const r = kernel.radius;
  const { size, weights } = kernel;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let u = 0;
      for (let dy = -r; dy <= r; dy++) {
        const sy = (((y + dy) % height) + height) % height;
        for (let dx = -r; dx <= r; dx++) {
          const w = weights[(dy + r) * size + (dx + r)]!;
          if (w === 0) continue;
          const sx = (((x + dx) % width) + width) % width;
          u += w * field[sy * width + sx]!;
        }
      }
      out[y * width + x] = u;
    }
  }

  return out;
}

/**
 * One Lenia step over a toroidal field.
 *
 * `u` is the kernel-weighted neighbourhood mean; growth maps it through a bell
 * curve into `[-1, 1]`, and the state integrates that with a forward Euler
 * step, clamped to `[0, 1]` (see ASSUMPTIONS B1).
 */
export function leniaStep(
  field: Float32Array,
  width: number,
  height: number,
  genome: Genome,
  kernel: Kernel = makeKernel(genome.radius),
): Float32Array {
  const u = neighbourhoodMean(field, width, height, kernel);
  const next = new Float32Array(field.length);

  for (let i = 0; i < field.length; i++) {
    const growth = 2 * bell(u[i]!, genome.mu, genome.sigma) - 1;
    next[i] = Math.min(1, Math.max(0, field[i]! + genome.dt * growth));
  }

  return next;
}
