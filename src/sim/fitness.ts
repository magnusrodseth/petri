/**
 * Fitness terms. Each returns roughly `[0, 1]`, higher is better, so they can
 * be mixed with user-tunable weights.
 *
 * The terms are deliberately in tension: `activity` alone selects for white
 * noise, `structure` alone selects for a frozen blob, and `mass` alone selects
 * for a uniform grey. Only the combination selects for something alive.
 */

/** Target band for mean density, and the softness of its shoulders. */
const MASS_LOW = 0.05;
const MASS_HIGH = 0.6;
// Tight enough that a dead field actually scores near zero. At 0.04 the
// shoulders were so wide that an empty world still scored 0.22.
const MASS_SOFTNESS = 0.012;

export function mean(field: Float32Array): number {
  let s = 0;
  for (let i = 0; i < field.length; i++) s += field[i]!;
  return s / field.length;
}

/**
 * Rewards a field that is neither dead nor saturated (ASSUMPTIONS D1).
 *
 * A hard in-band test would give selection a flat landscape with a cliff, and
 * nothing to climb. This is a plateau with smooth logistic shoulders instead,
 * so a nearly-dead tile still scores better than a completely dead one.
 */
export function massScore(field: Float32Array): number {
  return massFromMean(mean(field));
}

/**
 * The mass term computed straight from a mean density.
 *
 * Split out because the GPU reduction already has the mean and never
 * materialises the field on the CPU.
 */
export function massFromMean(m: number): number {
  const rising = 1 / (1 + Math.exp(-(m - MASS_LOW) / MASS_SOFTNESS));
  const falling = 1 / (1 + Math.exp((m - MASS_HIGH) / MASS_SOFTNESS));
  return rising * falling;
}

/** Mean absolute change between successive frames (ASSUMPTIONS D2). */
export function activityScore(
  prev: Float32Array,
  curr: Float32Array,
): number {
  let s = 0;
  for (let i = 0; i < curr.length; i++) s += Math.abs(curr[i]! - prev[i]!);
  return s / curr.length;
}

/**
 * Lag-1 spatial autocorrelation, averaged over both axes (ASSUMPTIONS D3).
 *
 * White noise decorrelates immediately and scores ~0; smooth structures score
 * close to 1. A flat field has zero variance, which would be 0/0, so it is
 * reported as 0: a uniform grey has no structure worth selecting for.
 */
export function structureScore(
  field: Float32Array,
  width: number,
  height: number,
): number {
  const m = mean(field);

  let variance = 0;
  for (let i = 0; i < field.length; i++) {
    const d = field[i]! - m;
    variance += d * d;
  }
  if (variance < 1e-12) return 0;

  let covariance = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const c = field[y * width + x]! - m;
      const right = field[y * width + ((x + 1) % width)]! - m;
      const down = field[((y + 1) % height) * width + x]! - m;
      covariance += c * (right + down) * 0.5;
    }
  }

  return Math.max(0, Math.min(1, covariance / variance));
}
