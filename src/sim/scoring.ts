import { massFromMean } from "./fitness";
import type { Vec2 } from "./torus";
import { STAT_SLOTS_COUNT } from "./constants";

export interface Weights {
  mass: number;
  activity: number;
  structure: number;
  locomotion: number;
}

/**
 * A balance that actually finds moving organisms.
 *
 * Mass is the gatekeeper: a tile that is dead or saturated should not score
 * regardless of how it does elsewhere. Structure outweighs activity so the
 * population does not collapse into white noise, which is the failure mode of
 * an activity-led objective.
 */
export const DEFAULT_WEIGHTS: Weights = {
  mass: 1.0,
  activity: 0.4,
  structure: 1.2,
  locomotion: 1.5,
};

export interface TileStats {
  mean: number;
  variance: number;
  /** Lag-1 spatial autocorrelation, clamped to [0,1]. */
  structure: number;
  /** Mean absolute change since the previous frame. */
  activity: number;
  /** Toroidal centre of mass, in tile-local coordinates. */
  com: Vec2;
}

/** Speed above which the locomotion term is considered maxed out, in cells/step. */
export const DRIFT_SATURATION = 0.35;

/**
 * Turn one tile's raw GPU accumulators into interpretable statistics.
 *
 * The shader emits sums rather than finished scores, so the algebra that
 * converts them lives here where it can be tested against the direct
 * implementations in `fitness.ts`.
 */
export function decodeStats(
  raw: Float32Array,
  tileIndex: number,
  tileSize: number,
): TileStats {
  const base = tileIndex * STAT_SLOTS_COUNT;
  const n = tileSize * tileSize;

  const sumC = raw[base + 0] ?? 0;
  const sumC2 = raw[base + 1] ?? 0;
  const sumNb = raw[base + 2] ?? 0;
  const sumAct = raw[base + 3] ?? 0;
  const cosX = raw[base + 4] ?? 0;
  const sinX = raw[base + 5] ?? 0;
  const cosY = raw[base + 6] ?? 0;
  const sinY = raw[base + 7] ?? 0;

  const mean = sumC / n;
  // var = E[c^2] - E[c]^2, cov = E[c*neighbour] - E[c]^2. Both can go slightly
  // negative through floating-point cancellation on a near-uniform tile.
  const variance = Math.max(0, sumC2 / n - mean * mean);
  const covariance = sumNb / n - mean * mean;

  const structure =
    variance < 1e-9 ? 0 : Math.max(0, Math.min(1, covariance / variance));

  return {
    mean,
    variance,
    structure,
    activity: sumAct / n,
    com: {
      x: angleToCoord(Math.atan2(sinX, cosX), tileSize),
      y: angleToCoord(Math.atan2(sinY, cosY), tileSize),
    },
  };
}

function angleToCoord(angle: number, size: number): number {
  const raw = (angle / (Math.PI * 2)) * size;
  return ((raw % size) + size) % size;
}

/**
 * Weighted fitness for one tile.
 *
 * A weighted mean rather than a sum, so changing one slider does not silently
 * rescale the whole population's scores.
 */
export function scoreTile(
  stats: TileStats,
  drift: number,
  weights: Weights,
): number {
  const total =
    weights.mass + weights.activity + weights.structure + weights.locomotion;
  if (total <= 0) return 0;

  const locomotion = Math.min(1, drift / DRIFT_SATURATION);
  const sum =
    weights.mass * massFromMean(stats.mean) +
    weights.activity * Math.min(1, stats.activity * 8) +
    weights.structure * stats.structure +
    weights.locomotion * locomotion;

  return sum / total;
}
