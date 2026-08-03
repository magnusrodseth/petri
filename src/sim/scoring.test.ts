import { describe, it, expect } from "vitest";
import { decodeStats, scoreTile, DEFAULT_WEIGHTS } from "./scoring";
import { mean, structureScore, activityScore } from "./fitness";
import { centreOfMass } from "./torus";
import { makeSeed } from "./seed";
import { mulberry32 } from "./rng";

const N = 16;

/**
 * Compute the raw accumulators exactly the way `reduce.wgsl` does, so the test
 * can check the CPU-side algebra that turns them back into scores. If the
 * shader and this helper ever disagree the browser check will show it; what is
 * pinned here is that moment-based scores equal directly-computed ones.
 */
function rawMoments(
  curr: Float32Array,
  prev: Float32Array,
  size: number,
): Float32Array {
  const out = new Float32Array(8);
  const k = (Math.PI * 2) / size;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = curr[y * size + x]!;
      const p = prev[y * size + x]!;
      const right = curr[y * size + ((x + 1) % size)]!;
      const down = curr[((y + 1) % size) * size + x]!;

      out[0]! += c;
      out[1]! += c * c;
      out[2]! += c * (right + down) * 0.5;
      out[3]! += Math.abs(c - p);
      out[4]! += c * Math.cos(x * k);
      out[5]! += c * Math.sin(x * k);
      out[6]! += c * Math.cos(y * k);
      out[7]! += c * Math.sin(y * k);
    }
  }
  return out;
}

const FIELD = makeSeed(N, mulberry32(21));
const PREV = makeSeed(N, mulberry32(22));

describe("decodeStats", () => {
  it("recovers the mean", () => {
    const s = decodeStats(rawMoments(FIELD, PREV, N), 0, N);
    expect(s.mean).toBeCloseTo(mean(FIELD), 5);
  });

  it("recovers the activity", () => {
    const s = decodeStats(rawMoments(FIELD, PREV, N), 0, N);
    expect(s.activity).toBeCloseTo(activityScore(PREV, FIELD), 5);
  });

  it("recovers the structure score from raw moments", () => {
    // The GPU accumulates sum(c), sum(c^2) and sum(c*neighbour); turning those
    // into a correlation uses cov = E[c*n] - m^2 and var = E[c^2] - m^2. This
    // asserts that algebra agrees with the directly-computed version.
    const s = decodeStats(rawMoments(FIELD, PREV, N), 0, N);
    expect(s.structure).toBeCloseTo(structureScore(FIELD, N, N), 4);
  });

  it("recovers the toroidal centre of mass", () => {
    const s = decodeStats(rawMoments(FIELD, PREV, N), 0, N);
    const expected = centreOfMass(FIELD, N, N);

    expect(s.com.x).toBeCloseTo(expected.x, 4);
    expect(s.com.y).toBeCloseTo(expected.y, 4);
  });

  it("reads the right tile out of a packed multi-tile buffer", () => {
    const a = rawMoments(FIELD, PREV, N);
    const b = rawMoments(PREV, FIELD, N);
    const packed = new Float32Array(16);
    packed.set(a, 0);
    packed.set(b, 8);

    expect(decodeStats(packed, 1, N).mean).toBeCloseTo(mean(PREV), 5);
  });

  it("survives a completely dead tile without producing NaN", () => {
    // An all-zero tile has zero variance and zero mass, so both the structure
    // ratio and the centre-of-mass angle are undefined. A NaN here would
    // propagate into the sort and scramble selection.
    const dead = new Float32Array(N * N);
    const s = decodeStats(rawMoments(dead, dead, N), 0, N);

    expect(Number.isFinite(s.mean)).toBe(true);
    expect(Number.isFinite(s.structure)).toBe(true);
    expect(Number.isFinite(s.com.x)).toBe(true);
    expect(Number.isFinite(scoreTile(s, 0, DEFAULT_WEIGHTS))).toBe(true);
  });
});

describe("scoreTile", () => {
  it("scores a dead tile below a living one", () => {
    const dead = decodeStats(
      rawMoments(new Float32Array(N * N), new Float32Array(N * N), N),
      0,
      N,
    );
    const alive = decodeStats(rawMoments(FIELD, PREV, N), 0, N);

    expect(scoreTile(alive, 0, DEFAULT_WEIGHTS)).toBeGreaterThan(
      scoreTile(dead, 0, DEFAULT_WEIGHTS),
    );
  });

  it("rewards drift when locomotion is weighted", () => {
    const s = decodeStats(rawMoments(FIELD, PREV, N), 0, N);
    const weights = {
      mass: 0,
      activity: 0,
      structure: 0,
      locomotion: 1,
    };

    expect(scoreTile(s, 0.5, weights)).toBeGreaterThan(
      scoreTile(s, 0, weights),
    );
  });

  it("ignores a term whose weight is zero", () => {
    const s = decodeStats(rawMoments(FIELD, PREV, N), 0, N);
    const off = { mass: 1, activity: 0, structure: 0, locomotion: 0 };

    expect(scoreTile(s, 5, off)).toBeCloseTo(scoreTile(s, 0, off), 6);
  });

  it("returns zero when every weight is zero rather than dividing by zero", () => {
    const s = decodeStats(rawMoments(FIELD, PREV, N), 0, N);
    const none = { mass: 0, activity: 0, structure: 0, locomotion: 0 };

    expect(scoreTile(s, 1, none)).toBe(0);
  });
});
