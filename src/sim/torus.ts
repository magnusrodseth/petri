/** A point in tile-local coordinates. */
export interface Vec2 {
  x: number;
  y: number;
}

/**
 * Centre of mass of a scalar field on a torus, via the circular mean.
 *
 * Each axis is mapped onto a circle, the mass-weighted unit vectors are
 * averaged, and the resulting angle is mapped back. This is the only correct
 * way to average positions that wrap: an arithmetic mean of a blob straddling
 * the seam lands on the far side of the world (see ASSUMPTIONS C3).
 */
export function centreOfMass(
  field: Float32Array,
  width: number,
  height: number,
): Vec2 {
  const tauOverW = (Math.PI * 2) / width;
  const tauOverH = (Math.PI * 2) / height;

  let sxCos = 0;
  let sxSin = 0;
  let syCos = 0;
  let sySin = 0;

  for (let y = 0; y < height; y++) {
    const ay = y * tauOverH;
    const cosY = Math.cos(ay);
    const sinY = Math.sin(ay);
    for (let x = 0; x < width; x++) {
      const m = field[y * width + x] ?? 0;
      if (m === 0) continue;
      const ax = x * tauOverW;
      sxCos += m * Math.cos(ax);
      sxSin += m * Math.sin(ax);
      syCos += m * cosY;
      sySin += m * sinY;
    }
  }

  return {
    x: angleToCoord(Math.atan2(sxSin, sxCos), width),
    y: angleToCoord(Math.atan2(sySin, syCos), height),
  };
}

function angleToCoord(angle: number, size: number): number {
  const raw = (angle / (Math.PI * 2)) * size;
  return ((raw % size) + size) % size;
}

/**
 * Signed shortest displacement from `a` to `b` on a circle of circumference
 * `size`. Result is always in `(-size/2, size/2]`, so a wrap event reads as a
 * small step rather than a world-sized jump (see ASSUMPTIONS C4).
 */
export function toroidalDelta(a: number, b: number, size: number): number {
  const half = size / 2;
  const raw = (((b - a) % size) + size) % size;
  return raw > half ? raw - size : raw;
}

/**
 * Mean speed of a centre of mass over a sampled path, in cells per step.
 *
 * Consecutive samples are differenced with `toroidalDelta`, so a trajectory
 * that wraps is still reported as steady motion. This is the cheap O(n)
 * stand-in for a full cross-correlation (see ASSUMPTIONS C2).
 */
export function driftPerStep(
  path: readonly Vec2[],
  width: number,
  height: number,
): number {
  if (path.length < 2) return 0;

  let total = 0;
  for (let i = 1; i < path.length; i++) {
    const prev = path[i - 1]!;
    const curr = path[i]!;
    const dx = toroidalDelta(prev.x, curr.x, width);
    const dy = toroidalDelta(prev.y, curr.y, height);
    total += Math.hypot(dx, dy);
  }
  return total / (path.length - 1);
}
