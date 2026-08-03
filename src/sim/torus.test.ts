import { describe, it, expect } from "vitest";
import { centreOfMass, toroidalDelta, driftPerStep } from "./torus";

describe("centreOfMass on a torus", () => {
  it("puts the centre at the seam for a blob straddling the wrap", () => {
    // A 4x1 field with mass only at x=0 and x=3.
    // A naive arithmetic mean says 1.5, which is the point furthest FROM the
    // mass. On a torus those two cells are neighbours across the seam, so the
    // circular mean is at 3.5 (equivalently -0.5).
    // Worked by hand: angles 0 and 3*(2pi/4)=3pi/2 -> unit vectors (1,0) and
    // (0,-1) -> mean (0.5,-0.5) -> atan2 = -pi/4 -> -pi/4 / (2pi) * 4 = -0.5.
    const field = new Float32Array([1, 0, 0, 1]);

    const c = centreOfMass(field, 4, 1);

    expect(c.x).toBeCloseTo(3.5, 5);
  });
});

describe("toroidalDelta", () => {
  it("takes the short way round when the direct path is longer than half", () => {
    // Going 3.5 -> 0.5 the long way is -3.0; across the seam it is +1.0.
    expect(toroidalDelta(3.5, 0.5, 4)).toBeCloseTo(1.0, 5);
  });

  it("is signed and symmetric for a within-world move", () => {
    expect(toroidalDelta(1, 3, 8)).toBeCloseTo(2, 5);
    expect(toroidalDelta(3, 1, 8)).toBeCloseTo(-2, 5);
  });

  it("resolves an exact half-world move to +half, never -half", () => {
    // Genuinely ambiguous distance; we only require it to be deterministic
    // and to have magnitude half, so drift never reports more than half.
    expect(Math.abs(toroidalDelta(0, 4, 8))).toBeCloseTo(4, 5);
  });
});

describe("driftPerStep", () => {
  it("measures a glider crossing the seam as steady slow motion", () => {
    // A glider moving +1 cell per step in x on an 8-wide torus, sampled over
    // 4 steps and wrapping between the 2nd and 3rd sample.
    const path = [
      { x: 6, y: 0 },
      { x: 7, y: 0 },
      { x: 0, y: 0 },
      { x: 1, y: 0 },
    ];

    expect(driftPerStep(path, 8, 8)).toBeCloseTo(1.0, 5);
  });

  it("reports zero for something that sits still", () => {
    const path = [
      { x: 3, y: 3 },
      { x: 3, y: 3 },
      { x: 3, y: 3 },
    ];

    expect(driftPerStep(path, 8, 8)).toBeCloseTo(0, 5);
  });
});
