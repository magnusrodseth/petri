import { describe, it, expect } from "vitest";
import { wellName, wellRow, wellCol } from "./plate";

describe("wellName", () => {
  it("labels wells the way a culture plate does, row letter then column", () => {
    expect(wellName(0, 8)).toBe("A1");
    expect(wellName(7, 8)).toBe("A8");
    expect(wellName(8, 8)).toBe("B1");
    expect(wellName(63, 8)).toBe("H8");
  });

  it("counts columns from one, not zero, because plates do", () => {
    expect(wellName(1, 8)).toBe("A2");
  });

  it("returns a dash for no selection rather than an invalid well", () => {
    expect(wellName(-1, 8)).toBe("--");
  });
});

describe("wellRow and wellCol", () => {
  it("decompose an index into plate coordinates", () => {
    expect(wellRow(29, 8)).toBe(3); // row D
    expect(wellCol(29, 8)).toBe(5); // column 6, zero-based 5
  });
});
