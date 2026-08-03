import { describe, it, expect } from "vitest";
import { makeLayout, tileOf, sampleCoord } from "./tiling";

describe("makeLayout", () => {
  it("derives world size from tile count and tile size", () => {
    const l = makeLayout({ cols: 8, rows: 8, tileSize: 128 });
    expect(l.worldWidth).toBe(1024);
    expect(l.worldHeight).toBe(1024);
    expect(l.tileCount).toBe(64);
  });
});

describe("tileOf", () => {
  it("indexes tiles in row-major order", () => {
    const l = makeLayout({ cols: 4, rows: 4, tileSize: 16 });
    expect(tileOf(0, 0, l)).toBe(0);
    expect(tileOf(15, 15, l)).toBe(0); // still inside tile 0
    expect(tileOf(16, 0, l)).toBe(1); // first cell of the next tile across
    expect(tileOf(0, 16, l)).toBe(4); // first cell of the next tile down
    expect(tileOf(63, 63, l)).toBe(15); // last cell of the last tile
  });
});

describe("sampleCoord", () => {
  it("wraps within the tile, never into the neighbouring universe", () => {
    // THE critical invariant (ASSUMPTIONS B4). Tile 1 spans x in [16, 31].
    // Stepping one cell left from its left edge must land on x=31, its own
    // right edge, NOT on x=15 which belongs to tile 0.
    const l = makeLayout({ cols: 4, rows: 4, tileSize: 16 });

    expect(sampleCoord(16, 0, -1, 0, l).x).toBe(31);
    expect(sampleCoord(31, 0, +1, 0, l).x).toBe(16);
  });

  it("wraps vertically within the tile too", () => {
    const l = makeLayout({ cols: 4, rows: 4, tileSize: 16 });
    // Tile 4 spans y in [16, 31], x in [0, 15].
    expect(sampleCoord(0, 16, 0, -1, l).y).toBe(31);
    expect(sampleCoord(0, 31, 0, +1, l).y).toBe(16);
  });

  it("leaves an interior neighbour exactly where it lands", () => {
    const l = makeLayout({ cols: 4, rows: 4, tileSize: 16 });
    expect(sampleCoord(20, 20, 1, 1, l)).toEqual({ x: 21, y: 21 });
  });

  it("keeps every neighbour of every cell inside the origin's tile", () => {
    // Exhaustive: no offset within the radius may ever escape the tile.
    const l = makeLayout({ cols: 4, rows: 4, tileSize: 16 });
    const originTile = tileOf(20, 20, l);

    for (let dy = -40; dy <= 40; dy++) {
      for (let dx = -40; dx <= 40; dx++) {
        const s = sampleCoord(20, 20, dx, dy, l);
        expect(tileOf(s.x, s.y, l)).toBe(originTile);
      }
    }
  });
});
