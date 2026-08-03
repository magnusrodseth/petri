import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  WORKGROUP,
  MIN_RADIUS,
  MAX_RADIUS,
  APRON,
  WORLD,
  STAT_SLOTS_COUNT,
  WORKGROUP_STORAGE_LIMIT,
} from "./constants";
import { GENE_BOUNDS } from "./genome";
import { LUT_SIZE } from "./kernel";

const read = (rel: string) =>
  readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

const leniaSrc = read("../gpu/shaders/lenia.wgsl");
const reduceSrc = read("../gpu/shaders/reduce.wgsl");

/** Pull `const NAME: type = value;` out of WGSL source. */
function wgslConst(src: string, name: string): number {
  const m = src.match(new RegExp(`const\\s+${name}\\s*:\\s*\\w+\\s*=\\s*([0-9.]+)`));
  if (!m) throw new Error(`could not find WGSL const ${name}`);
  return Number(m[1]);
}

describe("TypeScript and WGSL agree", () => {
  it("uses the same workgroup size", () => {
    expect(wgslConst(leniaSrc, "WG")).toBe(WORKGROUP);
    expect(leniaSrc).toContain(`@workgroup_size(${WORKGROUP}, ${WORKGROUP})`);
  });

  it("uses the same radius limits", () => {
    expect(wgslConst(leniaSrc, "MIN_R")).toBe(MIN_RADIUS);
    expect(wgslConst(leniaSrc, "MAX_R")).toBe(MAX_RADIUS);
  });

  it("uses the same apron size", () => {
    expect(wgslConst(leniaSrc, "APRON")).toBe(APRON);
  });

  it("uses a LUT index range matching the table length", () => {
    expect(wgslConst(leniaSrc, "LUT_MAX")).toBe(LUT_SIZE - 1);
  });

  it("declares a shared cache big enough for the apron", () => {
    const m = leniaSrc.match(/var<workgroup>\s+cache:\s*array<f32,\s*(\d+)>/);
    expect(m).not.toBeNull();
    expect(Number(m![1])).toBe(APRON * APRON);
  });

  it("uses the same per-tile stat slot count", () => {
    expect(wgslConst(reduceSrc, "SLOTS")).toBe(STAT_SLOTS_COUNT);
  });

  it("bounds the genome's radius to what the shader can index", () => {
    // A radius above MAX_R would read outside the apron the workgroup loaded.
    expect(GENE_BOUNDS.radius).toEqual([MIN_RADIUS, MAX_RADIUS]);
  });
});

describe("world geometry is valid", () => {
  it("keeps tiles a whole number of workgroups wide", () => {
    // If a workgroup straddled two tiles it would use one genome for cells
    // belonging to two different universes, and the populations would stop
    // being independent.
    expect(WORLD.tileSize % WORKGROUP).toBe(0);
  });

  it("fits the shared cache inside the guaranteed workgroup storage limit", () => {
    expect(APRON * APRON * 4).toBeLessThanOrEqual(WORKGROUP_STORAGE_LIMIT);
  });

  it("keeps texture rows 256-byte aligned for writeTexture", () => {
    // r32float is 4 bytes; a tile row must be a multiple of 256 bytes to be a
    // safe bytesPerRow for per-tile reseeding.
    expect((WORLD.tileSize * 4) % 256).toBe(0);
  });
});
