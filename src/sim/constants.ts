/**
 * Values duplicated between TypeScript and WGSL.
 *
 * WGSL has no imports, so these exist in both places. `constants.test.ts`
 * parses the shader source and fails if the two ever drift, because a silent
 * mismatch here does not crash: it just produces a world that quietly refuses
 * to come alive.
 */

/** Accumulators the reduction emits per tile. Matches `SLOTS` in reduce.wgsl. */
export const STAT_SLOTS_COUNT = 8;

/** Compute workgroup edge. Matches `WG` and `@workgroup_size` in lenia.wgsl. */
export const WORKGROUP = 16;

/** Neighbourhood radius limits. Match `MIN_R` / `MAX_R` in lenia.wgsl. */
export const MIN_RADIUS = 4;
export const MAX_RADIUS = 12;

/** Edge of the shared-memory block a workgroup loads. Matches `APRON`. */
export const APRON = WORKGROUP + 2 * MAX_RADIUS;

/** WebGPU's guaranteed minimum for `maxComputeWorkgroupStorageSize`, in bytes. */
export const WORKGROUP_STORAGE_LIMIT = 16384;

/**
 * World geometry.
 *
 * 8x8 universes of 64x64. The first version ran 8x8 of 128x128 with radius 13
 * and four steps a frame, which works out at 183 billion texel reads per
 * second and made the whole machine stutter. This is roughly 26x lighter
 * before the shared-memory apron is even counted (see ASSUMPTIONS B3).
 */
export const WORLD = {
  cols: 8,
  rows: 8,
  tileSize: 64,
} as const;
