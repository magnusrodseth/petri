// One Lenia step over a tiled world.
//
// Every tile is an independent universe with its own genome and its own torus.
// Must agree with the CPU reference in `src/sim/lenia.ts` + `src/sim/kernel.ts`,
// which is what the tests actually pin down.
//
// Two optimisations carry the whole thing:
//
//   1. Shared-memory apron. The naive version re-reads every neighbour texel
//      once per cell, so a 16x16 workgroup with R=12 issues ~160k texture
//      loads. Loading the 40x40 block it collectively needs into workgroup
//      memory once costs 1600 loads instead: about 100x fewer.
//
//   2. Kernel lookup table indexed by SQUARED distance. The inner loop had a
//      `length()` and an `exp()` in it, hundreds of millions of times a frame.
//      Indexing by d^2 removes both: the offset maths is integer, and the
//      weight is a single buffer read.

struct Genome {
  mu: f32,
  sigma: f32,
  radius: f32,
  dt: f32,
}

struct Params {
  world: vec2u,
  tileSize: u32,
  cols: u32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<storage, read> genomes: array<Genome>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read> lut: array<f32>;
@group(0) @binding(5) var<storage, read> norms: array<f32>;

// These must match src/sim/constants.ts. WGSL cannot import them, so the
// coupling is asserted by a test instead.
const WG: u32 = 16u;
const MIN_R: i32 = 4;
const MAX_R: i32 = 12;
const APRON: i32 = 40; // WG + 2 * MAX_R
const LUT_MAX: f32 = 4095.0;

var<workgroup> cache: array<f32, 1600>; // APRON * APRON

fn bell(x: f32, m: f32, s: f32) -> f32 {
  let d = (x - m) / s;
  return exp(-0.5 * d * d);
}

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lindex: u32,
  @builtin(workgroup_id) wid: vec3u,
) {
  let ts = i32(p.tileSize);
  let wgOrigin = vec2i(i32(wid.x * WG), i32(wid.y * WG));

  // tileSize is a multiple of WG, so a workgroup never straddles two tiles.
  // That means one genome, one radius, and therefore uniform loop bounds for
  // every thread in the group.
  let base = (wgOrigin / ts) * ts;
  let tile = (u32(base.y) / p.tileSize) * p.cols + (u32(base.x) / p.tileSize);
  let g = genomes[tile];
  let r = clamp(i32(g.radius), MIN_R, MAX_R);

  // Cooperative load. Neighbour lookups wrap inside the tile, so universes
  // stay independent even at the apron edges.
  let total = u32(APRON * APRON);
  for (var idx = lindex; idx < total; idx += WG * WG) {
    let ax = i32(idx % u32(APRON)) - MAX_R;
    let ay = i32(idx / u32(APRON)) - MAX_R;
    let wp = wgOrigin + vec2i(ax, ay);
    let s = base + (((wp - base) % ts) + ts) % ts;
    cache[idx] = textureLoad(src, s, 0).r;
  }

  // Barrier sits in uniform control flow: every thread reaches it before any
  // bounds check can return early.
  workgroupBarrier();

  if (gid.x >= p.world.x || gid.y >= p.world.y) {
    return;
  }

  let lx = i32(lid.x);
  let ly = i32(lid.y);
  let invR2 = 1.0 / f32(r * r);

  var sum = 0.0;
  for (var dy = -r; dy <= r; dy++) {
    let row = (ly + MAX_R + dy) * APRON + lx + MAX_R;
    for (var dx = -r; dx <= r; dx++) {
      let d2 = f32(dx * dx + dy * dy) * invR2;
      if (d2 > 1.0) {
        continue;
      }
      sum += lut[u32(d2 * LUT_MAX + 0.5)] * cache[row + dx];
    }
  }

  // Normalising by a precomputed constant rather than accumulating the weight
  // sum halves the inner loop's work.
  let u = sum / norms[r - MIN_R];
  let growth = 2.0 * bell(u, g.mu, g.sigma) - 1.0;

  let pos = vec2i(gid.xy);
  let c = textureLoad(src, pos, 0).r;
  textureStore(dst, pos, vec4f(clamp(c + g.dt * growth, 0.0, 1.0), 0.0, 0.0, 1.0));
}
