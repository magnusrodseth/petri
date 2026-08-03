// Per-tile statistics reduction: one workgroup per universe.
//
// Emits raw moments rather than finished scores. The CPU turns them into
// fitness terms using the same formulas as `src/sim/fitness.ts`, so the scoring
// stays in tested code and only the summation happens on the GPU.

struct Params {
  world: vec2u,
  tileSize: u32,
  cols: u32,
}

// 8 accumulators per tile:
//   0 sum(c)                      -> mean, for the mass term
//   1 sum(c^2)                    -> variance, for the structure term
//   2 sum(c * (right + down) / 2) -> covariance, for the structure term
//   3 sum(|c - prev|)             -> activity term
//   4..7 mass-weighted cos/sin of x and y -> toroidal centre of mass
const SLOTS: u32 = 8u;
const WG: u32 = 64u;

@group(0) @binding(0) var curr: texture_2d<f32>;
@group(0) @binding(1) var prev: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> stats: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> acc: array<f32, 512>; // WG * SLOTS

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_index) lid: u32,
) {
  let tile = wid.x;
  let ts = p.tileSize;
  let baseX = (tile % p.cols) * ts;
  let baseY = (tile / p.cols) * ts;

  let tau = 6.283185307179586;
  let kx = tau / f32(ts);

  var local: array<f32, SLOTS>;
  for (var i = 0u; i < SLOTS; i++) {
    local[i] = 0.0;
  }

  // Strided walk so all 64 threads cover the whole tile.
  let total = ts * ts;
  for (var i = lid; i < total; i += WG) {
    let lx = i % ts;
    let ly = i / ts;
    let pos = vec2i(i32(baseX + lx), i32(baseY + ly));

    let c = textureLoad(curr, pos, 0).r;
    let pv = textureLoad(prev, pos, 0).r;

    // Neighbours wrap inside the tile, matching the simulation's topology.
    let rx = vec2i(i32(baseX + (lx + 1u) % ts), pos.y);
    let dy = vec2i(pos.x, i32(baseY + (ly + 1u) % ts));
    let right = textureLoad(curr, rx, 0).r;
    let down = textureLoad(curr, dy, 0).r;

    let ax = f32(lx) * kx;
    let ay = f32(ly) * kx;

    local[0] += c;
    local[1] += c * c;
    local[2] += c * (right + down) * 0.5;
    local[3] += abs(c - pv);
    local[4] += c * cos(ax);
    local[5] += c * sin(ax);
    local[6] += c * cos(ay);
    local[7] += c * sin(ay);
  }

  for (var i = 0u; i < SLOTS; i++) {
    acc[lid * SLOTS + i] = local[i];
  }

  // Tree reduction. The barrier sits outside the divergent branch so it stays
  // in uniform control flow, which WGSL requires.
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    workgroupBarrier();
    if (lid < s) {
      for (var i = 0u; i < SLOTS; i++) {
        acc[lid * SLOTS + i] += acc[(lid + s) * SLOTS + i];
      }
    }
  }
  workgroupBarrier();

  if (lid == 0u) {
    for (var i = 0u; i < SLOTS; i++) {
      stats[tile * SLOTS + i] = acc[i];
    }
  }
}
