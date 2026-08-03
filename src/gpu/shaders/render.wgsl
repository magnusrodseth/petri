// Fullscreen pass that paints the world texture.
//
// Uses textureLoad rather than a sampler: r32float is not filterable without an
// optional feature, and point lookups are what we want anyway.

struct Params {
  world: vec2u,
  tileSize: u32,
  cols: u32,
}

struct Overlay {
  elite: i32,      // tile index to highlight, or -1
  showGrid: f32,
  _pad: vec2f,
}

@group(0) @binding(0) var world: texture_2d<f32>;
@group(0) @binding(1) var<uniform> p: Params;
@group(0) @binding(2) var<uniform> o: Overlay;
// Per-tile age, 0 the instant a well is reseeded and 1 once it has settled.
@group(0) @binding(3) var<storage, read> ages: array<f32>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  // Single oversized triangle; cheaper than a quad and avoids the diagonal seam.
  var xy = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var out: VsOut;
  out.pos = vec4f(xy[i], 0.0, 1.0);
  out.uv = (xy[i] + 1.0) * 0.5;
  return out;
}

// Dark teal through green to a hot yellow-white. Chosen so that near-zero is
// not pure black: a dying tile should still read as different from an empty one.
fn ramp(t: f32) -> vec3f {
  let a = vec3f(0.031, 0.055, 0.086);
  let b = vec3f(0.047, 0.286, 0.353);
  let c = vec3f(0.184, 0.706, 0.529);
  let d = vec3f(0.976, 0.933, 0.639);

  let x = clamp(t, 0.0, 1.0);
  if (x < 0.33) {
    return mix(a, b, x / 0.33);
  } else if (x < 0.7) {
    return mix(b, c, (x - 0.33) / 0.37);
  }
  return mix(c, d, (x - 0.7) / 0.3);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
  // Flip y so tile 0 renders at the top-left, matching the tile indexing.
  let uv = vec2f(in.uv.x, 1.0 - in.uv.y);
  let texel = vec2i(uv * vec2f(p.world));
  let clamped = clamp(texel, vec2i(0), vec2i(p.world) - 1);

  let v = textureLoad(world, clamped, 0).r;
  var col = ramp(v);

  // Reseeding replaces a whole world in one frame. Without this the entire
  // plate hard-cuts at every generation, which reads as a flash rather than
  // as growth. Fading each well up from the empty colour turns the cut into
  // something the eye can follow.
  let tileIdx = (clamped.y / i32(p.tileSize)) * i32(p.cols) + (clamped.x / i32(p.tileSize));
  let age = clamp(ages[tileIdx], 0.0, 1.0);
  col = mix(ramp(0.0), col, smoothstep(0.0, 1.0, age));

  let ts = i32(p.tileSize);
  let local = clamped % ts;
  let tile = (clamped.y / ts) * i32(p.cols) + (clamped.x / ts);
  let onEdge = local.x == 0 || local.y == 0 || local.x == ts - 1 || local.y == ts - 1;

  if (o.showGrid > 0.5 && onEdge) {
    col = mix(col, vec3f(0.15, 0.18, 0.22), 0.85);
  }
  // The current best universe gets a warm border so you can watch it persist
  // across generations.
  if (tile == o.elite && onEdge) {
    col = vec3f(0.98, 0.76, 0.28);
  }

  return vec4f(col, 1.0);
}
