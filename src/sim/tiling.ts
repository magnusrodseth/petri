/**
 * The world is one big texture subdivided into a grid of independent
 * universes. Every tile runs the same rule with its own genome, and every tile
 * is its own torus, so nothing leaks between neighbours (see ASSUMPTIONS B4).
 */

export interface LayoutSpec {
  cols: number;
  rows: number;
  tileSize: number;
}

export interface Layout extends LayoutSpec {
  worldWidth: number;
  worldHeight: number;
  tileCount: number;
}

export function makeLayout(spec: LayoutSpec): Layout {
  return {
    ...spec,
    worldWidth: spec.cols * spec.tileSize,
    worldHeight: spec.rows * spec.tileSize,
    tileCount: spec.cols * spec.rows,
  };
}

/** Row-major index of the tile owning a world-space cell. */
export function tileOf(x: number, y: number, layout: Layout): number {
  const tx = Math.floor(x / layout.tileSize);
  const ty = Math.floor(y / layout.tileSize);
  return ty * layout.cols + tx;
}

/**
 * World-space coordinate of the neighbour at offset `(dx, dy)` from the cell
 * at `(x, y)`, wrapped inside that cell's own tile.
 *
 * The origin and the offset are separate arguments on purpose: given only a
 * final coordinate there is no way to tell which tile it was supposed to
 * belong to, and a lookup near a tile edge would silently sample the universe
 * next door. This mirrors exactly what the WGSL neighbourhood loop does.
 */
export function sampleCoord(
  x: number,
  y: number,
  dx: number,
  dy: number,
  layout: Layout,
): { x: number; y: number } {
  const s = layout.tileSize;
  const baseX = Math.floor(x / s) * s;
  const baseY = Math.floor(y / s) * s;
  return {
    x: baseX + ((((x + dx - baseX) % s) + s) % s),
    y: baseY + ((((y + dy - baseY) % s) + s) % s),
  };
}
