/**
 * Initial state for one tile.
 *
 * A scattering of soft discs, not white noise. Lenia reacts to the *shape* of
 * the neighbourhood mean, and white noise has no shape: its kernel-weighted
 * mean is flat near the field average everywhere, so growth is uniform and the
 * world collapses on step one whatever the genome says. Blobs at roughly the
 * kernel's own scale give organisms something to condense around.
 */
export function makeSeed(
  tileSize: number,
  rnd: () => number,
  blobCount = 12,
): Float32Array<ArrayBuffer> {
  const field = new Float32Array(tileSize * tileSize);

  for (let b = 0; b < blobCount; b++) {
    const cx = rnd() * tileSize;
    const cy = rnd() * tileSize;
    const radius = tileSize * (0.06 + rnd() * 0.1);
    const peak = 0.5 + rnd() * 0.5;
    const r2 = radius * radius;

    const minY = Math.floor(cy - radius);
    const maxY = Math.ceil(cy + radius);
    const minX = Math.floor(cx - radius);
    const maxX = Math.ceil(cx + radius);

    for (let y = minY; y <= maxY; y++) {
      const wy = ((y % tileSize) + tileSize) % tileSize;
      for (let x = minX; x <= maxX; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const d2 = dx * dx + dy * dy;
        if (d2 > r2) continue;

        const wx = ((x % tileSize) + tileSize) % tileSize;
        // Smooth falloff; a hard-edged disc creates a step the rule reads as
        // noise at the boundary.
        const falloff = 1 - d2 / r2;
        const v = peak * falloff * falloff;
        const i = wy * tileSize + wx;
        field[i] = Math.min(1, field[i]! + v);
      }
    }
  }

  return field;
}
