/**
 * Plate coordinates.
 *
 * A grid of independent cultures is a culture plate, so the universes are
 * named the way wells are: row letter, then column counted from one. "D6" is
 * something you can say out loud and point at; "tile 29" is not.
 */

const ROWS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

export function wellRow(index: number, cols: number): number {
  return Math.floor(index / cols);
}

export function wellCol(index: number, cols: number): number {
  return index % cols;
}

/** Plate label for a tile index, or `--` when nothing is selected. */
export function wellName(index: number, cols: number): string {
  if (index < 0) return "--";
  const row = ROWS[wellRow(index, cols)] ?? "?";
  return `${row}${wellCol(index, cols) + 1}`;
}
