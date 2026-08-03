/**
 * Small deterministic PRNG. Determinism matters here: a run must be
 * reproducible from its seed, otherwise an interesting organism cannot be
 * recovered after the fact.
 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal via Box-Muller, for mutation steps. */
export function gaussian(rnd: () => number): number {
  let u = 0;
  while (u === 0) u = rnd(); // avoid log(0)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
}
