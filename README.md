# petri

Sixty-four Lenia universes running side by side on the GPU, under artificial
selection. Each well obeys the same continuous cellular automaton with its own
two rule parameters. Every few hundred ticks the plate is scored, filed into a
behavioural archive, and repopulated with mutated children.

Nothing on the plate is designed. It is bred.

Live at <https://cellular-automata.magnusrodseth.com>.

## What it actually does

Lenia (Chan, 2018) is Conway's Game of Life made continuous: a cell holds any
value in `[0,1]` rather than being on or off. A cell takes a ring-shaped,
kernel-weighted mean of its neighbourhood, maps that through a bell curve into
a growth term in `[-1,1]`, and integrates it. That smoothness is what lets
patterns hold together and travel.

The whole rule is four numbers, of which two are under selection:

| | | evolved |
|---|---|---|
| `mu` | neighbourhood density the cell grows at | yes |
| `sigma` | tolerance around `mu` | yes |
| `R` | neighbourhood radius | no, fixed at 8 |
| `dt` | integration step | no, fixed at 0.1 |

`R` and `dt` are deliberately fixed. `R` is a spatial resolution parameter and
Lenia is roughly scale-invariant in it, so mutating it mostly redraws the same
creature at another size. `dt` is worse: it scales the very quantities used as
fitness, so selection tunes the integrator instead of finding creatures. Both
are confirmed in `ASSUMPTIONS.md` and were observed here before being read
about.

## Selection

Fitness mixes four terms that pull against each other on purpose. Activity
alone selects for white noise; structure alone selects for a frozen blob.

- **mass** rewards a live but unsaturated field
- **activity** rewards change between ticks
- **structure** rewards lag-1 spatial autocorrelation
- **locomotion** rewards toroidal centre-of-mass drift

Selection is **MAP-Elites**, not truncation. The 64 tiles are an archive binned
on (density, movement), and each bin keeps the best creature *of its kind*. A
single scalar objective collapses this population onto one rule within about
ten generations, measured here as the spread in `mu` falling to 0.017. With the
archive it holds around 0.24 while niche coverage climbs monotonically.

## Running it

```bash
bun install
bun run dev      # http://localhost:5273
bun run check    # tsc --noEmit && vitest run
```

Needs WebGPU: Chrome 113+, Edge 113+ or Safari 18+.

## Layout

```
src/
  sim/          pure, tested simulation logic (no GPU, no DOM)
    lenia.ts      CPU reference the WGSL must agree with
    kernel.ts     kernel LUT indexed by squared distance
    fitness.ts    the four scoring terms
    scoring.ts    GPU moments -> interpretable stats
    mapelites.ts  behavioural archive
    torus.ts      circular mean and toroidal drift
  gpu/
    engine.ts     device, ping-pong textures, pipelines
    shaders/      lenia.wgsl, reduce.wgsl, render.wgsl
  ui/             glosses and the explainer
```

`src/sim` is deliberately free of both GPU and DOM so the interesting logic is
testable. The CPU reference in `lenia.ts` is what pins the rule down, and the
WGSL port must agree with it. `constants.test.ts` parses the shader source and
fails if a constant duplicated between TypeScript and WGSL ever drifts.

## Performance

512x512 cells, one tick per frame, about 2.5 to 3.5 ms per tick.

The first version was 183 **billion** texel reads per second and made the whole
machine stutter. Four changes fixed it: a smaller world, a kernel lookup table
indexed by squared distance (no `exp` or `sqrt` in the inner loop), a
shared-memory apron so a workgroup loads each texel once instead of ~625 times,
and awaiting `queue.onSubmittedWorkDone()` so the CPU can never submit faster
than the GPU drains.

## Notes

`ASSUMPTIONS.md` logs every non-obvious decision, how it was checked, and the
several that turned out to be wrong. `RESEARCH.md` is a survey of the Lenia
literature with the fitness measures published work actually uses.

Two findings worth stealing if you build something similar:

- An invalid WebGPU pipeline does not throw. Every submit using it is dropped
  silently, so you get a black canvas with a perfectly healthy simulation
  behind it. Always attach `device.addEventListener('uncapturederror', ...)`.
- An author-level `display` beats the UA stylesheet's `[hidden] { display: none }`.
  An error overlay styled `display: grid` sat invisibly on top of the canvas for
  hours of misdiagnosis. `elementFromPoint` at the element's centre finds this
  in one call.

## Credit

Lenia is Bert Chan's, from *Lenia: Biology of Artificial Life* (2018),
[arXiv:1812.05433](https://arxiv.org/abs/1812.05433). The kernel, growth
mapping and parameter bounds follow the paper. The MAP-Elites framing follows
the quality-diversity literature surveyed in `RESEARCH.md`.
