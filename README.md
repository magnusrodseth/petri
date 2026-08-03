# petri

Sixty-four Lenia universes running side by side on the GPU, under artificial
selection. Each well obeys the same continuous cellular automaton with its own
two rule parameters. Every few hundred ticks the plate is scored, filed into a
behavioural archive, and repopulated with mutated children.

Nothing on the plate is designed. It is bred.

Live at <https://cellular-automata.magnusrodseth.com>.

## Why this exists

This is a proof of concept, and the artefact is only half the point.

The question was whether an agent can build a real WebGPU program end to end,
without reaching for Three.js or any rendering framework, and finish with
something worth looking at. Raw WebGPU means writing the compute shaders, the
bind group layouts, the ping-pong texture dance, the workgroup shared memory
and the buffer readback by hand. There is no library smoothing any of it over,
and the failure modes are quiet. Bad pipelines do not throw. They just stop
drawing.

The brief was narrow on purpose. Exercise WebGPU properly and end up with
something flashy. Everything else here, the Lenia rule, the archive, the plate
metaphor, came from chasing that.

### How the agent drove itself

Four tools did the steering, and each one earned its place:

- **`/find-docs`** pulled the current WebGPU and WGSL specs before any GPU code
  was written. That is where the ping-pong design came from: `read_write`
  storage textures need a capability we should not depend on, so reading
  through a sampled binding and writing through a write-only storage binding is
  the portable path. Guessing that from memory would have been wrong.
- **`/goal`** held a Stop hook over the whole session, so the loop kept running
  until the thing actually worked in a browser rather than until it looked
  finished.
- **`/tdd`** kept every non-GPU decision honest. `src/sim` has no GPU and no DOM
  precisely so it can be tested, and the tests caught real errors. The kernel
  peak is not where I first asserted it was. A dead field was scoring 0.22 when
  it should have scored nothing. One wrap test compared zero against zero and
  could never have failed.
- **`/playwriter`** drove a real browser. This mattered more than expected,
  because the interesting bugs were all invisible to unit tests.

### What it actually cost

The honest part of a proof of concept is the part that went wrong.

- **A performance estimate nobody checked.** The first version issued 183
  billion texel reads per second and made the whole machine stutter. The fix
  was four separate changes, and none of them would have been needed if the
  arithmetic had been done before the code was written.
- **Two silent failure modes that cost hours.** An invalid pipeline drops every
  submit without throwing. An author-level `display` overrides `[hidden]`, so an
  empty error overlay sat on top of the canvas painting it flat. Both looked
  identical from the outside, a black canvas over a perfectly healthy
  simulation.
- **Believing two broken instruments.** `drawImage` readback returns zeros under
  fingerprinting protection, and a screenshot faithfully photographed the
  overlay. Two independent measurements agreed, so I trusted them, and they were
  both measuring the wrong thing. `elementFromPoint` at the canvas centre would
  have settled it in one call.
- **Reading the literature late.** Fixing `R` and `dt` rather than evolving
  them, and replacing truncation selection with MAP-Elites, both came out of
  `RESEARCH.md`. The `dt` problem had already been observed in the browser
  without being understood. The paper explained it.

None of that is an argument against the approach. It is an argument for the
browser check being non-negotiable, and for writing the arithmetic down before
the shader.

## What it actually does

Lenia (Chan, 2018) is Conway's Game of Life made continuous. A cell holds any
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
creature at another size. `dt` is worse, because it scales the very quantities
used as fitness, so selection tunes the integrator instead of finding creatures. Both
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
machine stutter. Four changes fixed it. A smaller world, a kernel lookup table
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
