# Assumptions

Running log of every non-obvious choice, why it was made, and how it was checked.
Anything marked UNVERIFIED is a guess that still needs a test or a browser check.

## Platform

| # | Assumption | Basis | Status |
|---|---|---|---|
| A1 | `texture_storage_2d<..., write>` (write-only) is the portable access mode; `read_write` needs a newer capability we should not depend on. | Context7 / gpuweb spec + webgpufundamentals storage-texture lesson. | VERIFIED (docs) |
| A2 | Therefore the sim must **ping-pong** two textures: read via `texture_2d<f32>` + `textureLoad`, write via `texture_storage_2d<r32float, write>`. | Follows from A1. | VERIFIED in browser |
| A3 | `r32float` is in WebGPU's mandatory storage-binding format list, so one float per cell needs no optional feature. | gpuweb spec storage texture format table. | VERIFIED in browser |
| A4 | `textureLoad` does not filter, so binding `r32float` as a sampled texture does **not** require the `float32-filterable` feature. Bind group layouts must still declare `sampleType: 'unfilterable-float'` explicitly; `layout: 'auto'` infers `float` and validation rejects it. | WGSL spec + browser. | VERIFIED in browser |
| A5 | Chrome 113+ on macOS ships WebGPU on by default via Metal. | Browser verification. | VERIFIED in browser (Brave and headless Chrome both report `navigator.gpu`) |
| A6 | `dispatchWorkgroups` limit (65535 per dimension) is not a concern: a 2048x2048 world at 8x8 workgroups is 256x256 dispatches. | Arithmetic against spec default limits. | VERIFIED (arithmetic) |

## Simulation

| # | Assumption | Basis | Status |
|---|---|---|---|
| B1 | Lenia's growth mapping is `2*bell(u, mu, sigma) - 1`, giving growth in `[-1, 1]`; state updates as `clamp(c + dt*growth, 0, 1)`. | Chan 2018, "Lenia: Biology of Artificial Life". | VERIFIED by test (`lenia.test.ts`) |
| B2 | The kernel is a ring: `bell(r_normalised, 0.5, 0.15)`, zero outside `r > 1`, normalised so weights sum to 1. | Chan 2018 kernel core `K_C` shell definition. | VERIFIED by test, with two corrections below |
| B2a | **Correction.** The discrete kernel peak is *not* at `(R/2, 0)`. It lands on whichever lattice point is nearest the circle `r = R/2`, typically a diagonal (for `R=13` it is `(4,5)`). Only the peak *distance* is a meaningful invariant. | Test `is a ring: the heaviest weight sits near half the radius` failed on the naive claim. | VERIFIED by test |
| B2b | **Correction.** Support is `r/R <= 1`, so a cell at distance *exactly* `R` is included, with a small but nonzero weight (~0.4% of peak). Only `r > R` is cut to zero. | Test `is exactly zero beyond the radius` failed on the naive claim. | VERIFIED by test |
| B2c | The convolution must be testable **separately** from the growth nonlinearity. Growth saturates to `-1` for sparse fields and the `[0,1]` clamp then erases every difference, so a wrap bug is invisible end-to-end. Hence `neighbourhoodMean` is its own exported seam. | A wrap test through `leniaStep` compared `0` against `0` and could never fail. | VERIFIED by test |
| B3 | **WRONG, and it made the machine stutter.** A naive O(r^2) neighbourhood at 1024x1024 with R=13 and 4 steps/frame is 3.06 **billion** texel reads per frame, 183 G/s at 60fps. Fixed four ways: world down to 512x512, one step per frame, a kernel LUT indexed by squared distance (no `exp`/`sqrt` in the inner loop), and a shared-memory apron (~100x fewer texture loads). Measured after: **4.3 ms/step**. | Measured in browser; the original estimate was never checked before shipping it. | CORRECTED, VERIFIED in browser |
| B4 | Tiles must wrap **within themselves** (per-tile torus), not across the whole texture, or neighbouring universes bleed into each other and the population is not independent. | Design requirement for valid selection. | VERIFIED by test (`tiling.test.ts`, exhaustive 6561-case sweep) |
| B5 | Lenia is only alive in a narrow band of `mu`/`sigma`. Seeding from a known-alive genome plus noise is what makes most tiles do something. | Chan 2018 parameter maps; browser. | VERIFIED in browser (all 64 wells show structure) |
| B6 | `dt` must stay small for the Euler integration to behave; large values make growth overshoot and the field snaps to a binary black/yellow mess. Confirmed: with `dt` free up to 0.25 selection pushed it to ~0.22 and the plate went binary. Bounds tightened to `[0.02, 0.15]`, and `sigma` to `[0.001, 0.06]`, to keep the search in the regime where organisms have soft edges. | Observed in browser. | VERIFIED in browser |

## Evolution

| # | Assumption | Basis | Status |
|---|---|---|---|
| C1 | Fitness must be measured over a **window** of steps, not one frame, because a single frame cannot distinguish "static blob" from "moving glider". | Design reasoning. | VERIFIED by test (`torus.test.ts`) |
| C2 | Locomotion is detectable by correlating frame `t` against frame `t-lag` at a **nonzero** offset. Cheaper proxy that works: track the centre of mass per tile and measure its drift, which is O(n) instead of O(n * offsets). | Design reasoning; the cheap proxy is what we implement. | VERIFIED by test (`torus.test.ts`) |
| C3 | Centre of mass on a torus must be computed with the **circular mean** (map x to an angle, average as unit vectors, map back), or a blob straddling the wrap seam reports a centre in completely the wrong place. | Standard directional-statistics result. | VERIFIED by test (`torus.test.ts`) |
| C4 | Drift per step must be computed as the **shortest** toroidal displacement between consecutive centres, otherwise a wrap event reads as a huge jump. | Follows from C3. | VERIFIED by test (`torus.test.ts`) |
| C5 | Selection replaces the bottom half with mutated copies of the top half (truncation selection). Elitism keeps rank 0 unmutated so the best genome cannot be lost. | Standard GA practice. | VERIFIED by test (`evolution.test.ts`) |
| C6 | A tile that is reseeded must have its state cleared and re-noised, not just its genome swapped, or it inherits the dead field of its predecessor and scores near zero regardless of genome quality. Both ping-pong textures must be written, or the tile reads as maximally active for one frame. | Design reasoning. | VERIFIED in browser |

## Fitness terms

| # | Assumption | Basis | Status |
|---|---|---|---|
| D1 | `mass` term rewards a live-but-not-saturated field, band `0.05 < mean < 0.6`, smooth shoulders so selection has a gradient. Shoulder softness of 0.04 was too wide (a dead field still scored 0.22); 0.012 fixed it. | Test + browser. | CORRECTED, VERIFIED |
| D2 | `activity` term = mean absolute difference between successive frames. Rewards change, but noise maximises it, so it must be weighted against structure. | Design reasoning. | VERIFIED by test (`fitness.test.ts`, `scoring.test.ts`) |
| D3 | `structure` term uses lag-1 spatial autocorrelation. Noise scores ~0, smooth blobs score ~1. This is what discriminates organisms from static. | Design reasoning. | VERIFIED by test (`fitness.test.ts`) |
| D4 | `locomotion` term = centre-of-mass drift per step, normalised. Intended to find gliders. Wired and running, but it has **not** yet been shown to actually produce a travelling organism; the population currently converges on stationary spot and labyrinth patterns. | Design reasoning (see C2). | PARTIALLY VERIFIED: implemented and scoring, outcome unproven |

## Tooling and verification

| # | Assumption | Basis | Status |
|---|---|---|---|
| E1 | Submitting GPU work every frame without waiting lets the queue grow without bound, so the page monopolises the GPU and the whole machine stutters. The frame loop must await `queue.onSubmittedWorkDone()` and skip a frame while work is in flight. | Observed: the machine lagged badly until this was added. | VERIFIED in browser |
| E2 | **An invalid WebGPU pipeline does not throw.** Every submit that uses it is dropped silently, giving a black canvas with a perfectly healthy simulation behind it. A `device.addEventListener('uncapturederror', ...)` handler is not optional; it is the only way to see the failure. | Cost hours of misdiagnosis here. | VERIFIED in browser |
| E3 | Omitting `entryPoint` in a pipeline descriptor only works when the shader module has exactly one entry point for that stage. Adding a second `@fragment` function silently invalidates the pipeline. Always name entry points explicitly. | The error above. | VERIFIED in browser |
| E4 | `drawImage` from a WebGPU canvas into a 2D canvas returns all zeros in this browser (canvas fingerprinting protection). Confirmed on a minimal page whose bare red `clearValue` also read back as black, with no overlay involved. So `drawImage` cannot be used to verify WebGPU output. | Minimal bisect page. | VERIFIED in browser |
| E4a | **Correction to an earlier conclusion.** I also claimed screenshots cannot capture WebGPU surfaces. That was wrong. Screenshots work fine; they were faithfully photographing the bug in E6. Two failing measurement channels looked like corroboration, and I trusted the pattern instead of checking whether something was simply covering the canvas. | Screenshots show the live plate once E6 was fixed. | CORRECTED |
| E6 | **The actual cause of the "black canvas".** `.error { position: absolute; inset: 0; display: grid; background: ... }` sat on top of the canvas permanently. An author-level `display` **overrides the UA stylesheet's `[hidden] { display: none }`**, so the `hidden` attribute did nothing and an empty overlay painted flat `#0a0e11` over a perfectly healthy simulation. Layout for a toggleable overlay must go on `:not([hidden])`. | Found via `elementFromPoint` at the canvas centre returning the overlay, not the canvas. | VERIFIED in browser |
| E7 | `elementFromPoint(centre of the element)` is the cheap first check for "why can I not see this thing". It would have found E6 in one call, before any GPU debugging. | Lesson from the above. | VERIFIED in browser |
| E5 | The trustworthy way to verify rendered output is `copyTextureToBuffer` from the canvas texture (configure the context with `COPY_SRC`) and read the bytes. To *look* at it, rebuild the image from those bytes via `putImageData` and `toDataURL`. | Follows from E4; this is how the working plate was finally seen. | VERIFIED in browser |
