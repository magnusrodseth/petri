# Lenia and the Automated Search for Lifelike CA Rules

Research notes for **petri**, a WebGPU toy running ~64 independent Lenia universes tiled into one
texture, each with its own genome, scored per tile, evolved by truncation selection with mutation.

Every claim below is traced to a primary source (arXiv paper, journal version, official code repo).
Where I could not verify something from a primary source, it is marked **[UNVERIFIED]**.

---

## 1. The exact formulation

Primary sources: Chan 2019, *Lenia: Biology of Artificial Life*, Complex Systems 28(3) 251-286
([arXiv:1812.05433](https://arxiv.org/abs/1812.05433), full text at
[ar5iv](https://ar5iv.labs.arxiv.org/html/1812.05433)); Chan 2020, *Lenia and Expanded Universe*
([arXiv:2005.03742](https://arxiv.org/abs/2005.03742)); and Chan's reference implementation
[Chakazul/Lenia](https://github.com/Chakazul/Lenia).

### 1.1 Kernel core functions

The kernel core is `K_C: [0,1] -> [0,1]`, taking a normalised radius `r = ||n|| / R`. Chan defines
three in the paper, and the code implements a fourth. All satisfy `K_C(0) = K_C(1) = 0` and
`K_C(1/2) = 1`.

| Name | Formula | `kn` in JSON |
|---|---|---|
| Polynomial (`quad4`) | `K_C(r) = (4r(1-r))^alpha`, with `alpha = 4` | 0 |
| Exponential / gaussian bump (`bump4`) | `K_C(r) = exp(alpha - alpha / (4r(1-r)))`, with `alpha = 4` | 1 |
| Rectangular / step (`stpz1/4`) | `K_C(r) = 1_[1/4, 3/4](r)` (indicator) | 2 |
| Staircase (`life`) | `(r >= 1/4)(r <= 3/4) + (r < 1/4) * 0.5` | 3 |

Source for the paper forms: [ar5iv 1812.05433](https://ar5iv.labs.arxiv.org/html/1812.05433).
Source for the code forms and the index convention:
[`Python/LeniaND.py`](https://github.com/Chakazul/Lenia/blob/master/Python/LeniaND.py) and
[`Python/old/Lenia.py`](https://github.com/Chakazul/Lenia/blob/master/Python/old/Lenia.py), which
both define:

```python
kernel_core = {
    0: lambda r: (4 * r * (1-r))**4,               # polynomial (quad4)
    1: lambda r: np.exp( 4 - 1 / (r * (1-r)) ),    # exponential / gaussian bump (bump4)
    2: lambda r, q=1/4: (r>=q)*(r<=1-q),           # step (stpz1/4)
    3: lambda r, q=1/4: (r>=q)*(r<=1-q) + (r<q)*0.5 # staircase (life)
}
```

Note the algebraic identity between the two exponential forms: `exp(4 - 1/(r(1-r)))` equals
`exp(alpha - alpha/(4r(1-r)))` at `alpha = 4`. They are the same function.

**Watch out for the index convention.** The dict above is 0-indexed with `0 = polynomial`,
`1 = exponential`. But
[`Python/LeniaF.py`](https://github.com/Chakazul/Lenia/blob/master/Python/LeniaF.py) is 1-indexed
with `1 = polynomial`, `2 = exponential`. The `animals.json` records pair with the 0-indexed files.
Cross-check: Orbium is `kn:1` in
[`animals.json`](https://github.com/Chakazul/Lenia/blob/master/Python/animals.json) and is written
`k=bump4` in
[`Lenia-LifeForms.js`](https://github.com/Chakazul/Lenia/blob/master/JavaScript/Lenia-LifeForms.js),
so `kn=1` really does mean the exponential core.

### 1.2 Kernel shell (ring structure) and the beta vector

The shell replicates the core into `B` concentric rings, with per-ring peak heights
`beta = (beta_1, ..., beta_B)` in `[0,1]^B`:

```
K_S(r; beta) = beta_[floor(B*r)] * K_C(B*r mod 1)
```

So for a cell at grid offset `n` from the centre, compute `r = ||n||_2 / R`; if `r >= 1` the weight
is zero; otherwise the ring index is `floor(B*r)` and the core is evaluated at the fractional part
`frac(B*r)`.

The kernel is then **normalised to unit sum**:

```
K(n) = K_S(||n||_2 / R) / |K_S|
```

Source: [ar5iv 1812.05433](https://ar5iv.labs.arxiv.org/html/1812.05433). This is confirmed in code
as `kernel_norm = self.kernel / self.kernel_sum` in
[`LeniaND.py`](https://github.com/Chakazul/Lenia/blob/master/Python/LeniaND.py). **Answer to your
question: yes, unit sum.** This is what keeps the potential `U = K * A` inside `[0,1]`, which is the
domain the growth function expects.

In Chan's JSON the beta vector is a string of fractions: `"1"` means `[1.0]`, `"1/2,1"` means
`[0.5, 1.0]`, `"1/6,1/2,1"` means `[0.1667, 0.5, 1.0]`.

### 1.3 Growth mapping

`G: [0,1] -> [-1,1]`, parameterised by centre `mu` and width `sigma`:

| Name | Formula | `gn` |
|---|---|---|
| Exponential / gaussian | `G(u; mu, sigma) = 2*exp(-(u-mu)^2 / (2*sigma^2)) - 1` | 1 |
| Polynomial | `G = 2 * 1_[mu +- 3sigma](u) * (1 - (u-mu)^2/(9 sigma^2))^alpha - 1`, `alpha = 4` | 0 |
| Rectangular / step | `G = 2 * 1_[mu +- sigma](u) - 1` | 2 |

Source: [ar5iv 1812.05433](https://ar5iv.labs.arxiv.org/html/1812.05433), and in code:

```python
growth_func = {
    0: lambda n, m, s: np.maximum(0, 1 - (n-m)**2 / (9 * s**2))**4 * 2 - 1,  # polynomial (quad4)
    1: lambda n, m, s: np.exp(-(n-m)**2 / (2 * s**2)) * 2 - 1,               # exponential (gaus)
    2: lambda n, m, s: (np.abs(n-m) <= s) * 2 - 1,                           # step (stpz)
}
```

**Answer to your question: yes, `2*exp(-((u-mu)^2)/(2*sigma^2)) - 1` is exactly right** for the
exponential growth mapping, which is the one used by essentially every named species. It is
independently confirmed by Reinke et al., who write the identical expression
`G(u;mu,sigma) = 2exp(-(u-mu)^2/(2 sigma^2)) - 1`
([arXiv:1908.06663](https://arxiv.org/abs/1908.06663)).

### 1.4 State update, and T versus dt

```
A^(t+dt)(x) = [ A^t(x) + dt * G( (K * A^t)(x) ) ]_0^1
```

where `[.]_0^1` clips to `[0,1]` and `dt = 1/T`. `T` is the *time resolution*: a larger `T` means a
smaller step and a closer approach to the continuum limit.

Source: [ar5iv 1812.05433](https://ar5iv.labs.arxiv.org/html/1812.05433). Confirmed in code as
`A_new = np.clip(A + dt * D, 0, 1)` with `dt = 1/T`
([`LeniaND.py`](https://github.com/Chakazul/Lenia/blob/master/Python/LeniaND.py)).

**Answer to your question: yes, the state is hard-clamped to `[0,1]` every step.** The clamp is not
incidental; it is the nonlinearity that makes Lenia bounded. Asymptotic Lenia (section 3) exists
specifically because this clip is not differentiable and blocks PDE analysis.

`P` in Chan's notation is the state precision: the discrete state set is `S = {0, 1, ..., P}` with
step `1/P`. In floating point `P` is implicit; Chan quotes `P > 10^15` for double precision. For
petri, `f32` gives you roughly `P ~ 10^7`, which is far more than enough.

### 1.5 Extended Lenia (multi-kernel, multi-channel)

From [ar5iv 2005.03742](https://ar5iv.labs.arxiv.org/html/2005.03742):

```
A_j^(t+dt) = [ A_j^t + dt * SUM_{i,k} (h_k / h) * G_k( K_k * A_i^t ) ]_0^1
```

Each kernel `k` has its own relative radius `r_k * R`, ring vector `beta_k`, source channel `i`,
destination channel `j`, growth parameters `(mu_k, sigma_k)`, and weight `h_k`, with
`h = SUM_k h_k`. Setting one channel and one kernel recovers the original.

### 1.6 Published parameter values for named solitons

From Chan's own
[`Python/animals.json`](https://github.com/Chakazul/Lenia/blob/master/Python/animals.json)
(exponential core `kn=1`, gaussian growth `gn=1` throughout):

| Species | code | R | T | beta | mu (`m`) | sigma (`s`) | sigma/mu |
|---|---|---|---|---|---|---|---|
| **Orbium unicaudatus** | O2u | 13 | 10 | `[1]` | **0.15** | **0.015** | 0.100 |
| Orbium unicaudatus ignis | O2(-) | 13 | 10 | `[1]` | 0.11 | 0.012 | 0.109 |
| Gyrorbium gyrans | | 13 | 10 | `[1]` | 0.156 | 0.0224 | 0.144 |
| Parorbium dividuus | | 13 | 10 | `[1]` | 0.174 | 0.022 | 0.126 |
| Scutium solidus | S1 | 13 | 10 | `[1]` | 0.29 | 0.045 | 0.155 |
| Discutium solidus | | 13 | 10 | `[1]` | 0.356 | 0.063 | 0.177 |
| Triscutium solidus | | 13 | 10 | `[1]` | 0.40 | 0.0797 | 0.199 |
| Scutium serratus vagus | 2S1v | 10 | 10 | `[1/2, 1]` | 0.27 | 0.044 | 0.163 |
| Scutium serratus solidus | 2S1s | 20 | 10 | `[1/2, 1]` | 0.24 | 0.035 | 0.146 |
| Scutium serratus fluens | 2S1f | 15 | 10 | `[1/2, 1]` | 0.31 | 0.0575 | 0.185 |
| Scutium serratus solidus | 3S1s | 27 | 10 | `[1/2, 1, 1]` | 0.26 | 0.042 | 0.162 |
| Scutium serratus fluens | 2S1f' | 18 | 10 | `[1/6, 1/2, 1]` | 0.30 | 0.0505 | 0.168 |

**Canonical Orbium: `R=13, T=10, mu=0.15, sigma=0.015, beta=[1]`, exponential kernel core,
exponential (gaussian) growth.**

**Discrepancy worth knowing about.** Chan's own repo is internally inconsistent about Orbium's
sigma. The current `Python/animals.json` says `s: 0.015`, but
[`Python/old/animals.json`](https://github.com/Chakazul/Lenia/blob/master/Python/old/animals.json)
says `s: 0.017`, and
[`JavaScript/Lenia-LifeForms.js`](https://github.com/Chakazul/Lenia/blob/master/JavaScript/Lenia-LifeForms.js)
encodes Orbium as `R=13;k=bump4;d=gaus(0.15,0.017)*0.1`. Both values produce a working Orbium; the
species niche is a continuous region, not a point. Use 0.015 (it is the value most of the
literature quotes, including the value implied by Reinke et al.'s reproductions), and treat
`sigma in [0.014, 0.018]` at `mu=0.15` as "still Orbium". The trailing `*0.1` in the JS string is
`dt = 1/T = 1/10`, independently confirming `T=10`.

**A quantitative pattern I extracted from this table (my derivation, not a published claim):** every
one of Chan's rank-1 species sits in the band `sigma/mu` in `[0.10, 0.20]`, mean ~0.157, and
`mu` in `[0.11, 0.40]`. This is directly usable for seeding your genome sampler; see section 5.

---

## 2. Fitness measures for automatic discovery

This is the section that matters most for petri, so it is the longest.

### 2.1 Chan's own measures (the foundation everything else builds on)

Chan defines a standard set of pattern statistics in
[Lenia: Biology of Artificial Life](https://ar5iv.labs.arxiv.org/html/1812.05433). These are the
canonical Lenia observables:

| Measure | Formula | Units |
|---|---|---|
| Mass | `m = INTEGRAL A(x) dx` | mg |
| Volume | `V_m = INTEGRAL 1_[A>0] dx` | mm^2 |
| Growth | `g = INTEGRAL_[G>0] G(x) dx` | mg/s |
| Linear speed | `s_m = \|d xbar_m / dt\|` | mm/s |
| Angular speed | `omega_m = d/dt arg(d xbar_m / dt)` | rad/s |
| Gyradius | `r_m = sqrt(I_m / m)` | mm |

where `xbar_m` is the centre of mass and `I_m` the second moment about it. **All six are cheap
reductions over a tile, and all six are directly implementable in a WebGPU reduce pass.** This is
your starting menu.

Chan also maps the parameter space into four regions matching Wolfram's CA classes, and states the
key structural fact for evolutionary search:

> "In the (B+1)-dimensional mu-sigma-beta parameter hyperspace, a lifeform only exists for a
> continuous parameter range called its niche."

with Class 1 being a homogeneous empty "desert" and Class 4 the "river" of localised complex
structures (lifeforms). The practical consequence: **the interesting set is a thin connected
manifold, not a blob.** Mutation step size relative to niche width is the single most important
hyperparameter in your evolution loop.

Chan further classifies persistence into six types, from "Transient: only last for a short period"
to "Chaotic: walk a thin line between chaos and self-destruction", and warns:

> "it is unpredictable whether it belongs to which persistent type unless we put it into simulation
> for a considerable (potentially infinite) amount of time."

Read that as: **any fitness measured over a short window is an estimate, and you must re-evaluate
survivors rather than trusting a single score.**

### 2.2 Chan's semi-automated search (Expanded Universe)

From [ar5iv 2005.03742](https://ar5iv.labs.arxiv.org/html/2005.03742), Chan used four search
algorithms:

1. **Global search**: random genotypes over adjustable (narrowable) ranges.
2. **Depth-first search**: small random deviations, continuing from successful results.
3. **Breadth-first search**: same, but always returning to the initial point.
4. **Genetic algorithm**: mutation plus recombination (mixing channels/parameters from two samples),
   optimising toward a specified fitness function, with the examples given being **movement speed**
   and **mass oscillation**.

Critically, all four use a **survival filter**: check whether the pattern still persists and has not
occupied the entire grid after running for a specified duration. This is a hard gate applied before
fitness, not a term inside fitness. Every later paper does the same thing.

### 2.3 Reinke, Etcheverry, Oudeyer (IMGEP), ICLR 2020

[*Intrinsically Motivated Discovery of Diverse Patterns in Self-Organizing Systems*](https://arxiv.org/abs/1908.06663).
This is the single most implementable source for petri. Their setup: `A in [0,1]^(256x256)`,
`M = 200` timesteps, search over `R in [2,20]`, `T in [1,20]`, `mu in [0,1]`,
`sigma in [0.001, 0.3]`, `beta_1, beta_2, beta_3 in [0,1]`, initial state from a CPPN.

**Their five hand-defined pattern statistics (the "HGS" goal space), computed on the final state
`A^(t=M)`, with `L^2 = 65536`:**

```
Activation mass        M_A = (1/L^2) * SUM_x A(x)
Activation volume      V_A = (1/L^2) * |{ x : A(x) > eps }|,  eps = 1e-4
Activation density     D_A = M_A / V_A
Activation asymmetry   A_A = (1/M_A) * (M_A^right - M_A^left)
Activation centeredness C_A = (1/M_A) * SUM_xy w_xy * A_C(x,y),
                              w_xy = (1 - d(x,y)/max d(x,y))^2
```

`A_A` is computed by finding the centre of mass at each timestep via image moments, recentering the
pattern, identifying the direction of movement, and defining a separating line through the grid
centre. `C_A` is a distance-weighted concentration around the centre after recentering.

**Their classification criteria, which are the cleanest published definition of "is this a
creature":**

- **Dead**: "a pattern is dead if the activity of all cells are either 0 or 1." (Note: this catches
  both extinction and saturation in one test.)
- **Animal**: must satisfy all of
  1. a finite and connected pattern of activity (cells connected within kernel radius `R`),
  2. the connected pattern is finite, i.e. does not wrap around the toroidal grid,
  3. the connected component `P` satisfies `SUM_{x in P} A(x) >= 0.8 * SUM_{all y} A(y)`, meaning
     **at least 80% of total activation lives in one connected blob**,
  4. the pattern exists at both `t=M` and `t=M-1`.
- **Non-animal**: everything else; "these patterns spread usually over the whole state space."

**Their diversity metric for evaluating a run**: build an external analytic behaviour space from a
beta-VAE trained on 42,500 patterns, concatenate the 8-dim latent with the 5 hand-defined stats to
get 13 dims, discretise each dimension into 7 bins (so `7^13` cells), and count the number of
occupied bins. Budget: `N = 5000` iterations, `N_init = 1000` random.

### 2.4 Etcheverry, Moulin-Frier, Oudeyer (HOLMES), NeurIPS 2020

[*Hierarchically Organized Latent Modules for Exploratory Search in Morphogenetic Systems*](https://arxiv.org/abs/2007.01195),
[project page](https://mayalene.github.io/holmes/),
[code](https://github.com/mayalenE/holmes/). Builds a *hierarchy* of behaviour-characterisation
spaces, splitting a VAE node into two children when its reconstruction loss plateaus, with K-means
in the parent space fixing the routing boundary.

The genuinely important finding for you:

> "Maximizing diversity in one BC space may lead to poor diversity in other, possibly-interesting,
> BC spaces."

They evaluate across five 8-dim BC spaces: Spectrum-Fourier (2D DFT power spectrum partitioned into
20 radial ring sectors), Elliptical-Fourier (25 harmonic contour coefficients, standardised for
rotation and scale), **Lenia-Statistics (17 time-independent measures: activation mass `m`, volume
`V_m`, density `rho_m = m/V_m`, centeredness `C_m`, plus 13 Hu/Flusser moment invariants)**, and two
beta-VAE latents. Diversity is measured by discretising into 20 bins per dimension and counting
occupied bins. Lenia setup: 256x256, 200 timesteps, final state only, 5000 runs.

**Actionable takeaway: Hu moment invariants are a cheap, rotation- and scale-invariant shape
descriptor computable from image moments in a single reduce pass.** They are a much better
behaviour descriptor than raw mass if you want shape diversity.

### 2.5 Leniabreeder: MAP-Elites and AURORA on Lenia

[*Toward Artificial Open-Ended Evolution within Lenia using Quality-Diversity*](https://arxiv.org/abs/2406.04235)
(ALIFE 2024), [project page](https://leniabreeder.github.io/). This is the closest published work
to what petri is doing, and it is explicitly a **quality-diversity** formulation rather than a
single-objective one.

Setup: 128x128 world, 3 channels, 15 kernels (3 self-interacting per channel plus cross-channel
pairs). `(r_k * R, beta_k)` are **fixed and shared across the population**; only `(mu_k, sigma_k,
h_k)` are evolved, which is 45 rule parameters, plus a 32x32x3 seed = 3072 dims, for a 3117-dim
genotype. Population 32,768.

**Fitness functions (MAP-Elites, manual):**
```
F(x) = mean of velocity sequence         (favours locomotion)
F(x) = mean of mass sequence             (favours large creatures)
F(x) = -variance of angle sequence       (favours straight-line movers)
F(x) = -variance of mass sequence        (favours homeostasis / mass stability)
```

**Fitness (AURORA, unsupervised):**
```
F_theta(x) = -(1/(N-n)) * SUM_{i=n+1}^{N} || z_i - D_theta(x) ||_2
```
i.e. the negative mean deviation of each frame's latent from the trajectory's mean latent. This
rewards a creature that *stays itself* over time, which the authors describe as "simple heuristics
that only mimics homeostasis".

**Behaviour descriptors (MAP-Elites):**
```
Color     C = (1/|L|) * SUM_{x in L} A(x)   (average RGB, range [0,1]^3)
Mass      aggregated sum, bounds [0, 16]
Velocity  linear movement speed, bounds [0, 0.5]
Angle     arg(v), range [-pi, pi]
```

**AURORA descriptor:** `D_theta(x) = (1/(N-n)) * SUM_{i=n+1}^{N} z_i`, the mean latent over the
trajectory, from a VAE compressing a **32x32x3 crop centred on the centre of mass** into 8 dims.
The first `n` steps (a development phase) are excluded from both fitness and descriptor.

**Viability constraints (hard gates, evaluated before fitness):**
- mass evaporation: `m < m_min` -> discard
- mass explosion: `m > m_max` -> discard
- mass spread `sigma_m` above a bound -> discard (prevents diffuse smears)

**[UNVERIFIED]** I could not extract the exact numeric values of `m_min`, `m_max`, and the spread
bound from the paper text; the PDF's numeric tables did not survive extraction and the project page
does not list them. Treat these as parameters you tune.

**Mutation operator: iso+LineDD**, the standard QD variation operator:
```
x = x_1 + sigma_1 * N(0, I) + sigma_2 * (x_2 - x_1) * N(0, 1)
```
combining an isotropic perturbation around parent `x_1` with a directional component along the line
between two parents. Reported coverage ~39-52% of the descriptor space.

### 2.6 Flow Lenia's evolutionary objectives

[Flow Lenia](https://arxiv.org/abs/2212.07906) evolves parameters with these explicit fitness
functions, which are the most directly copyable formulas in the whole literature:

```
Directed motion:  f(theta) = dist( phi(A^0), phi(A^400) )
                  (distance travelled by centre of mass over 400 steps)

Angular motion:   distance travelled plus the angle between trajectory segments

Chemotaxis:       f(theta) = SUM_x A^500(x) * Gamma(x) / SUM_x A^500(x)
                  (mass-weighted average of an external gradient field Gamma)
```

The chemotaxis form is the general template worth internalising: **`SUM_x A(x) * W(x) / SUM_x A(x)`
is a mass-weighted average of any per-cell scalar field `W`, and it is a single fused reduce.** You
can plug in distance-from-tile-centre (giving centeredness), a nutrient gradient, or anything else.

### 2.7 ASAL: foundation-model "interestingness"

[*Automating the Search for Artificial Life with Foundation Models*](https://arxiv.org/abs/2412.17799)
(Kumar et al., Sakana AI / MIT, published in *Artificial Life* 31(3) 368-),
[project page](https://asal.sakana.ai/), [code](https://github.com/SakanaAI/asal). Three objectives,
all defined over CLIP embeddings of rendered frames:

```
Supervised target:
  theta* = argmax_theta  E_T [ < VLM_img(R S^T(theta)), VLM_txt(prompt_T) > ]

Open-endedness:
  theta* = argmin_theta  E_T [ max_{T' < T} < VLM_img(R S^T(theta)), VLM_img(R S^T'(theta)) > ]

Illumination:
  {theta_0*..theta_n*} = argmin  E_{theta,T} [ max_{theta' != theta}
                                  < VLM_img(R S^T(theta)), VLM_img(R S^T'(theta')) > ]
```

Lenia is parameterised with 45 dynamics parameters and 3072 initial-state dims (identical to
Leniabreeder), 256 timesteps, optimised with **Sep-CMA-ES**.

**The open-endedness objective is the conceptually important one and it does not need CLIP.** Strip
the foundation model out and it says: *a simulation is open-ended to the degree that its current
state is dissimilar to every state it has previously visited.* You can implement that with any
embedding, including a cheap handcrafted feature vector. See section 5 for a concrete cheap version.

The illumination objective similarly reduces to: *minimise each tile's maximum similarity to any
other tile*, which is a pairwise novelty term across your 64-tile population, and at 64 tiles the
full 64x64 similarity matrix is trivially affordable.

### 2.8 What the literature collectively says about "interestingness"

Synthesising across all of the above, there is a consistent three-layer structure and **no paper
uses a single scalar fitness alone**:

1. **A hard viability gate.** Dead (all cells 0 or 1), exploded (mass above bound or spread across
   the whole grid), or evaporated (mass below bound). Applied *before* fitness. Universal: Chan's
   survival filter, Reinke's dead/animal classification, Leniabreeder's three constraints.
2. **A behaviour descriptor** used for *diversity*, not for ranking: mass, velocity, angle, colour,
   Hu moments, or a learned latent.
3. **A quality score** within a niche: speed, mass stability, homeostasis, or novelty over time.

The consistent finding, stated most explicitly by Etcheverry et al., is that **optimising a single
scalar collapses the population**, and that diversity-preserving archives (MAP-Elites, IMGEP goal
spaces) find dramatically more distinct lifeforms for the same simulation budget.

---

## 3. Later work

**Particle Lenia** (Mordvintsev, Niklasson, Randazzo, Google Research;
[writeup](https://google-research.github.io/self-organising-systems/particle-lenia/)). Abandons the
grid entirely for `n` particles moving down an energy gradient, `dp_i/dt = -grad E(p_i)`, with
`E = R - G`. The Lenia field is `U(x) = SUM_i K(||x - p_i||)` with
`K(r) = w_K exp(-(r - mu_K)^2 / sigma_K^2)`; the growth field is
`G(u) = exp(-(u - mu_G)^2 / sigma_G^2)`; and repulsion is
`R(x) = (c_rep/2) SUM_i max(1 - ||x - p_i||, 0)^2`. Published parameters: `mu_K = 4.0`,
`sigma_K = 1.0`, `w_K = 0.022`, `mu_G = 0.6`, `sigma_G = 0.15`, `c_rep = 1.0`. **Fitness signal
suggestion: none directly, but the energy `E` itself is a natural scalar order parameter that a
grid Lenia lacks. It is not transferable to your texture-based design.**

**Flow Lenia** (Plantec, Hamon, Etcheverry, Oudeyer, Moulin-Frier, Chan;
[arXiv:2212.07906](https://arxiv.org/abs/2212.07906)). Makes Lenia **mass-conservative** by treating
the growth field as a flow rather than a source term:
`F_i = (1 - alpha) grad U_i - alpha grad A_Sigma` with
`alpha(p) = [ (A_Sigma(p) / theta_A)^n ]_0^1`, then advecting mass with *reintegration tracking*,
`A_i^(t+dt)(p) = SUM_p' A_i^t(p') I_i(p', p)`, which conserves `SUM_x A_c` exactly for all `t` and
all channels `c`. It also embeds the rule parameters into the substrate so they flow with the matter,
enabling multiple species in one world. **This is the strongest suggestion for a better fitness
signal: with mass conserved by construction, "did it die or explode" stops being a failure mode and
your fitness function no longer needs to spend most of its capacity on viability gating.** If petri
ever feels like it is mostly rejecting garbage, Flow Lenia is the structural fix.

**Asymptotic Lenia** (Kawaguchi, Suzuki, Arita et al.; formulation restated in
[The Glider Equation for Asymptotic Lenia, arXiv:2508.04167](https://arxiv.org/html/2508.04167v1)).
Replaces the growth-plus-clip update with a smooth relaxation toward a target:
`du/dt = T(K * u) - u`, with `T(x) = 2 exp(-(x - mu)^2 / (2 sigma^2)) - 1` and `K` normalised so
`INTEGRAL K = 1`. The state is bounded naturally rather than by clipping, so the system is a genuine
PDE and admits attractor, Lyapunov-exponent, and fractal-dimension analysis. It is also **independent
of the timestep tick**, which removes `T` as a confound. Example glider: `mu = 0.21`,
`sigma = 0.018`, ring weights `[5/6, 7/12, 1]`, moving ~3.4 pixels per time unit. **Fitness
suggestion: yes, indirectly. Because it is timestep-independent, fitness values are comparable
across genomes with different `dt`, which standard Lenia cannot promise.** Relevant to your design,
see section 5.

**Growing Neural Cellular Automata** (Mordvintsev, Randazzo, Niklasson, Levin;
[distill.pub/2020/growing-ca](https://distill.pub/2020/growing-ca/)). Different lineage: each cell
holds a 16-dim vector (RGB, alpha, 12 hidden), perceives via fixed Sobel filters concatenated with
its own state (48 dims), and updates through a ~8000-parameter two-layer network with a zero-initialised
final layer. Alive masking uses `alpha > 0.1`. Updates are stochastically masked at 50% to break
synchrony. Trained by **pixel-wise L2 loss on RGBA against a target image**, with a 1024-sample pool
where the highest-loss sample is reset to the seed each batch, which is what teaches persistence
rather than just growth; damage is added to the three lowest-loss samples to teach regeneration.
**Fitness suggestion: the pool trick is the transferable idea. Re-seeding the worst performer and
keeping a pool of partially-developed states is exactly how you stop a population from being scored
only on its transient.** The L2-to-target loss itself is not applicable to petri since you have no
target image.

**Genetic algorithms on Lenia parameters specifically.** Chan's own GA in
[Expanded Universe](https://arxiv.org/abs/2005.03742) (section 2.2 above) is the earliest, using
movement speed and mass oscillation as fitness with a survival filter. Leniabreeder
([arXiv:2406.04235](https://arxiv.org/abs/2406.04235)) is the most thorough, and its central claim
is precisely that **plain GA-style single-objective selection is the wrong tool and MAP-Elites is
the right one.** ASAL ([arXiv:2412.17799](https://arxiv.org/abs/2412.17799)) uses Sep-CMA-ES on the
45-parameter Lenia vector. A recent parameter-space cartography paper,
[Visualizing the Structure of Lenia Parameter Space (arXiv:2601.01932)](https://arxiv.org/pdf/2601.01932),
sweeps `mu` and `sigma` and classifies each system as **stable** ("trajectory enters a loop"),
**metastable** ("centre of mass stabilizes around its long-term mean"), or unclassified, and reports
that solitons live "in a transition region between the stable and metastable phase". Their sweep:
100x100 grid, `R = 13`, `dt = 0.1`, `T_max ~ 7000` steps, 8 kernel shapes, ~10,000 systems per
kernel, 64 initial configurations each, over `10^5` systems total, with the main visualisation
window `0.1 <= mu <= 0.5` and `0 < sigma <= 0.1`.

---

## 4. Practical numerics

### 4.1 Timestep and T

There is **no published closed-form stability bound for Lenia's `T`** that I could find. What is
published:

- `dt = 1/T`, and `T = 10` is Chan's standard across essentially every named species
  ([animals.json](https://github.com/Chakazul/Lenia/blob/master/Python/animals.json)).
- Chan tested `T` from **4 to 2560** and found convergence to the continuum limit: "structure-related
  measures (m, r_m) go down and dynamics-related measures (g, dg_m, s_m) go up, reaching each
  continuum limit asymptotically"
  ([ar5iv 1812.05433](https://ar5iv.labs.arxiv.org/html/1812.05433)).
- The parameter-space sweep paper uses `dt = 0.1` (`T = 10`)
  ([arXiv:2601.01932](https://arxiv.org/pdf/2601.01932)).
- Reinke et al. search `T in [1, 20]` ([arXiv:1908.06663](https://arxiv.org/abs/1908.06663)).

**A bound you can derive directly from the published update rule** (this is my derivation, not a
citation): since `G` maps into `[-1, 1]`, the per-step change satisfies
`|A^(t+dt) - A^t| <= dt = 1/T` before clipping. So the scheme cannot blow up numerically at any `T`;
the clip guarantees boundedness. What *does* break at small `T` is fidelity, not stability. At
`T = 1` a cell can swing the full `[0,1]` range in one step and the Euler integration bears no
resemblance to the continuum system. **Practical floor: `T >= 4` (Chan's own lowest tested value).
Practical default: `T = 10`.** Going above `T ~ 30` mostly buys you slow motion at linear cost.

Because the clip is what provides boundedness rather than a CFL-style condition, **`T` is not a
stability knob you need to evolve.** See section 5.

### 4.2 Kernel radius R and pattern quality

- Chan: "for sufficiently fine space resolution (`R > 12`), patterns in Lenia are minimally
  affected" by transformations, with "near constant metrics of Orbium over various space
  resolutions R". Patterns are stored with "space resolution R as small as possible (usually
  `10 <= R <= 20`)" ([ar5iv 1812.05433](https://ar5iv.labs.arxiv.org/html/1812.05433)).
- `R = 13` is the de facto standard: it is Orbium's value, and the value chosen by the
  parameter-space sweep ([arXiv:2601.01932](https://arxiv.org/pdf/2601.01932)).
- Reinke et al. search `R in [2, 20]` ([arXiv:1908.06663](https://arxiv.org/abs/1908.06663)).
- Chan's own species table spans `R` from 10 to 27, with larger `R` used for multi-ring species
  (`3S1s` uses `R = 27` with `beta = [1/2, 1, 1]`), which makes sense: with `B` rings each ring is
  only `R/B` pixels thick, so multi-ring kernels need proportionally larger `R` to resolve.

**Rule of thumb: `R >= 12` for fidelity; `R >= 12 * B` if you want `B` rings to be individually
resolved.**

Grid-to-R ratios actually used in published work: 256/13 ~ 20 (Reinke), 128/13 ~ 10 (Leniabreeder),
100/13 ~ 7.7 (parameter-space sweep). So **a universe should be at least ~8R across, preferably
~10R.**

### 4.3 FFT versus direct convolution

Chan's reference implementation uses FFT throughout (`np.fft.fft2` / `np.fft.ifft2`, with an
optional GPU path, in
[`Python/old/Lenia.py`](https://github.com/Chakazul/Lenia/blob/master/Python/old/Lenia.py)), because
on CPU the crossover is very early: FFT beats naive convolution once the kernel exceeds roughly 8x8
([Čadík et al., FFT and Convolution Performance in Image Filtering on GPU](http://cadik.posvete.cz/papers/cadikm-iv06-gpu.pdf);
[fft-conv-pytorch](https://github.com/fkodom/fft-conv-pytorch)). At `R = 13` the kernel is 27x27, so
on CPU FFT wins by a wide margin.

**On GPU the picture is different and this matters for petri.** Direct convolution stays competitive
far longer because the taps hit texture cache and the work is embarrassingly parallel. The
[GPU-accelerated Lenia](https://github.com/Aloeminium108/lenia) project reports naive GPU convolution
"runs blazingly fast on any desktop with a good GPU, but hardly runs at all on mobile phones", and
"quickly hits a wall when the size of the kernel is increased".

Concrete arithmetic for your case. Direct cost is `(2R+1)^2` taps per cell:

| R | taps/cell | 1024x1024 texture, taps/step | at 60 fps |
|---|---|---|---|
| 6 | 169 | 177 M | 10.6 G/s |
| 8 | 289 | 303 M | 18.2 G/s |
| 10 | 441 | 462 M | 27.7 G/s |
| 13 | 729 | 764 M | 45.9 G/s |
| 16 | 1089 | 1142 M | 68.5 G/s |

A discrete desktop GPU handles the `R = 13` row; integrated and mobile GPUs will not. Two things
worth knowing:

- **The Lenia kernel is radially symmetric but not separable**, so you cannot factor the 2D pass into
  two 1D passes. Radial symmetry reduces the number of *distinct weights* (you can store a 1D
  lookup indexed by `r`) but not the number of *taps*, and taps are the cost.
- **FFT is the wrong tool for a tiled population.** You would need 64 independent 2D FFTs per step
  (each tile has its own kernel, so you cannot transform the whole texture once), which means a
  batched FFT with complex ping-pong buffers and `log2(N)` passes per tile per direction. The
  machinery cost dwarfs the benefit at these sizes.

**Verdict for petri: direct `O(R^2)` sum, and treat `R` as a global constant you tune for
performance, not a per-tile evolved gene.**

---

## 5. What this means for petri

### 5.1 Where the current design looks wrong against the literature

**(a) Evolving `R` is a mistake.** `R` is a spatial *resolution* parameter, not a rule parameter.
Chan shows explicitly that Lenia patterns are approximately scale-invariant for `R > 12` ("near
constant metrics of Orbium over various space resolutions R"). So mutating `R` mostly re-renders the
same creature at a different size rather than exploring new dynamics, and it burns search budget on
a direction with almost no behavioural payoff. It also costs you a large engineering win: with a
global `R` you can precompute **one** normalised kernel as a 1D radial lookup shared by all 64 tiles,
and every tile has identical tap counts, so no warp divergence. Note that every serious search paper
does exactly this: Leniabreeder fixes `(r_k * R, beta_k)` "shared across the population" and evolves
only `(mu_k, sigma_k, h_k)`.
**Do instead: fix `R = 13` globally. Spend the freed genome dimensions on `beta`.**

**(b) Evolving `dt` is also a mistake, and a worse one, because it is exploitable.** `dt = 1/T` is a
discretisation parameter. Chan's `T = 4..2560` sweep shows that as `T` rises, "dynamics-related
measures (g, dg_m, s_m) go up" and "structure-related measures (m, r_m) go down". So `dt` directly
scales the very quantities you are about to use as fitness. If your fitness rewards mass stability,
selection will drive `dt` toward zero, because a smaller step trivially makes everything change less
per frame. If your fitness rewards speed measured per *step*, selection drives `dt` up. Either way
you get a degenerate optimiser that tunes the integrator instead of finding creatures.
**Do instead: fix `T = 10`.** If you really want `T` in the genome, bound it to `[8, 16]` and
**measure every fitness quantity per unit simulated time, not per step** (i.e. divide rates by `dt`,
and always compare genomes over an equal number of *simulated seconds*, meaning unequal step counts).
This is the confound Asymptotic Lenia was designed to remove.

**(c) A single scalar fitness plus truncation selection will collapse your population.** This is the
central, repeatedly-confirmed finding of the discovery literature. Etcheverry et al. state it
directly: "Maximizing diversity in one BC space may lead to poor diversity in other,
possibly-interesting, BC spaces." Leniabreeder's entire thesis is that QD beats single-objective
search on this substrate. With 64 tiles and truncation selection you will find one glider and then
64 copies of it by roughly generation 10.
**Do instead: run MAP-Elites over your 64 tiles.** You already have the perfect structure for it:
the 64 tiles *are* the archive. Pick a 2D descriptor, use an 8x8 grid of bins, and let each tile hold
the elite of one bin. Replacement rule: a child enters bin `b` if `b` is empty or the child's fitness
beats the incumbent. This is a ~20 line change from truncation selection and it is the single
highest-value thing in this document.

**(d) Scoring on a single frame will be noisy and wrong.** Chan warns that persistence type "is
unpredictable ... unless we put it into simulation for a considerable (potentially infinite) amount
of time". Every published method scores over a window, and Leniabreeder explicitly discards the
first `n` steps as a development phase.
**Do instead: run a development phase (say 100 steps) unscored, then accumulate statistics over a
window (say 200 steps) using a running mean and variance.**

### 5.2 Concrete parameter bounds

Derived from Chan's species table plus the published sweeps:

| Parameter | Recommendation | Justification |
|---|---|---|
| `R` | **fixed at 13** | Orbium's value; the sweep paper's value; `> 12` for fidelity |
| `T` | **fixed at 10** | Chan's standard across all named species |
| `mu` | evolve in `[0.10, 0.50]` | Chan's species span 0.11-0.40; sweep window is 0.1-0.5 |
| `sigma` | evolve in `[0.005, 0.10]` | Chan's species span 0.012-0.0797; sweep window is 0-0.1 |
| `beta` | evolve `[b1, b2, b3]` each in `[0,1]` | Reinke et al.'s exact search space |
| kernel core | fixed exponential (`bump4`) | used by every named species |
| growth | fixed exponential (gaussian) | used by every named species |
| tile size | `>= 8R = 104`, so **128x128** | published ratios: 100/13, 128/13, 256/13 |

64 tiles at 128x128 gives a 1024x1024 texture, which matches the `R=13` row in the table in section
4.3. If that is too slow, drop to `R = 8` with 96x96 tiles rather than shrinking tiles at `R = 13`.

**Seed your initial population on the `sigma/mu` band.** From the species table in section 1.6, all
twelve of Chan's rank-1 species satisfy `sigma/mu` in `[0.10, 0.20]`. Sampling
`mu ~ U(0.10, 0.50)` and then `sigma = mu * U(0.10, 0.20)` puts random genomes inside the
life-bearing region instead of scattering them across a mostly-dead 2D box. (This band is my
derivation from Chan's published table, not a claim he makes; but it is a strong empirical
regularity across all twelve species and costs nothing to exploit.)

**Mutation scales.** Neighbouring species in Chan's table differ by roughly 0.005 to 0.04 in `mu`
and 0.003 to 0.01 in `sigma`. Since niches are continuous but narrow, use per-parameter scales:
`mu += N(0, 0.005)`, and mutate `sigma` multiplicatively (`sigma *= exp(N(0, 0.08))`) because it
spans more than a decade and additive noise at `sigma = 0.015` behaves nothing like additive noise at
`sigma = 0.08`. If you want the published operator, use iso+LineDD from Leniabreeder:
`x = x1 + sigma_1 * N(0,I) + sigma_2 * (x2 - x1) * N(0,1)`.

### 5.3 A concrete fitness design

Three layers, matching what the literature actually does.

**Layer 1: hard viability gate (compute first, skip fitness if it fails).**

Let `m = (1/L^2) SUM_x A(x)` be normalised mass over the tile.
```
dead      if  m < 1e-3                    (evaporated)
dead      if  m > 0.60                    (saturated / exploded)
dead      if  V = (1/L^2) |{x : A(x) > 1e-4}| > 0.5    (smeared over the tile)
dead      if  |m_t - m_{t-1}| == 0 for the whole window (frozen)
```
The `A(x) > 1e-4` threshold is Reinke et al.'s exact `eps`. The mass bounds are Leniabreeder's
constraint structure (their numeric values are **[UNVERIFIED]**, so tune these). Reinke's "dead if
all cells are 0 or 1" is elegant but needs a per-cell test; the mass-plus-volume version above is a
cheaper GPU proxy for the same thing.

**Layer 2: descriptor for the MAP-Elites archive (2D, 8x8 bins over 64 tiles).**

The best-supported pair, taken from Leniabreeder's descriptor list:
```
d1 = mean speed of centre of mass,  binned over [0, 0.5] cells/step
d2 = mean normalised mass m,        binned over [0, 0.3]
```
Centre of mass on a **torus** must be computed with the circular-mean trick, not a plain average:
map `x` to an angle `theta = 2*pi*x/L`, accumulate `SUM A(x) cos(theta)` and `SUM A(x) sin(theta)`
separately per axis, then `xbar = (L/2pi) * atan2(S_sin, S_cos)`. A naive `SUM x*A / SUM A` gives
garbage the moment a creature straddles the wrap seam, and it will straddle it constantly. This is
the most likely single bug in a tiled Lenia implementation.

**Layer 3: quality score within the bin.**

Start with Leniabreeder's homeostasis fitness, which is the one that best matches "lifelike":
```
F = -Var_t( m_t )         over the scoring window, after the development phase
```
optionally combined with Chan's / Flow Lenia's locomotion term:
```
F = w1 * mean_t(speed_t) - w2 * Var_t(m_t) - w3 * Var_t(angle_t)
```
All three terms are from published fitness functions (Flow Lenia's directed and angular motion,
Leniabreeder's negative mass variance and negative angle variance). Normalise each term by its
running population percentile before combining, otherwise `w1..w3` are unusable across generations.

**A cheap "interestingness" term if you want one signal instead of an archive.** ASAL's
open-endedness objective, with CLIP replaced by a handcrafted feature vector, is fully affordable at
your scale. Build a small per-frame feature vector `z_t` (say 8 dims: `m`, `V`, `m/V`, gyradius
`r_m`, speed, `|growth|`, and two low-order Hu moments), keep a ring buffer of the last `k` frames,
and score:
```
F_oe = -max_{t' in buffer, t' < t} cosine( z_t, z_t' )
```
This rewards a tile whose current state does not resemble any recent state, which is exactly ASAL's
Equation 3 at a fraction of the cost. Use Hu moments (per Etcheverry et al.'s Lenia-Statistics BC
space) if you want the features to be rotation- and scale-invariant.

**One thing to skip.** Reinke et al.'s "animal" criterion (>= 80% of activation in one finite
connected component) is the most principled "is this a creature" test in the literature, but
connected-component labelling is genuinely awkward on GPU. The cheap proxy that captures most of it:
require gyradius `r_m` to be small relative to the tile (`r_m < L/6`, say) and mass-weighted
centeredness after recentering to be high. That combination rejects both the diffuse smear and the
grid-spanning pattern without needing a union-find pass.

### 5.4 Implementation notes specific to your tiled design

- **Each tile needs its own toroidal wrap.** Convolution taps must wrap within the tile, not into the
  neighbouring tile. Compute `local = global - tile_origin`, wrap `local` modulo tile size, then add
  the origin back. Getting this wrong produces plausible-looking output where creatures leak between
  universes and the whole population silently correlates.
- **Precompute the kernel once.** With `R` global and `beta` per tile, precompute `K_C(frac(B*r))`
  into a 1D radial lookup and apply the per-tile `beta` at tap time. Then only the normalisation
  constant `|K_S|` is per tile, and it is a 64-entry buffer computed once per genome change, not per
  frame.
- **Fuse the reduce.** Mass, volume, the two circular-mean accumulators, and the sum of squares for
  gyradius are all sums over the same tile. One workgroup-per-tile reduction pass producing a
  64-entry struct buffer gives you every statistic in section 5.3 in a single dispatch.

---

## References

**Core formulation**
- Chan, B. W.-C. (2019). *Lenia: Biology of Artificial Life*. Complex Systems 28(3), 251-286.
  [arXiv:1812.05433](https://arxiv.org/abs/1812.05433) |
  [full text](https://ar5iv.labs.arxiv.org/html/1812.05433)
- Chan, B. W.-C. (2020). *Lenia and Expanded Universe*. ALIFE 2020.
  [arXiv:2005.03742](https://arxiv.org/abs/2005.03742) |
  [full text](https://ar5iv.labs.arxiv.org/html/2005.03742)
- Chan, B. W.-C. *Chakazul/Lenia* reference implementation.
  [GitHub](https://github.com/Chakazul/Lenia) |
  [animals.json](https://github.com/Chakazul/Lenia/blob/master/Python/animals.json) |
  [LeniaND.py](https://github.com/Chakazul/Lenia/blob/master/Python/LeniaND.py) |
  [Lenia-LifeForms.js](https://github.com/Chakazul/Lenia/blob/master/JavaScript/Lenia-LifeForms.js)

**Automated discovery and fitness**
- Reinke, C., Etcheverry, M., Oudeyer, P.-Y. (2020). *Intrinsically Motivated Discovery of Diverse
  Patterns in Self-Organizing Systems*. ICLR 2020.
  [arXiv:1908.06663](https://arxiv.org/abs/1908.06663) |
  [full text](https://ar5iv.labs.arxiv.org/html/1908.06663) |
  [blog](http://developmentalsystems.org/intrinsically_motivated_discovery_of_diverse_patterns)
- Etcheverry, M., Moulin-Frier, C., Oudeyer, P.-Y. (2020). *Hierarchically Organized Latent Modules
  for Exploratory Search in Morphogenetic Systems*. NeurIPS 2020.
  [arXiv:2007.01195](https://arxiv.org/abs/2007.01195) |
  [project](https://mayalene.github.io/holmes/) | [code](https://github.com/mayalenE/holmes/)
- Faldor, M., Cully, A. (2024). *Toward Artificial Open-Ended Evolution within Lenia using
  Quality-Diversity*. ALIFE 2024. [arXiv:2406.04235](https://arxiv.org/abs/2406.04235) |
  [project](https://leniabreeder.github.io/)
- Kumar, A. et al. (2024). *Automating the Search for Artificial Life with Foundation Models*.
  Artificial Life 31(3). [arXiv:2412.17799](https://arxiv.org/abs/2412.17799) |
  [project](https://asal.sakana.ai/) | [code](https://github.com/SakanaAI/asal)
- *Visualizing the Structure of Lenia Parameter Space*.
  [arXiv:2601.01932](https://arxiv.org/pdf/2601.01932) |
  [explorer](https://lenia-explorer.vercel.app/)

**Variants**
- Plantec, E. et al. (2022). *Flow Lenia: Mass conservation for the study of virtual creatures in
  continuous cellular automata*. [arXiv:2212.07906](https://arxiv.org/abs/2212.07906) |
  [full text](https://ar5iv.labs.arxiv.org/html/2212.07906)
- Mordvintsev, A., Niklasson, E., Randazzo, E. *Particle Lenia*. Google Research, Self-Organising
  Systems.
  [writeup](https://google-research.github.io/self-organising-systems/particle-lenia/)
- Kawaguchi, T., Suzuki, R., Arita, T., Chan, B. *Introducing asymptotics to the state-updating rule
  in Lenia*. ALIFE 2021. Formulation restated in *The Glider Equation for Asymptotic Lenia*,
  [arXiv:2508.04167](https://arxiv.org/html/2508.04167v1)
- Mordvintsev, A., Randazzo, E., Niklasson, E., Levin, M. (2020). *Growing Neural Cellular
  Automata*. Distill. [distill.pub/2020/growing-ca](https://distill.pub/2020/growing-ca/)

**Numerics**
- Čadík, M. et al. *FFT and Convolution Performance in Image Filtering on GPU*. IV 2006.
  [PDF](http://cadik.posvete.cz/papers/cadikm-iv06-gpu.pdf) |
  [IEEE](https://ieeexplore.ieee.org/document/1648322/)
- *fft-conv-pytorch* (crossover discussion).
  [GitHub](https://github.com/fkodom/fft-conv-pytorch)
- *GPU-Accelerated Lenia* (naive GPU convolution scaling).
  [GitHub](https://github.com/Aloeminium108/lenia)

---

## Things I could not verify

- **Leniabreeder's numeric viability thresholds** (`m_min`, `m_max`, mass-spread bound). The
  constraint *structure* is stated in the paper; the numbers did not survive PDF extraction and are
  not on the project page.
- **Numeric `(mu, sigma)` boundaries of the soliton region.**
  [arXiv:2601.01932](https://arxiv.org/pdf/2601.01932) locates solitons qualitatively "in a
  transition region between the stable and metastable phase" and shows it as a region in a figure,
  but states no coordinates. My `sigma/mu in [0.10, 0.20]` band is derived from Chan's species table,
  not from that paper.
- **A published stability bound on `T`.** None exists that I could find. The `|dA| <= 1/T` bound in
  section 4.1 is my derivation from the published update rule, not a citation.
- **Orbium's canonical sigma.** Chan's own repo contains both 0.015 and 0.017 in different files, as
  documented in section 1.6.
