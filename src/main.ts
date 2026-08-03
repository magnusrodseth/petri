import { Petri, WebGPUUnavailableError } from "./gpu/engine";
import {
  decodeStats,
  scoreTile,
  DEFAULT_WEIGHTS,
  DRIFT_SATURATION,
  type Weights,
} from "./sim/scoring";
import {
  makeArchive,
  nextGeneration,
  coverage,
  type Candidate,
} from "./sim/mapelites";
import { driftPerStep, type Vec2 } from "./sim/torus";
import { mulberry32 } from "./sim/rng";
import { GENE_BOUNDS } from "./sim/genome";
import { WORLD } from "./sim/constants";
import { wellName, wellRow, wellCol } from "./sim/plate";
import { initGlosses } from "./ui/gloss";
import { initExplainer } from "./ui/explainer";
import type { Genome } from "./sim/lenia";

/** Simulation ticks between two centre-of-mass samples. */
const STEPS_PER_SAMPLE = 8;
/** Samples per generation. Drift needs a window, not a single frame. */
const SAMPLES_PER_GENERATION = 20;
/** Generations of history the sparkline keeps. */
const HISTORY = 96;
/**
 * Wells reseeded per frame, and how many frames a well takes to fade in.
 *
 * Replacing all sixty-four worlds in one frame reads as a flash across the
 * whole plate, which is unpleasant to sit in front of. Spreading the work over
 * frames turns the generation boundary into a ripple, and the fade turns each
 * well's hard cut into something the eye can follow.
 */
const RESEED_PER_FRAME = 2;
const FADE_FRAMES = 45;

const $ = <T extends HTMLElement>(id: string): T =>
  document.getElementById(id) as T;

const state = {
  running: true,
  weights: { ...DEFAULT_WEIGHTS } as Weights,
  mutationRate: 0.08,
  stepsPerFrame: 1,
  generation: 0,
  steps: 0,
};

async function boot(): Promise<void> {
  const canvas = $<HTMLCanvasElement>("world");
  canvas.width = WORLD.cols * WORLD.tileSize;
  canvas.height = WORLD.rows * WORLD.tileSize;

  buildGutters();
  initGlosses();

  let petri: Petri;
  try {
    petri = await Petri.create(canvas, { ...WORLD, seed: 1337 });
  } catch (err) {
    showError(err);
    return;
  }

  const rnd = mulberry32(0xc0ffee);
  const tileCount = petri.layout.tileCount;
  const archive = makeArchive(WORLD.cols, WORLD.rows);

  let comHistory: Vec2[][] = Array.from({ length: tileCount }, () => []);
  let coverageHistory: number[] = [];
  let stepsSinceSample = 0;
  let elite = -1;
  let gpuMs = 0;
  let inFlight = false;

  /** Tiles waiting to be reseeded, drained a few per frame. */
  let pending: { index: number; genome: Genome }[] = [];
  const ages = new Float32Array(tileCount).fill(1);
  petri.setAges(ages);

  function drainReseeds(): void {
    if (pending.length === 0) return;
    for (const job of pending.splice(0, RESEED_PER_FRAME)) {
      // Genome and state change together, so a well never runs a new rule on
      // an old field.
      petri.setGenomeAt(job.index, job.genome);
      petri.reseedTiles([job.index], rnd);
      ages[job.index] = 0;
    }
  }

  function ageTiles(): void {
    let changed = false;
    for (let i = 0; i < ages.length; i++) {
      if (ages[i]! < 1) {
        ages[i] = Math.min(1, ages[i]! + 1 / FADE_FRAMES);
        changed = true;
      }
    }
    if (changed) petri.setAges(ages);
  }

  petri.setOverlay(-1, true);
  wireControls(petri);
  initExplainer({ onReseed: () => $("btn-reseed").click() });

  function evolve(raw: Float32Array): void {
    const evaluated: Candidate[] = [];
    let best = -Infinity;

    for (let i = 0; i < tileCount; i++) {
      const stats = decodeStats(raw, i, WORLD.tileSize);
      // driftPerStep returns cells per SAMPLE; convert to cells per tick.
      const drift =
        driftPerStep(comHistory[i]!, WORLD.tileSize, WORLD.tileSize) /
        STEPS_PER_SAMPLE;
      const fitness = scoreTile(stats, drift, state.weights);

      evaluated.push({
        genome: petri.genomes[i]!,
        fitness,
        descriptor: {
          density: stats.mean,
          movement: Math.min(1, drift / DRIFT_SATURATION),
        },
      });

      if (fitness > best) {
        best = fitness;
        elite = i;
      }
    }

    const next = nextGeneration(archive, evaluated, rnd, {
      mutationRate: state.mutationRate,
    });

    // Queued rather than applied, so the plate ripples instead of flashing.
    // Shuffled, because draining in index order sweeps a visible wipe left to
    // right down the plate; scattered, it reads as wells turning over.
    pending = next.reseeded.map((index) => ({
      index,
      genome: next.genomes[index]!,
    }));
    for (let i = pending.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [pending[i], pending[j]] = [pending[j]!, pending[i]!];
    }

    state.generation++;
    const filled = coverage(archive);
    coverageHistory.push(filled / archive.bins.length);
    if (coverageHistory.length > HISTORY) coverageHistory.shift();

    petri.setOverlay(elite, true);
    comHistory = Array.from({ length: tileCount }, () => []);

    $("gen").textContent = String(state.generation);
    $("niches").textContent = `${filled}/${archive.bins.length}`;
    $("elite-well").textContent = wellName(elite, WORLD.cols);
    $("elite-score").textContent = `score ${best.toFixed(3)}`;

    lightGutters(elite);
    drawGenome(evaluated[elite]!.genome);
    drawSpark(coverageHistory);
  }

  async function sample(): Promise<void> {
    const raw = await petri.readStats();
    if (!raw) return;

    for (let i = 0; i < tileCount; i++) {
      comHistory[i]!.push(decodeStats(raw, i, WORLD.tileSize).com);
    }
    if (comHistory[0]!.length >= SAMPLES_PER_GENERATION) evolve(raw);
  }

  async function frame(): Promise<void> {
    requestAnimationFrame(() => void frame());

    // Never queue a second batch while the GPU is still draining the first.
    // Submitting faster than the GPU can retire is what makes a WebGPU page
    // lock up the whole machine rather than just running slowly.
    if (inFlight) return;
    inFlight = true;

    try {
      if (!state.running || document.hidden) {
        petri.render();
        return;
      }

      drainReseeds();
      ageTiles();

      const t0 = performance.now();
      petri.step(state.stepsPerFrame);
      petri.render();
      await petri.whenIdle();

      const elapsed = (performance.now() - t0) / state.stepsPerFrame;
      gpuMs = gpuMs === 0 ? elapsed : gpuMs * 0.88 + elapsed * 0.12;

      state.steps += state.stepsPerFrame;
      stepsSinceSample += state.stepsPerFrame;

      if (stepsSinceSample >= STEPS_PER_SAMPLE) {
        stepsSinceSample = 0;
        await sample();
      }

      $("step").textContent = state.steps.toLocaleString("en-US");
      $("perf").textContent = gpuMs.toFixed(2);
    } finally {
      inFlight = false;
    }
  }

  function wireControls(p: Petri): void {
    const slider = (
      inputId: string,
      outputId: string,
      apply: (v: number) => void,
      format: (v: number) => string,
    ) => {
      const input = $<HTMLInputElement>(inputId);
      const output = $<HTMLOutputElement>(outputId);
      const update = () => {
        const v = Number(input.value);
        apply(v);
        output.textContent = format(v);
      };
      input.addEventListener("input", update);
      update();
    };

    const f2 = (v: number) => v.toFixed(2);
    const f3 = (v: number) => v.toFixed(3);

    slider("in-mass", "w-mass", (v) => (state.weights.mass = v), f2);
    slider("in-activity", "w-activity", (v) => (state.weights.activity = v), f2);
    slider("in-structure", "w-structure", (v) => (state.weights.structure = v), f2);
    slider("in-locomotion", "w-locomotion", (v) => (state.weights.locomotion = v), f2);
    slider("in-mut", "w-mut", (v) => (state.mutationRate = v), f3);
    slider("in-speed", "w-speed", (v) => (state.stepsPerFrame = v), String);

    const pause = $<HTMLButtonElement>("btn-pause");
    pause.addEventListener("click", () => {
      state.running = !state.running;
      pause.textContent = state.running ? "Pause" : "Resume";
    });

    $("btn-reseed").addEventListener("click", () => {
      p.reset(Math.floor(Math.random() * 0xffffff));
      archive.bins.fill(null);
      pending = [];
      ages.fill(0);
      p.setAges(ages);
      state.generation = 0;
      state.steps = 0;
      elite = -1;
      coverageHistory = [];
      comHistory = Array.from({ length: tileCount }, () => []);
      p.setOverlay(-1, true);
      $("gen").textContent = "0";
      $("step").textContent = "0";
      $("niches").textContent = `0/${archive.bins.length}`;
      $("elite-well").textContent = "--";
      $("elite-score").textContent = "score --";
      lightGutters(-1);
      drawSpark([]);
    });
  }

  (window as unknown as { petriDebug: unknown }).petriDebug = {
    get generation() {
      return state.generation;
    },
    get steps() {
      return state.steps;
    },
    get elite() {
      return elite;
    },
    get well() {
      return wellName(elite, WORLD.cols);
    },
    get gpuMs() {
      return gpuMs;
    },
    get genomes() {
      return petri.genomes;
    },
    get ages() {
      return Array.from(ages);
    },
    get pending() {
      return pending.length;
    },
    get coverage() {
      return coverage(archive);
    },
    get coverageHistory() {
      return [...coverageHistory];
    },
    // Ground truth for automated checks: browser-level canvas readback and
    // screenshots both fail to see WebGPU output (see ASSUMPTIONS E4).
    readCanvas: () => petri.readCanvas(),
  };

  requestAnimationFrame(() => void frame());
}

/* ---------- plate chrome ---------- */

function buildGutters(): void {
  const cols = $("gutter-cols");
  const rows = $("gutter-rows");
  cols.replaceChildren(
    ...Array.from({ length: WORLD.cols }, (_, i) => {
      const s = document.createElement("span");
      s.textContent = String(i + 1);
      return s;
    }),
  );
  rows.replaceChildren(
    ...Array.from({ length: WORLD.rows }, (_, i) => {
      const s = document.createElement("span");
      s.textContent = "ABCDEFGH"[i] ?? "?";
      return s;
    }),
  );
}

/** Light the row and column of the best well, the way a plate reader would. */
function lightGutters(elite: number): void {
  const cols = $("gutter-cols").children;
  const rows = $("gutter-rows").children;
  const r = elite < 0 ? -1 : wellRow(elite, WORLD.cols);
  const c = elite < 0 ? -1 : wellCol(elite, WORLD.cols);

  for (let i = 0; i < cols.length; i++) cols[i]!.classList.toggle("lit", i === c);
  for (let i = 0; i < rows.length; i++) rows[i]!.classList.toggle("lit", i === r);
}

/* ---------- readouts ---------- */

function drawGenome(g: Genome): void {
  const rows = $("genome").children;
  const keys = ["mu", "sigma", "radius", "dt"] as const;

  keys.forEach((key, i) => {
    const row = rows[i];
    if (!row) return;
    const [lo, hi] = GENE_BOUNDS[key];
    const frac = Math.max(0, Math.min(1, (g[key] - lo) / (hi - lo)));

    const fill = row.querySelector<HTMLElement>(".bar i");
    const value = row.querySelector<HTMLElement>("b");
    if (fill) fill.style.width = `${(frac * 100).toFixed(1)}%`;
    if (value) {
      value.textContent =
        key === "radius" ? String(g.radius) : g[key].toFixed(4);
    }
  });
}

function drawSpark(history: readonly number[]): void {
  const canvas = $<HTMLCanvasElement>("spark");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 300;
  const h = 48;
  if (canvas.width !== Math.round(w * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#232c34";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h - 0.5);
  ctx.lineTo(w, h - 0.5);
  ctx.stroke();

  if (history.length < 2) return;

  // Fixed 0..1 scale. An autoscaled axis would make a flat run look like
  // dramatic progress.
  const x = (i: number) => (i / (history.length - 1)) * w;
  const y = (v: number) => h - 2 - Math.max(0, Math.min(1, v)) * (h - 6);

  ctx.strokeStyle = "#e8a33d";
  ctx.lineWidth = 1.25;
  ctx.lineJoin = "round";
  ctx.beginPath();
  history.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
  ctx.stroke();

  const last = history[history.length - 1]!;
  ctx.fillStyle = "#e8a33d";
  ctx.fillRect(w - 2.5, y(last) - 1.25, 2.5, 2.5);
}

function showError(err: unknown): void {
  const box = $("error");
  box.hidden = false;
  const detail = err instanceof Error ? err.message : String(err);
  box.textContent =
    err instanceof WebGPUUnavailableError
      ? `This plate needs WebGPU.\n\n${detail}\n\nChrome 113+, Edge 113+ or Safari 18+ will run it.`
      : `The plate did not start.\n\n${detail}`;
  (window as unknown as { petriError: string }).petriError = detail;
}

void boot();
