import leniaWGSL from "./shaders/lenia.wgsl?raw";
import reduceWGSL from "./shaders/reduce.wgsl?raw";
import renderWGSL from "./shaders/render.wgsl?raw";

import { makeLayout, type Layout, type LayoutSpec } from "../sim/tiling";
import { packGenomes, randomGenome } from "../sim/genome";
import { makeSeed } from "../sim/seed";
import { mulberry32 } from "../sim/rng";
import { makeKernelLut, kernelNorms } from "../sim/kernel";
import {
  STAT_SLOTS_COUNT as STAT_SLOTS,
  WORKGROUP,
  MIN_RADIUS,
  MAX_RADIUS,
} from "../sim/constants";
import type { Genome } from "../sim/lenia";

export { STAT_SLOTS };

export interface EngineOptions extends LayoutSpec {
  seed: number;
}

export class WebGPUUnavailableError extends Error {}

/**
 * The GPU side of the simulation: two ping-ponged state textures, a compute
 * pass that advances every universe at once, a reduction pass that summarises
 * each one, and a fullscreen pass that draws the lot.
 */
export class Petri {
  readonly layout: Layout;
  readonly device: GPUDevice;

  private ctx: GPUCanvasContext;
  private textures: [GPUTexture, GPUTexture];
  private views: [GPUTextureView, GPUTextureView];
  private parity = 0;

  private genomeBuffer: GPUBuffer;
  private paramsBuffer: GPUBuffer;
  private overlayBuffer: GPUBuffer;
  private statsBuffer: GPUBuffer;
  private stagingBuffer: GPUBuffer;
  private lutBuffer: GPUBuffer;
  private normsBuffer: GPUBuffer;
  private ageBuffer: GPUBuffer;
  private readbackBusy = false;
  private _genomes: Genome[] = [];

  private stepPipeline: GPUComputePipeline;
  private reducePipeline: GPUComputePipeline;
  private renderPipeline: GPURenderPipeline;

  private stepGroups: [GPUBindGroup, GPUBindGroup];
  private reduceGroups: [GPUBindGroup, GPUBindGroup];
  private renderGroups: [GPUBindGroup, GPUBindGroup];

  private constructor(
    device: GPUDevice,
    ctx: GPUCanvasContext,
    layout: Layout,
    format: GPUTextureFormat,
  ) {
    this.device = device;
    this.ctx = ctx;
    this.layout = layout;

    const { worldWidth, worldHeight, tileCount, tileSize, cols } = layout;

    const texUsage =
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST;

    const makeTex = () =>
      device.createTexture({
        size: [worldWidth, worldHeight],
        format: "r32float",
        usage: texUsage,
      });

    this.textures = [makeTex(), makeTex()];
    this.views = [this.textures[0].createView(), this.textures[1].createView()];

    this.genomeBuffer = device.createBuffer({
      size: tileCount * 4 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.paramsBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.paramsBuffer,
      0,
      new Uint32Array([worldWidth, worldHeight, tileSize, cols]),
    );

    this.overlayBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.setOverlay(-1, true);

    const statsBytes = tileCount * STAT_SLOTS * 4;
    this.statsBuffer = device.createBuffer({
      size: statsBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.stagingBuffer = device.createBuffer({
      size: statsBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    // Precomputed kernel, uploaded once. Keeps `exp` and `sqrt` out of a loop
    // that runs hundreds of millions of times per frame.
    const lut = makeKernelLut();
    const norms = kernelNorms(lut, MIN_RADIUS, MAX_RADIUS);

    this.lutBuffer = device.createBuffer({
      size: lut.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.lutBuffer, 0, lut);

    this.normsBuffer = device.createBuffer({
      size: norms.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.normsBuffer, 0, norms);

    // One float per tile driving the fade-in after a reseed.
    this.ageBuffer = device.createBuffer({
      size: Math.max(16, tileCount * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.ageBuffer, 0, new Float32Array(tileCount).fill(1));

    // Layouts are declared explicitly rather than inferred with 'auto'.
    // r32float is not filterable, so the sampled bindings must say
    // 'unfilterable-float'; inference guesses 'float' and validation then
    // rejects the bind group (ASSUMPTIONS A4).
    const sampled = {
      texture: { sampleType: "unfilterable-float" },
    } as const;

    const stepLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, ...sampled },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "read-only-storage" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "uniform" },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "read-only-storage" },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "read-only-storage" },
        },
      ],
    });

    const reduceLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, ...sampled },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, ...sampled },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "storage" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "uniform" },
        },
      ],
    });

    const renderLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, ...sampled },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: "read-only-storage" },
        },
      ],
    });

    this.stepPipeline = device.createComputePipeline({
      label: "lenia step",
      layout: device.createPipelineLayout({ bindGroupLayouts: [stepLayout] }),
      compute: { module: device.createShaderModule({ code: leniaWGSL }) },
    });

    this.reducePipeline = device.createComputePipeline({
      label: "tile stats",
      layout: device.createPipelineLayout({ bindGroupLayouts: [reduceLayout] }),
      compute: { module: device.createShaderModule({ code: reduceWGSL }) },
    });

    const renderModule = device.createShaderModule({ code: renderWGSL });
    this.renderPipeline = device.createRenderPipeline({
      label: "world",
      layout: device.createPipelineLayout({ bindGroupLayouts: [renderLayout] }),
      vertex: { module: renderModule, entryPoint: "vs" },
      fragment: { module: renderModule, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });

    // One bind group per ping-pong direction, built once.
    const stepGroup = (from: 0 | 1) =>
      device.createBindGroup({
        layout: stepLayout,
        entries: [
          { binding: 0, resource: this.views[from]! },
          { binding: 1, resource: this.views[from ^ 1]! },
          { binding: 2, resource: { buffer: this.genomeBuffer } },
          { binding: 3, resource: { buffer: this.paramsBuffer } },
          { binding: 4, resource: { buffer: this.lutBuffer } },
          { binding: 5, resource: { buffer: this.normsBuffer } },
        ],
      });

    const reduceGroup = (curr: 0 | 1) =>
      device.createBindGroup({
        layout: reduceLayout,
        entries: [
          { binding: 0, resource: this.views[curr]! },
          { binding: 1, resource: this.views[curr ^ 1]! },
          { binding: 2, resource: { buffer: this.statsBuffer } },
          { binding: 3, resource: { buffer: this.paramsBuffer } },
        ],
      });

    const renderGroup = (curr: 0 | 1) =>
      device.createBindGroup({
        layout: renderLayout,
        entries: [
          { binding: 0, resource: this.views[curr]! },
          { binding: 1, resource: { buffer: this.paramsBuffer } },
          { binding: 2, resource: { buffer: this.overlayBuffer } },
          { binding: 3, resource: { buffer: this.ageBuffer } },
        ],
      });

    this.stepGroups = [stepGroup(0), stepGroup(1)];
    this.reduceGroups = [reduceGroup(0), reduceGroup(1)];
    this.renderGroups = [renderGroup(0), renderGroup(1)];
  }

  static async create(
    canvas: HTMLCanvasElement,
    opts: EngineOptions,
  ): Promise<Petri> {
    if (!navigator.gpu) {
      throw new WebGPUUnavailableError(
        "navigator.gpu is missing. This browser does not expose WebGPU.",
      );
    }

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      throw new WebGPUUnavailableError(
        "No WebGPU adapter available. The GPU may be blocklisted.",
      );
    }

    const device = await adapter.requestDevice();

    // WebGPU validation failures are asynchronous and otherwise silent: the
    // call succeeds, the pass is dropped, and you get a black screen with no
    // exception anywhere. Surfacing them is the difference between a two-minute
    // fix and an afternoon.
    // An invalid pipeline does not throw. Every submit that uses it is dropped
    // silently and you get a black canvas with a perfectly healthy-looking
    // simulation behind it. Reported once per distinct message, because a bad
    // pipeline re-reports every single frame.
    const reported = new Set<string>();
    device.addEventListener("uncapturederror", (event) => {
      const { message } = (event as GPUUncapturedErrorEvent).error;
      const key = message.slice(0, 120);
      if (reported.has(key)) return;
      reported.add(key);
      console.error("[petri] WebGPU error:", message);
    });

    const ctx = canvas.getContext("webgpu");
    if (!ctx) {
      throw new WebGPUUnavailableError("Could not get a webgpu canvas context.");
    }

    const format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({
      device,
      format,
      alphaMode: "opaque",
      // COPY_SRC so the rendered frame can be read back for verification.
      // Browser-level canvas readback (drawImage, screenshots) is unreliable:
      // fingerprinting protection can zero it and capture pipelines can
      // recolour it, so neither can be trusted to say whether we drew anything.
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const layout = makeLayout(opts);
    const petri = new Petri(device, ctx, layout, format);
    petri.reset(opts.seed);
    return petri;
  }

  /** Fresh genomes and fresh state for every tile. */
  reset(seed: number): Genome[] {
    const rnd = mulberry32(seed);
    const genomes = Array.from({ length: this.layout.tileCount }, () =>
      randomGenome(rnd),
    );
    this.setGenomes(genomes);
    this.reseedTiles(
      Array.from({ length: this.layout.tileCount }, (_, i) => i),
      rnd,
    );
    return genomes;
  }

  /** The genome currently driving each tile, in tile order. */
  get genomes(): readonly Genome[] {
    return this._genomes;
  }

  setGenomes(genomes: readonly Genome[]): void {
    this._genomes = [...genomes];
    this.device.queue.writeBuffer(this.genomeBuffer, 0, packGenomes(genomes));
  }

  /** Upload per-tile fade values, 0 just reseeded through 1 fully settled. */
  setAges(ages: Float32Array<ArrayBuffer>): void {
    this.device.queue.writeBuffer(this.ageBuffer, 0, ages);
  }

  /**
   * Write one tile's genome without touching the others.
   *
   * Reseeding is spread over several frames, and a tile must not start running
   * its new rule until its own state has been replaced.
   */
  setGenomeAt(index: number, genome: Genome): void {
    this._genomes[index] = genome;
    this.device.queue.writeBuffer(
      this.genomeBuffer,
      index * 16,
      new Float32Array([genome.mu, genome.sigma, genome.radius, genome.dt]),
    );
  }

  setOverlay(elite: number, showGrid: boolean): void {
    const buf = new ArrayBuffer(16);
    new Int32Array(buf, 0, 1)[0] = elite;
    new Float32Array(buf, 4, 1)[0] = showGrid ? 1 : 0;
    this.device.queue.writeBuffer(this.overlayBuffer, 0, buf);
  }

  /**
   * Clear and re-seed the given tiles in BOTH textures.
   *
   * Both, because the reduction compares current against previous to measure
   * activity; writing only the current one would show a freshly reseeded tile
   * as maximally active for a frame. Writing both also means a tile that just
   * lost its genome does not carry its predecessor's dead field into the next
   * generation (ASSUMPTIONS C6).
   */
  reseedTiles(indices: readonly number[], rnd: () => number): void {
    const { tileSize, cols } = this.layout;
    const bytesPerRow = tileSize * 4;

    for (const i of indices) {
      const data = makeSeed(tileSize, rnd);
      const origin = {
        x: (i % cols) * tileSize,
        y: Math.floor(i / cols) * tileSize,
      };
      for (const texture of this.textures) {
        this.device.queue.writeTexture(
          { texture, origin },
          data,
          { bytesPerRow, rowsPerImage: tileSize },
          { width: tileSize, height: tileSize },
        );
      }
    }
  }

  /** Advance every universe by `count` steps. */
  step(count = 1): void {
    const encoder = this.device.createCommandEncoder();
    const gx = Math.ceil(this.layout.worldWidth / WORKGROUP);
    const gy = Math.ceil(this.layout.worldHeight / WORKGROUP);

    for (let i = 0; i < count; i++) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.stepPipeline);
      pass.setBindGroup(0, this.stepGroups[this.parity as 0 | 1]);
      pass.dispatchWorkgroups(gx, gy);
      pass.end();
      this.parity ^= 1;
    }

    this.device.queue.submit([encoder.finish()]);
  }

  render(): void {
    const current = this.ctx.getCurrentTexture();
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: current.createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 },
        },
      ],
    });
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.renderGroups[this.parity as 0 | 1]);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Run the reduction and read the per-tile moments back.
   *
   * Returns null if a readback is already in flight; the caller should simply
   * try again next frame rather than queue up mapping requests.
   */
  async readStats(): Promise<Float32Array | null> {
    if (this.readbackBusy) return null;
    this.readbackBusy = true;

    try {
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.reducePipeline);
      pass.setBindGroup(0, this.reduceGroups[this.parity as 0 | 1]);
      pass.dispatchWorkgroups(this.layout.tileCount);
      pass.end();
      encoder.copyBufferToBuffer(
        this.statsBuffer,
        0,
        this.stagingBuffer,
        0,
        this.stagingBuffer.size,
      );
      this.device.queue.submit([encoder.finish()]);

      await this.stagingBuffer.mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(
        this.stagingBuffer.getMappedRange().slice(0),
      );
      this.stagingBuffer.unmap();
      return copy;
    } finally {
      this.readbackBusy = false;
    }
  }

  /**
   * Render one frame and read the resulting pixels straight back off the GPU.
   *
   * Ground truth for "did we actually draw anything", independent of any
   * browser capture path. Returns BGRA bytes for the whole canvas.
   */
  async readCanvas(): Promise<Uint8Array> {
    const w = this.layout.worldWidth;
    const h = this.layout.worldHeight;
    const bytesPerRow = w * 4; // 4 bytes per bgra8unorm texel
    if (bytesPerRow % 256 !== 0) {
      throw new Error(`readCanvas needs a 256-aligned row, got ${bytesPerRow}`);
    }

    const staging = this.device.createBuffer({
      size: bytesPerRow * h,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const texture = this.ctx.getCurrentTexture();
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: texture.createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 },
        },
      ],
    });
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.renderGroups[this.parity as 0 | 1]);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow }, {
      width: w,
      height: h,
    });
    this.device.queue.submit([encoder.finish()]);

    await staging.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return bytes;
  }

  /**
   * Resolves when the GPU has finished everything submitted so far.
   *
   * The frame loop awaits this before queueing more work. Without it the CPU
   * happily submits faster than the GPU can drain, the queue grows without
   * bound, and the whole machine starts stuttering while this toy monopolises
   * the GPU (see ASSUMPTIONS E1).
   */
  async whenIdle(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  destroy(): void {
    for (const t of this.textures) t.destroy();
    this.lutBuffer.destroy();
    this.ageBuffer.destroy();
    this.normsBuffer.destroy();
    this.genomeBuffer.destroy();
    this.paramsBuffer.destroy();
    this.overlayBuffer.destroy();
    this.statsBuffer.destroy();
    this.stagingBuffer.destroy();
    this.device.destroy();
  }
}
