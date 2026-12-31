import { WasmFiles } from "./files.js";

export interface EmscriptenModuleLike {
  FS: {
    readFile: (path: string) => Uint8Array;
    writeFile: (path: string, data: Uint8Array) => void;
    unlink: (path: string) => void;
    analyzePath: (path: string) => { exists: boolean };
  };

  _malloc: (size: number) => number;
  _free: (ptr: number) => void;

  _nn_create_model: (inputDim: number) => number;
  _nn_free_model: (model: number) => void;
  _nn_create_model_with_shape: (shape: number, rank: number) => number;
  _nn_add_conv2d: (model: number, filters: number, kh: number, kw: number,
    sh: number, sw: number, ph: number, pw: number, activation: number) => void;
  _nn_add_max_pool2d: (model: number, kh: number, kw: number, sh: number, sw: number) => void;
  _nn_add_flatten: (model: number) => void;
  _nn_add_layer_norm: (model: number, epsilon: number) => void;
  _nn_add_dropout: (model: number, rate: number) => void;
  _nn_trainer_set_lr_schedule: (trainer: number, schedule: number, minLr: number) => void;
  _nn_add_dense: (model: number, units: number, activation: number) => void;
  _nn_get_input_dim: (model: number) => number;
  _nn_get_output_dim: (model: number) => number;
  _nn_get_last_error: () => number;
  _nn_clear_last_error: () => void;
  _nn_get_parameter_count: (model: number) => number;
  _nn_get_layer_count: (model: number) => number;
  _nn_get_layer_parameter_count: (model: number, layer: number) => number;
  _nn_get_layer_tensor_count: (model: number, layer: number) => number;
  _nn_get_layer_name: (model: number, layer: number, output: number, capacity: number) => number;
  _nn_get_layer_description: (model: number, layer: number, output: number, capacity: number) => number;
  _nn_get_layer_parameter_name: (
    model: number,
    layer: number,
    parameter: number,
    output: number,
    capacity: number,
  ) => number;
  _nn_get_layer_gradient_name: (
    model: number,
    layer: number,
    gradient: number,
    output: number,
    capacity: number,
  ) => number;
  _nn_get_layer_parameter_data: (
    model: number,
    layer: number,
    parameter: number,
    count: number,
    shape: number,
    capacity: number,
    rank: number,
  ) => number;
  _nn_get_layer_gradient_data: (
    model: number,
    layer: number,
    parameter: number,
    count: number,
    shape: number,
    capacity: number,
    rank: number,
  ) => number;
  _nn_get_layer_parameter_stats: (
    model: number,
    layer: number,
    parameter: number,
    min: number,
    max: number,
    mean: number,
    stddev: number,
  ) => number;
  _nn_get_layer_gradient_stats: (
    model: number,
    layer: number,
    gradient: number,
    min: number,
    max: number,
    mean: number,
    stddev: number,
  ) => number;
  _nn_get_layer_input_data: (
    model: number,
    layer: number,
    count: number,
    shape: number,
    capacity: number,
    rank: number,
  ) => number;
  _nn_get_layer_output_data: (
    model: number,
    layer: number,
    count: number,
    shape: number,
    capacity: number,
    rank: number,
  ) => number;
  _nn_get_layer_input_stats: (
    model: number,
    layer: number,
    min: number,
    max: number,
    mean: number,
    stddev: number,
  ) => number;
  _nn_get_layer_output_stats: (
    model: number,
    layer: number,
    min: number,
    max: number,
    mean: number,
    stddev: number,
  ) => number;
  _nn_save_model: (model: number, path: number) => number;
  _nn_load_model: (path: number) => number;
  _nn_export_parameters: (model: number, out: number, count: number) => number;
  _nn_import_parameters: (model: number, data: number, count: number) => number;
  _nn_reset_parameters: (model: number) => void;
  _nn_create_trainer: (
    model: number,
    optimizer: number,
    loss: number,
    config: number,
  ) => number;
  _nn_free_trainer: (trainer: number) => void;
  _nn_trainer_set_callback: (trainer: number, callback: number, userData: number) => void;
  _nn_train_fit: (
    trainer: number,
    x: number,
    sampleCount: number,
    inputDim: number,
    y: number,
    outputDim: number,
  ) => number | Promise<number>;
  /** In the GPU build these four exports return Promises (they may suspend while the GPU works). */
  _nn_predict: (
    model: number,
    x: number,
    sampleCount: number,
    inputDim: number,
    out: number,
    outputDim: number,
  ) => void | Promise<void>;
  _nn_get_input_shape: (model: number, out: number, capacity: number) => number;
  _nn_gpu_init: () => number | Promise<number>;
  _nn_gpu_set_blocking: (allowed: number) => void;
  _nn_gpu_available: () => number;
  _nn_gpu_enabled: () => number;
  _nn_gpu_set_enabled: (enabled: number) => void;
  _nn_gpu_device_name: () => number;
  _nn_materialize: (model: number) => void | Promise<void>;

  _rl_ppo_create_agent: (...args: number[]) => number;
  _rl_ppo_free_agent: (agent: number) => void;
  _rl_ppo_set_training: (agent: number, training: number) => void;
  _rl_ppo_get_training: (agent: number) => number;
  _rl_ppo_get_state_dim: (agent: number) => number;
  _rl_ppo_get_action_dim: (agent: number) => number;
  _rl_ppo_get_last_error: () => number;
  _rl_ppo_clear_last_error: () => void;
  _rl_ppo_set_update_callback: (agent: number, callback: number, userData: number) => void;
  _rl_ppo_collect_step: (
    agent: number,
    states: number,
    batchSize: number,
    outActions: number,
    outLogProbs: number,
    outValues: number,
  ) => void | Promise<void>;
  _rl_ppo_store_transition: (
    agent: number,
    states: number,
    batchSize: number,
    actions: number,
    logProbs: number,
    rewards: number,
    terminals: number,
    values: number,
  ) => void;
  _rl_ppo_train: (
    agent: number,
    nextValue: number,
    batchSize: number,
    nextTerminal: number,
  ) => void | Promise<void>;

  _rl_create_agent: (states: number, actions: number, learningRate: number, discountFactor: number) => number;
  _rl_create_qtable: (states: number, actions: number) => number;
  _rl_free_qtable: (table: number) => void;
  _rl_get_qtable: (table: number, state: number, action: number) => number;
  _rl_set_qtable: (table: number, state: number, action: number, value: number) => void;
  _rl_get_qtable_states: (table: number) => number;
  _rl_get_qtable_actions: (table: number) => number;
  _rl_qtable_save: (table: number, path: number) => number;
  _rl_qtable_load: (path: number) => number;
  _rl_get_last_error: () => number;
  _rl_clear_last_error: () => void;
  _rl_save_agent: (agent: number, path: number) => number;
  _rl_load_agent: (path: number) => number;
  _rl_free_agent: (agent: number) => void;
  _rl_get_agent_qtable: (agent: number) => number;
  _rl_reset_agent_epsilon: (agent: number) => void;
  _rl_notify_agent_episode_end: (agent: number) => void;
  _rl_choose_agent_action: (agent: number, state: number) => number;
  _rl_update_agent: (
    agent: number,
    state: number,
    action: number,
    reward: number,
    nextState: number,
    done: number,
  ) => void;
  _rl_get_agent_policy: (agent: number) => number;
  _rl_set_agent_policy: (agent: number, policy: number, epsilon: number) => void;
  _rl_set_agent_epsilon_decay: (
    agent: number,
    start: number,
    min: number,
    rate: number,
    type: number,
    perStep: number,
  ) => number;
  _rl_get_agent_epsilon_decay: (agent: number, config: number) => number;
  _rl_update_agent_epsilon_step: (agent: number) => void;
  _rl_update_agent_epsilon_episode: (agent: number) => void;
  _rl_get_agent_epsilon: (agent: number) => number;
  _rl_get_agent_learning_rate: (agent: number) => number;
  _rl_set_agent_learning_rate: (agent: number, rate: number) => void;
  _rl_get_agent_discount_factor: (agent: number) => number;
  _rl_set_agent_discount_factor: (agent: number, gamma: number) => void;
  _rl_set_agent_reward_clip: (agent: number, enabled: number, min: number, max: number) => void;
  _rl_set_agent_reward_normalization: (agent: number, enabled: number, scale: number) => void;
  _rl_set_agent_training: (agent: number, training: number) => void;
  _rl_get_agent_training: (agent: number) => number;
  _rl_get_agent_average_reward: (agent: number) => number;
  _rl_get_agent_last_reward: (agent: number) => number;
  _rl_get_agent_episode_count: (agent: number) => number;
  _rl_get_agent_last_episode_length: (agent: number) => number;
  _rl_get_agent_average_episode_length: (agent: number) => number;
  _rl_get_agent_states: (agent: number) => number;
  _rl_get_agent_actions: (agent: number) => number;
  _rl_export_agent_qtable: (agent: number, out: number, count: number) => number;
  _rl_import_agent_qtable: (agent: number, data: number, count: number) => number;
  _rl_clear_agent_qtable: (agent: number) => void;

  /** Present only if nn.mjs was built with -sEXPORTED_RUNTIME_METHODS=getExceptionMessage */
  getExceptionMessage?: (excPtr: number) => string;
  addFunction?: (fn: (...args: number[]) => void, signature: string) => number;
  removeFunction?: (ptr: number) => void;

  HEAPF32: Float32Array;
  HEAPU32: Uint32Array;
  HEAPU8: Uint8Array;
}

type EmscriptenFactory = (options?: Record<string, unknown>) => Promise<EmscriptenModuleLike>;

/** Where NNW may run its dense and convolutional layers. */
export type GpuMode = "off" | "auto" | "require";

/** Loads the compiled ESM/WASM runtime next to this package; `gpu` picks the WebGPU build. */
export async function loadWasmModule(gpu = false): Promise<EmscriptenModuleLike> {
  const base = gpu ? "nn_gpu_esm" : "nn_esm";
  const moduleUrl = new URL(`../libs/${base}.mjs`, import.meta.url);
  const wasmUrl = new URL(`../libs/${base}.wasm`, import.meta.url);
  const factory = ((await import(/* @vite-ignore */ moduleUrl.href)) as { default: EmscriptenFactory })
    .default;
  return factory({
    locateFile: (name: string) => {
      if (name.endsWith(".wasm")) return wasmUrl.href;
      return name;
    },
  });
}

/**
 * Why the WebGPU build cannot run here, or null when it can. It needs the browser's WebGPU API
 * and JavaScript Promise Integration (to let the module wait for the GPU).
 */
export function gpuUnsupportedReason(): string | null {
  const nav = (globalThis as { navigator?: { gpu?: unknown } }).navigator;
  if (!nav?.gpu) return "this environment has no WebGPU (navigator.gpu)";
  const wasm = WebAssembly as unknown as { promising?: unknown; Suspending?: unknown };
  if (typeof wasm.promising !== "function" || typeof wasm.Suspending !== "function")
    return "this environment has no WebAssembly JavaScript Promise Integration (JSPI)";
  return null;
}

/** Allocates and releases buffers shared with the native API. */
export class WasmMemory {
  constructor(private readonly mod: EmscriptenModuleLike) {}

  /** Allocates a Float32 buffer in wasm memory and copies `values` into it. */
  allocArray(values: number[]): number {
    const bytes = values.length * Float32Array.BYTES_PER_ELEMENT;
    const ptr = this.mod._malloc(bytes);
    new Float32Array(this.mod.HEAPF32.buffer, ptr, values.length).set(values);
    return ptr;
  }

  /** Allocates an unsigned 32-bit buffer (WASM size_t) and copies values. */
  allocSizeArray(values: number[]): number {
    const bytes = values.length * Uint32Array.BYTES_PER_ELEMENT;
    const ptr = this.mod._malloc(bytes);
    new Uint32Array(this.mod.HEAPU32.buffer, ptr, values.length).set(values);
    return ptr;
  }

  /** Allocates an unsigned 32-bit buffer for a small C struct. */
  allocUint32(length: number): number {
    return this.mod._malloc(length * Uint32Array.BYTES_PER_ELEMENT);
  }

  writeUint32(ptr: number, values: number[]): void {
    new Uint32Array(this.mod.HEAPU32.buffer, ptr, values.length).set(values);
  }

  writeFloat32(ptr: number, byteOffset: number, value: number): void {
    new DataView(this.mod.HEAPU8.buffer).setFloat32(ptr + byteOffset, value, true);
  }

  allocCString(value: string): number {
    const encoded = new TextEncoder().encode(value);
    const ptr = this.mod._malloc(encoded.length + 1);
    this.mod.HEAPU8.set(encoded, ptr);
    this.mod.HEAPU8[ptr + encoded.length] = 0;
    return ptr;
  }

  /** Allocates an uninitialized Float32 output buffer of `length` elements. */
  allocOutput(length: number): number {
    return this.mod._malloc(length * Float32Array.BYTES_PER_ELEMENT);
  }

  readArray(ptr: number, length: number): number[] {
    if (ptr === 0) return [];
    return Array.from(new Float32Array(this.mod.HEAPF32.buffer, ptr, length));
  }

  readCString(ptr: number): string {
    if (ptr === 0) return "";
    const heap = this.mod.HEAPU8;
    let end = ptr;
    while (end < heap.length && heap[end] !== 0) end++;
    return new TextDecoder().decode(heap.subarray(ptr, end));
  }

  free(ptr: number): void {
    if (ptr !== 0) this.mod._free(ptr);
  }

  /** Async version of `withArrays` for calls that may wait for the GPU. */
  async withArraysAsync<T>(inputs: number[][], fn: (ptrs: number[]) => Promise<T>): Promise<T> {
    const ptrs = inputs.map((values) => this.allocArray(values));
    try {
      return await fn(ptrs);
    } finally {
      for (const ptr of ptrs) this.free(ptr);
    }
  }

  /** Runs `fn` with a set of temporary input buffers, freeing all of them afterwards, even on error. */
  withArrays<T>(inputs: number[][], fn: (ptrs: number[]) => T): T {
    const ptrs = inputs.map((values) => this.allocArray(values));
    try {
      return fn(ptrs);
    } finally {
      for (const ptr of ptrs) this.free(ptr);
    }
  }
}

/** Bundles the raw module + memory helper together; passed internally to NeuralNetwork/PPOAgent. */
export class WasmBinding {
  readonly memory: WasmMemory;
  /** True for the WebGPU build: predict/train/PPO then only have `...Async` versions. */
  readonly gpuBuild: boolean;
  private gpuQueue: Promise<unknown> = Promise.resolve();

  private constructor(
    readonly raw: EmscriptenModuleLike,
    readonly files: WasmFiles,
    gpuBuild: boolean,
  ) {
    this.memory = new WasmMemory(raw);
    this.gpuBuild = gpuBuild;
  }

  static async create(options: { gpu?: GpuMode } = {}): Promise<WasmBinding> {
    const mode = options.gpu ?? "off";
    if (mode !== "off") {
      const reason = gpuUnsupportedReason();
      if (reason === null) {
        try {
          const raw = await loadWasmModule(true);
          const files = await WasmFiles.create(raw);
          const binding = new WasmBinding(raw, files, true);
          if (await binding.initGpu()) {
            binding.setGpuEnabled(true); // the caller asked for the GPU build
            return binding;
          }
          if (mode === "require") {
            throw new Error("WebGPU is present but no usable adapter was found");
          }
        } catch (error) {
          if (mode === "require") throw new Error(`GPU requested but unavailable: ${error}`);
        }
      } else if (mode === "require") {
        throw new Error(`GPU requested but unavailable: ${reason}`);
      }
      // "auto": fall back to the CPU build, which keeps the synchronous API.
    }
    const raw = await loadWasmModule(false);
    const files = await WasmFiles.create(raw);
    return new WasmBinding(raw, files, false);
  }

  /** Name of the available GPU, or null when there is none (whether or not it is enabled). */
  get gpuDevice(): string | null {
    if (!this.gpuBuild || !this.raw._nn_gpu_available()) return null;
    return this.memory.readCString(this.raw._nn_gpu_device_name()) || null;
  }

  /** True while dense and convolutional layers run on the GPU. */
  get gpuEnabled(): boolean {
    return this.gpuBuild && this.raw._nn_gpu_enabled() !== 0;
  }

  setGpuEnabled(enabled: boolean): void {
    if (this.gpuBuild) this.raw._nn_gpu_set_enabled(enabled ? 1 : 0);
  }

  private async initGpu(): Promise<boolean> {
    return this.runAsync(async () => (await this.raw._nn_gpu_init()) !== 0, true);
  }

  /**
   * Runs a call that may wait for the GPU. Calls on one module are serialized because the module
   * is suspended mid-call while it waits and is not reentrant; the module may only suspend while
   * the blocking flag is on, so it is on just for the duration of `fn`.
   */
  runAsync<T>(fn: () => T | Promise<T>, blocking = this.gpuBuild): Promise<T> {
    const run = async (): Promise<T> => {
      if (this.gpuBuild) this.raw._nn_gpu_set_blocking(blocking ? 1 : 0);
      try {
        return await fn();
      } finally {
        if (this.gpuBuild) this.raw._nn_gpu_set_blocking(0);
      }
    };
    const result = this.gpuQueue.then(run, run);
    this.gpuQueue = result.catch(() => undefined);
    return result;
  }

  /** Guards the synchronous API of operations whose export is asynchronous in the GPU build. */
  assertSync(operation: string): void {
    if (this.gpuBuild)
      throw new Error(`${operation}() is not available on a GPU instance: use ${operation}Async()`);
  }

  /**
   * Runs `fn`, and if the wasm side throws a C++ exception, rethrows it as a
   * regular Error with a readable message instead of the opaque
   * `CppException { excPtr }` emscripten normally surfaces.
   */
  call<T>(fn: () => T): T {
    try {
      return fn();
    } catch (err) {
      throw new Error(this.describeException(err));
    }
  }

  /** A readable message for an error thrown by the module (C++ exceptions included). */
  describeError(err: unknown): string {
    return this.describeException(err);
  }

  private describeException(err: unknown): string {
    const excPtr = (err as { excPtr?: number } | null)?.excPtr;
    if (typeof excPtr === "number") {
      if (typeof this.raw.getExceptionMessage === "function") {
        return `NNW wasm error: ${this.raw.getExceptionMessage(excPtr)}`;
      }
      return (
        `NNW wasm threw a C++ exception (ptr=${excPtr}) but the build doesn't export ` +
        `getExceptionMessage, so the message can't be decoded here. Rebuild nn.mjs with ` +
        `emcc flag -sEXPORTED_RUNTIME_METHODS=getExceptionMessage (and -fexceptions) to get ` +
        `readable error messages.`
      );
    }
    return String(err);
  }
}
