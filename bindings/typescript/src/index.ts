import type { CheckpointSource } from "./core/files.js";
import { WasmBinding, type GpuMode } from "./core/wasm.js";
import { NeuralNetwork, NeuralNetworkTrainer, type TrainerConfig } from "./nn/index.js";
import { PPOAgent } from "./rl/index.js";
import { QLearningAgent, QTable } from "./rl/q-learning.js";
import type { PPOAgentConfig } from "./types/index.js";
import {
  loadCheckpoint,
  resetModels,
  saveCheckpoint,
  type CheckpointModels,
} from "./checkpoint/index.js";

export * from "./types/index.js";
export type { CheckpointSource } from "./core/files.js";
export type { GpuMode } from "./core/wasm.js";
export { NeuralNetwork, NeuralNetworkTrainer, type TrainerConfig, type TrainingUpdate } from "./nn/index.js";
export { PPOAgent } from "./rl/index.js";
export { QLearningAgent, QTable, type QLearningTelemetry } from "./rl/q-learning.js";
export { loadCheckpoint, resetModels, saveCheckpoint, type CheckpointModels } from "./checkpoint/index.js";

/**
 * The main handle for the library. Create models and PPO agents from here.
 *
 * ```ts
 * const nnw = await createNNW();
 * const actor = nnw.createModel(4).addDense(64, "tanh").addDense(2, "linear");
 * const critic = nnw.createModel(4).addDense(64, "tanh").addDense(1, "linear");
 * const agent = nnw.createPPOAgent(actor, critic, { actionSpace: "discrete", numEnvs: 8, rolloutSteps: 128, minibatchSize: 64 });
 * ```
 */
export class NNW {
  private constructor(private readonly wasm: WasmBinding) {}

  /** @internal use `createNNW()` instead */
  static async init(options: NNWOptions = {}): Promise<NNW> {
    const wasm = await WasmBinding.create(options);
    return new NNW(wasm);
  }

  /**
   * The GPU state of this instance: `build` is true for the WebGPU build, `device` names the GPU
   * it found (browsers may only expose the vendor) and `enabled` says whether layers currently
   * run on it. A GPU build can only run `predict`, `train`, `collectStep` and PPO `train` through
   * their `...Async` versions.
   */
  get gpu(): { enabled: boolean; device: string | null; build: boolean } {
    return {
      enabled: this.wasm.gpuEnabled,
      device: this.wasm.gpuDevice,
      build: this.wasm.gpuBuild,
    };
  }

  /** Switches between the GPU and the CPU kernels at runtime (no effect on a CPU build). */
  setGpuEnabled(enabled: boolean): void {
    this.wasm.setGpuEnabled(enabled);
  }

  /** Creates a new empty model with the given input dimension. Add layers with `.addDense(...)`. */
  createModel(inputDim: number | number[]): NeuralNetwork {
    return new NeuralNetwork(this.wasm, inputDim);
  }

  /** Reconstructs a saved model from a file or checkpoint bytes. */
  loadModel(source: CheckpointSource): NeuralNetwork {
    return NeuralNetwork.load(this.wasm, source);
  }

  /** Creates a trainer for supervised learning. */
  createTrainer(model: NeuralNetwork, config: TrainerConfig = {}): NeuralNetworkTrainer {
    return new NeuralNetworkTrainer(this.wasm, model, config);
  }

  /** Creates a PPO agent wired to the given actor/critic models. */
  createPPOAgent(actor: NeuralNetwork, critic: NeuralNetwork, config: PPOAgentConfig): PPOAgent {
    return new PPOAgent(this.wasm, actor, critic, config);
  }

  /** Creates a tabular Q-learning agent. */
  createQLearningAgent(config: import("./types/index.js").QLearningAgentConfig): QLearningAgent {
    return new QLearningAgent(this.wasm, config);
  }

  /** Restores a Q-learning agent, including its policy and exploration settings. */
  loadQLearningAgent(source: CheckpointSource): QLearningAgent {
    return QLearningAgent.load(this.wasm, source);
  }

  /** Creates an independent tabular Q-table. */
  createQTable(states: number, actions: number): QTable {
    return QTable.create(this.wasm, states, actions);
  }

  /** Loads an independent Q-table from the host/WASM filesystem. */
  loadQTable(source: CheckpointSource): QTable {
    return QTable.load(this.wasm, source);
  }

  /** Serializes a named collection of models into a versioned binary checkpoint. */
  saveCheckpoint(models: CheckpointModels): ArrayBuffer {
    return saveCheckpoint(models);
  }

  /** Loads a checkpoint into already constructed compatible models. */
  loadCheckpoint(buffer: ArrayBuffer, models: CheckpointModels): void {
    loadCheckpoint(buffer, models);
  }

  /** Reinitializes a collection of models from scratch. */
  resetModels(models: CheckpointModels): void {
    resetModels(models);
  }
}

/** Options for `createNNW`. */
export interface NNWOptions {
  /**
   * `"off"` (the default): the CPU build, with the synchronous API. `"auto"`: the WebGPU build
   * when the browser supports it, otherwise the CPU build. `"require"`: fail if the GPU is
   * unavailable. The WebGPU build needs WebGPU and JSPI, and its heavy operations are async-only.
   */
  gpu?: GpuMode;
}

/** Loads the wasm module and returns a ready-to-use `NNW` instance. */
export async function createNNW(options: NNWOptions = {}): Promise<NNW> {
  return NNW.init(options);
}
