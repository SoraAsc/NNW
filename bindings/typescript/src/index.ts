import type { CheckpointSource } from "./core/files.js";
import { WasmBinding } from "./core/wasm.js";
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
  static async init(): Promise<NNW> {
    const wasm = await WasmBinding.create();
    return new NNW(wasm);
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

/** Loads the wasm module and returns a ready-to-use `NNW` instance. */
export async function createNNW(): Promise<NNW> {
  return NNW.init();
}
