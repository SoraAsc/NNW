import type { CheckpointSource } from "../core/files.js";
import type { WasmBinding } from "../core/wasm.js";
import type { QLearningAgentConfig } from "../types/index.js";

const MAGIC = 0x3154514e; // bytes "NQT1"
const VERSION = 2;
const V1_HEADER_BYTES = 16;
const HEADER_BYTES = 20;
const VERSION_3 = 3;
const V3_HEADER_BYTES = 80;

export type QLearningPolicy = "greedy" | "epsilonGreedy";

export interface QLearningTelemetry {
  episodeCount: number;
  lastReward: number;
  averageReward: number;
  lastEpisodeLength: number;
  averageEpisodeLength: number;
}

/** An independently owned tabular Q-value matrix. */
export class QTable {
  private handle: number;
  private disposed = false;

  private constructor(private readonly wasm: WasmBinding, handle: number) {
    this.handle = handle;
  }

  static create(wasm: WasmBinding, states: number, actions: number): QTable {
    QTable.assertPositiveInteger(states, "states");
    QTable.assertPositiveInteger(actions, "actions");
    wasm.raw._rl_clear_last_error();
    const handle = wasm.raw._rl_create_qtable(states, actions);
    if (!handle) throw QTable.nativeError(wasm, "Could not create Q-table");
    return new QTable(wasm, handle);
  }

  static load(wasm: WasmBinding, source: CheckpointSource): QTable {
    return wasm.files.load(source, (path) => {
      const pathPtr = wasm.memory.allocCString(path);
      try {
        const handle = wasm.raw._rl_qtable_load(pathPtr);
        if (!handle) throw QTable.nativeError(wasm, "Could not load Q-table");
        return new QTable(wasm, handle);
      } finally {
        wasm.memory.free(pathPtr);
      }
    });
  }

  get states(): number {
    this.assertAlive();
    return this.wasm.raw._rl_get_qtable_states(this.handle);
  }

  get actions(): number {
    this.assertAlive();
    return this.wasm.raw._rl_get_qtable_actions(this.handle);
  }

  get(state: number, action: number): number {
    this.assertIndex(state, action);
    this.wasm.raw._rl_clear_last_error();
    const value = this.wasm.raw._rl_get_qtable(this.handle, state, action);
    this.throwIfNativeError("Could not read Q-table");
    return value;
  }

  set(state: number, action: number, value: number): void {
    this.assertIndex(state, action);
    if (!Number.isFinite(value)) throw new Error("value must be finite");
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_set_qtable(this.handle, state, action, value);
    this.throwIfNativeError("Could not update Q-table");
  }

  save(path: string): void {
    this.assertAlive();
    this.wasm.files.save(path, (nativePath) => this.saveNative(nativePath));
  }

  serialize(): Uint8Array {
    this.assertAlive();
    return this.wasm.files.serialize((path) => this.saveNative(path));
  }

  private saveNative(path: string): void {
    const pathPtr = this.wasm.memory.allocCString(path);
    try {
      if (!this.wasm.raw._rl_qtable_save(this.handle, pathPtr)) {
        throw QTable.nativeError(this.wasm, "Could not save Q-table");
      }
    } finally {
      this.wasm.memory.free(pathPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.wasm.raw._rl_free_qtable(this.handle);
    this.disposed = true;
  }

  private assertIndex(state: number, action: number): void {
    this.assertAlive();
    if (!Number.isInteger(state) || state < 0 || state >= this.states)
      throw new Error(`Invalid state: ${state}`);
    if (!Number.isInteger(action) || action < 0 || action >= this.actions)
      throw new Error(`Invalid action: ${action}`);
  }

  private assertAlive(): void {
    if (this.disposed) throw new Error("QTable used after dispose()");
  }

  private throwIfNativeError(operation: string): void {
    if (this.wasm.memory.readCString(this.wasm.raw._rl_get_last_error()))
      throw QTable.nativeError(this.wasm, operation);
  }

  private static nativeError(wasm: WasmBinding, operation: string): Error {
    const message = wasm.memory.readCString(wasm.raw._rl_get_last_error());
    wasm.raw._rl_clear_last_error();
    return new Error(`${operation}: ${message || "unknown native error"}`);
  }

  private static assertPositiveInteger(value: number, name: string): void {
    if (!Number.isInteger(value) || value <= 0)
      throw new Error(`${name} must be a positive integer`);
  }
}

/** Tabular Q-learning agent backed by the native/WASM NNW implementation. */
export class QLearningAgent {
  private handle: number;
  private disposed = false;
  readonly states: number;
  readonly actions: number;
  private decayPerStep = true;
  private epsilonStart = 0.1;
  private epsilonMin = 0;
  private epsilonDecay = 0;
  private epsilonDecayType: 0 | 1 = 0;

  constructor(private readonly wasm: WasmBinding, config: QLearningAgentConfig, ownedHandle = 0) {
    if (!Number.isInteger(config.states) || config.states <= 0) throw new Error("states must be a positive integer");
    if (!Number.isInteger(config.actions) || config.actions <= 0) throw new Error("actions must be a positive integer");
    const learningRate = config.learningRate ?? 0.1;
    const discountFactor = config.discountFactor ?? 0.99;
    if (!Number.isFinite(learningRate) || learningRate <= 0) throw new Error("learningRate must be positive");
    if (!Number.isFinite(discountFactor) || discountFactor < 0 || discountFactor > 1)
      throw new Error("discountFactor must be between zero and one");
    this.states = config.states;
    this.actions = config.actions;
    this.decayPerStep = (config.epsilonDecayInterval ?? "step") === "step";
    this.handle = ownedHandle || wasm.raw._rl_create_agent(
      config.states,
      config.actions,
      learningRate,
      discountFactor,
    );
    if (!this.handle) throw this.nativeError("Failed to create Q-learning agent");

    try {
      if (ownedHandle) {
        this.restoreSettings();
        return;
      }
      this.epsilonStart = config.epsilonStart ?? 0.1;
      this.epsilonMin = config.epsilonMin ?? 0;
      this.epsilonDecay = config.epsilonDecay ?? 0;
      if (config.epsilonDecayType !== undefined && config.epsilonDecayType !== "linear" &&
          config.epsilonDecayType !== "exponential") throw new Error("Unknown epsilonDecayType");
      this.epsilonDecayType = config.epsilonDecayType === "exponential" ? 1 : 0;
      this.setPolicy(config.policy ?? "epsilonGreedy", this.epsilonStart);
      this.configureExploration(this.epsilonStart);
      if (config.rewardClip) this.setRewardClip(config.rewardClip.minimum, config.rewardClip.maximum);
      if (config.rewardNormalizationScale !== undefined)
        this.setRewardNormalization(config.rewardNormalizationScale);
    } catch (error) {
      wasm.raw._rl_free_agent(this.handle);
      this.handle = 0;
      throw error;
    }
  }

  chooseAction(state: number): number {
    this.assertState(state);
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    const action = this.wasm.raw._rl_choose_agent_action(this.handle, state);
    this.checkNativeError("Could not choose action");
    return action;
  }

  update(state: number, action: number, reward: number, nextState: number, done = false): void {
    this.assertAlive();
    this.assertState(state);
    this.assertState(nextState);
    if (!Number.isInteger(action) || action < 0 || action >= this.actions) throw new Error(`Invalid action: ${action}`);
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_update_agent(this.handle, state, action, reward, nextState, done ? 1 : 0);
    this.checkNativeError("Could not update Q-learning agent");
    if (this.training) {
      if (this.decayPerStep) this.wasm.raw._rl_update_agent_epsilon_step(this.handle);
      else if (done) this.wasm.raw._rl_update_agent_epsilon_episode(this.handle);
    }
  }

  /** Finalizes an episode when it ended outside a normal terminal transition. */
  notifyEpisodeEnd(): void {
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_notify_agent_episode_end(this.handle);
    this.checkNativeError("Could not finalize episode");
  }

  get epsilon(): number {
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    const value = this.wasm.raw._rl_get_agent_epsilon(this.handle);
    this.checkNativeError("Could not read epsilon");
    return value;
  }

  get learningRate(): number {
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    const value = this.wasm.raw._rl_get_agent_learning_rate(this.handle);
    this.checkNativeError("Could not read learning rate");
    return value;
  }

  set learningRate(value: number) {
    this.assertAlive();
    if (!Number.isFinite(value) || value <= 0) throw new Error("learningRate must be positive");
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_set_agent_learning_rate(this.handle, value);
    this.checkNativeError("Could not set learning rate");
  }

  get discountFactor(): number {
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    const value = this.wasm.raw._rl_get_agent_discount_factor(this.handle);
    this.checkNativeError("Could not read discount factor");
    return value;
  }

  set discountFactor(value: number) {
    this.assertAlive();
    if (!Number.isFinite(value) || value < 0 || value > 1)
      throw new Error("discountFactor must be between zero and one");
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_set_agent_discount_factor(this.handle, value);
    this.checkNativeError("Could not set discount factor");
  }

  get telemetry(): QLearningTelemetry {
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    const agent = this.handle;
    const result = {
      episodeCount: this.wasm.raw._rl_get_agent_episode_count(agent),
      lastReward: this.wasm.raw._rl_get_agent_last_reward(agent),
      averageReward: this.wasm.raw._rl_get_agent_average_reward(agent),
      lastEpisodeLength: this.wasm.raw._rl_get_agent_last_episode_length(agent),
      averageEpisodeLength: this.wasm.raw._rl_get_agent_average_episode_length(agent),
    };
    this.checkNativeError("Could not read Q-learning telemetry");
    return result;
  }

  get training(): boolean {
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    const enabled = this.wasm.raw._rl_get_agent_training(this.handle) !== 0;
    this.checkNativeError("Could not read training mode");
    return enabled;
  }

  set training(value: boolean) {
    this.assertAlive();
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_set_agent_training(this.handle, value ? 1 : 0);
    this.checkNativeError("Could not set training mode");
  }

  get policy(): QLearningPolicy {
    this.assertAlive();
    const policy = this.wasm.raw._rl_get_agent_policy(this.handle);
    this.checkNativeError("Could not read agent policy");
    return policy === 0 ? "greedy" : "epsilonGreedy";
  }

  setPolicy(policy: QLearningPolicy, epsilon = this.epsilon): void {
    this.assertAlive();
    if (policy !== "greedy" && policy !== "epsilonGreedy") throw new Error(`Unknown policy: ${policy}`);
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_set_agent_policy(this.handle, policy === "greedy" ? 0 : 1, epsilon);
    this.checkNativeError("Could not set agent policy");
  }

  setEpsilonDecay(start: number, minimum: number, rate: number,
                  type: "linear" | "exponential" = "exponential",
                  interval: "step" | "episode" = "step"): void {
    this.assertAlive();
    if (type !== "linear" && type !== "exponential") throw new Error(`Unknown epsilon decay type: ${type}`);
    if (![start, minimum, rate].every(Number.isFinite) || start < 0 || start > 1 ||
        minimum < 0 || minimum > start || rate < 0)
      throw new Error("Invalid epsilon decay configuration");
    this.epsilonStart = start;
    this.epsilonMin = minimum;
    this.epsilonDecay = rate;
    this.epsilonDecayType = type === "linear" ? 0 : 1;
    this.decayPerStep = interval === "step";
    this.wasm.raw._rl_clear_last_error();
    const ok = this.wasm.raw._rl_set_agent_epsilon_decay(this.handle, start, minimum,
      rate, this.epsilonDecayType, this.decayPerStep ? 1 : 0);
    if (!ok) throw this.nativeError("Could not configure epsilon decay");
    this.setPolicy(this.policy, start);
  }

  setRewardClip(minimum: number, maximum: number): void {
    this.assertAlive();
    if (!Number.isFinite(minimum) || !Number.isFinite(maximum) || minimum > maximum)
      throw new Error("Invalid reward clipping range");
    this.wasm.raw._rl_set_agent_reward_clip(this.handle, 1, minimum, maximum);
    this.checkNativeError("Could not configure reward clipping");
  }

  disableRewardClip(): void {
    this.assertAlive();
    this.wasm.raw._rl_set_agent_reward_clip(this.handle, 0, 0, 0);
    this.checkNativeError("Could not disable reward clipping");
  }

  setRewardNormalization(scale: number): void {
    this.assertAlive();
    if (!Number.isFinite(scale) || scale <= 0) throw new Error("scale must be positive");
    this.wasm.raw._rl_set_agent_reward_normalization(this.handle, 1, scale);
    this.checkNativeError("Could not configure reward normalization");
  }

  disableRewardNormalization(): void {
    this.assertAlive();
    this.wasm.raw._rl_set_agent_reward_normalization(this.handle, 0, 1);
    this.checkNativeError("Could not disable reward normalization");
  }

  exportQTable(): Float32Array {
    this.assertAlive();
    const count = this.states * this.actions;
    const ptr = this.wasm.memory.allocOutput(count);
    try {
      if (!this.wasm.raw._rl_export_agent_qtable(this.handle, ptr, count)) throw new Error("Failed to export Q-table");
      return new Float32Array(this.wasm.memory.readArray(ptr, count));
    } finally {
      this.wasm.memory.free(ptr);
    }
  }

  importQTable(values: Float32Array | number[]): void {
    this.assertAlive();
    const data = Array.from(values);
    const expected = this.states * this.actions;
    if (data.length !== expected) throw new Error(`Q-table size mismatch: expected ${expected}, got ${data.length}`);
    this.wasm.memory.withArrays([data], ([ptr]) => {
      if (!this.wasm.raw._rl_import_agent_qtable(this.handle, ptr, data.length)) throw new Error("Failed to import Q-table");
    });
  }

  /** Saves the same agent format used by the native bindings. */
  save(path: string): void {
    this.assertAlive();
    this.wasm.files.save(path, (nativePath) => this.saveNative(nativePath));
  }

  serialize(): Uint8Array {
    this.assertAlive();
    return this.wasm.files.serialize((path) => this.saveNative(path));
  }

  saveCheckpoint(): ArrayBuffer {
    const bytes = this.serialize();
    return bytes.slice().buffer as ArrayBuffer;
  }

  static load(wasm: WasmBinding, source: CheckpointSource): QLearningAgent {
    return wasm.files.load(source, (path) => {
      const pathPtr = wasm.memory.allocCString(path);
      let handle: number;
      try {
        handle = wasm.raw._rl_load_agent(pathPtr);
      } finally {
        wasm.memory.free(pathPtr);
      }
      if (!handle) {
        const message = wasm.memory.readCString(wasm.raw._rl_get_last_error());
        wasm.raw._rl_clear_last_error();
        throw new Error(`Could not load Q-learning agent: ${message}`);
      }
      return new QLearningAgent(wasm, {
        states: wasm.raw._rl_get_agent_states(handle),
        actions: wasm.raw._rl_get_agent_actions(handle),
      }, handle);
    });
  }

  private saveNative(path: string): void {
    const pathPtr = this.wasm.memory.allocCString(path);
    try {
      if (!this.wasm.raw._rl_save_agent(this.handle, pathPtr)) {
        throw this.nativeError("Could not save Q-learning agent");
      }
    } finally {
      this.wasm.memory.free(pathPtr);
    }
  }

  private restoreSettings(): void {
    const configPtr = this.wasm.memory.allocOutput(8);
    try {
      if (!this.wasm.raw._rl_get_agent_epsilon_decay(this.handle, configPtr)) {
        throw this.nativeError("Could not read exploration settings");
      }
      const config = new DataView(this.wasm.raw.HEAPU8.buffer, configPtr, 32);
      this.epsilonStart = config.getFloat64(0, true);
      this.epsilonMin = config.getFloat64(8, true);
      this.epsilonDecay = config.getFloat64(16, true);
      this.epsilonDecayType = config.getInt32(24, true) === 0 ? 0 : 1;
      this.decayPerStep = config.getInt32(28, true) !== 0;
    } finally {
      this.wasm.memory.free(configPtr);
    }
  }

  loadCheckpoint(buffer: ArrayBuffer): void {
    this.assertAlive();
    const signature = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(9, buffer.byteLength)));
    if (signature === "RLAGENTV1") {
      const restored = QLearningAgent.load(this.wasm, buffer);
      if (restored.states !== this.states || restored.actions !== this.actions) {
        restored.dispose();
        throw new Error("Q-table checkpoint dimensions do not match the agent");
      }
      const previous = this.handle;
      this.handle = restored.handle;
      restored.disposed = true;
      this.wasm.raw._rl_free_agent(previous);
      this.restoreSettings();
      return;
    }
    this.loadLegacyCheckpoint(buffer);
  }

  private loadLegacyCheckpoint(buffer: ArrayBuffer): void {
    if (buffer.byteLength < V1_HEADER_BYTES) throw new Error("Q-table checkpoint is truncated");
    const view = new DataView(buffer);
    if (view.getUint32(0, true) !== MAGIC) throw new Error("File is not an NNW Q-table checkpoint");
    const version = view.getUint32(4, true);
    if (version !== 1 && version !== VERSION && version !== VERSION_3) throw new Error(`Unsupported Q-table checkpoint version: ${version}`);
    const states = view.getUint32(8, true), actions = view.getUint32(12, true);
    if (states !== this.states || actions !== this.actions)
      throw new Error(`Q-table dimensions mismatch: checkpoint ${states}x${actions}, agent ${this.states}x${this.actions}`);
    const headerBytes = version === 1 ? V1_HEADER_BYTES : version === VERSION ? HEADER_BYTES : V3_HEADER_BYTES;
    const expectedBytes = headerBytes + states * actions * Float32Array.BYTES_PER_ELEMENT;
    if (buffer.byteLength !== expectedBytes) throw new Error("Q-table checkpoint has an invalid size");
    this.importQTable(new Float32Array(buffer, headerBytes));
    // V1 stored only the table. Resume old checkpoints with conservative
    // exploration instead of epsilon=1, which makes a loaded policy look lost.
    if (version === VERSION_3) {
      this.learningRate = view.getFloat32(20, true);
      this.discountFactor = view.getFloat32(24, true);
      this.epsilonStart = view.getFloat32(28, true);
      this.epsilonMin = view.getFloat32(32, true);
      this.epsilonDecay = view.getFloat32(36, true);
      this.epsilonDecayType = view.getUint32(40, true) === 0 ? 0 : 1;
      this.decayPerStep = view.getUint32(44, true) !== 0;
      this.setPolicy(view.getUint32(48, true) === 0 ? "greedy" : "epsilonGreedy");
      this.training = view.getUint32(52, true) !== 0;
      const restoredEpsilon = view.getFloat32(16, true);
      this.configureExploration(restoredEpsilon, view.getFloat32(32, true),
        view.getFloat32(36, true), view.getUint32(40, true) === 0 ? 0 : 1,
        view.getUint32(44, true) !== 0, restoredEpsilon);
      if (view.getUint32(56, true)) this.setRewardClip(view.getFloat32(60, true), view.getFloat32(64, true));
      else this.disableRewardClip();
      if (view.getUint32(68, true)) this.setRewardNormalization(view.getFloat32(72, true));
      else this.disableRewardNormalization();
    } else {
      const restoredEpsilon = version === 1 ? this.epsilonMin : view.getFloat32(16, true);
      this.configureExploration(restoredEpsilon);
    }
  }

  reset(): void {
    this.assertAlive();
    this.wasm.raw._rl_clear_agent_qtable(this.handle);
    this.checkNativeError("Could not clear Q-table");
    this.wasm.raw._rl_reset_agent_epsilon(this.handle);
    this.checkNativeError("Could not reset epsilon");
    this.configureExploration(this.epsilonStart);
  }

  dispose(): void {
    if (this.disposed) return;
    this.wasm.raw._rl_free_agent(this.handle);
    this.disposed = true;
  }

  private assertState(state: number): void {
    if (!Number.isInteger(state) || state < 0 || state >= this.states) throw new Error(`Invalid state: ${state}`);
  }

  private configureExploration(start: number, minimum = Math.min(this.epsilonMin, start),
    rate = this.epsilonDecay, decayType: 0 | 1 = this.epsilonDecayType,
    perStep = this.decayPerStep, epsilon = start): void {
    if (!Number.isFinite(start) || start < 0 || start > 1) throw new Error(`Invalid epsilon: ${start}`);
    this.wasm.raw._rl_clear_last_error();
    this.wasm.raw._rl_set_agent_policy(this.handle, this.policy === "greedy" ? 0 : 1, epsilon);
    this.checkNativeError("Could not configure exploration policy");
    if (!this.wasm.raw._rl_set_agent_epsilon_decay(
      this.handle,
      start,
      minimum,
      rate,
      decayType,
      perStep ? 1 : 0,
    )) throw this.nativeError("Invalid epsilon decay configuration");
  }

  private assertAlive(): void {
    if (this.disposed) throw new Error("QLearningAgent used after dispose()");
  }

  private nativeError(prefix: string): Error {
    const message = this.wasm.memory.readCString(this.wasm.raw._rl_get_last_error());
    this.wasm.raw._rl_clear_last_error();
    return new Error(`${prefix}: ${message || "unknown native error"}`);
  }

  private checkNativeError(prefix: string): void {
    if (this.wasm.memory.readCString(this.wasm.raw._rl_get_last_error()))
      throw this.nativeError(prefix);
  }
}
