import type { CheckpointSource } from "../core/files.js";
import type { WasmBinding } from "../core/wasm.js";
import { type ActivationLike, resolveActivation } from "../types/index.js";

export type TrainerOptimizer = "sgd" | "adamw";
export type TrainerLoss = "mse" | "binaryCrossEntropy";

export interface TrainerConfig {
  optimizer?: TrainerOptimizer;
  batchSize?: number;
  shuffle?: boolean;
  learningRate?: number;
  loss?: TrainerLoss;
}

export interface TrainingUpdate {
  loss: number;
  epoch: number;
  step: number;
  state: ModelState;
}

export interface TensorStats { count: number; min: number; max: number; mean: number; stddev: number }
export interface TensorState { data: Float32Array; shape: number[] }
export interface ParameterState {
  name: string;
  gradientName: string;
  data: Float32Array;
  gradient: Float32Array | null;
  shape: number[];
  stats: TensorStats | null;
  gradientStats: TensorStats | null;
}
export interface LayerState {
  name: string;
  description: string;
  parameters: ParameterState[];
  input: TensorState | null;
  output: TensorState | null;
  inputStats: TensorStats | null;
  outputStats: TensorStats | null;
}
export interface ModelState { layers: LayerState[]; totalParameters: number }

/**
 * A feed-forward network living in wasm memory.
 *
 * Build it with a fluent API:
 *
 * ```ts
 * const actor = nnw.createModel(4)
 *   .addDense(64, "tanh")
 *   .addDense(64, "tanh")
 *   .addDense(2, "linear");
 * ```
 *
 * Call `.dispose()` when you're done with it. Agents that reference a model
 * do not take ownership of it.
 */
export class NeuralNetwork {
  private handle: number;
  private disposed = false;

  /** @internal use `createModel` on the NNW instance instead of calling this directly */
  constructor(private readonly wasm: WasmBinding, inputDimOrHandle: number | number[], takeOwnership = false) {
    if (takeOwnership) {
      if (typeof inputDimOrHandle !== "number" || !inputDimOrHandle) throw new Error("A valid native model handle is required");
      this.handle = inputDimOrHandle;
      return;
    }
    const shape = typeof inputDimOrHandle === "number" ? [inputDimOrHandle] : inputDimOrHandle;
    if (![1, 3].includes(shape.length) || shape.some(v => !Number.isSafeInteger(v) || v <= 0))
      throw new Error("Input shape must contain one or three positive integers");
    const ptr = wasm.memory.allocSizeArray(shape);
    try {
      this.handle = wasm.raw._nn_create_model_with_shape(ptr, shape.length);
    } finally {
      wasm.raw._free(ptr);
    }
    if (!this.handle) throw this.nativeError("Could not create model");
  }

  /** Appends a dense layer. Returns `this` so calls can be chained. */
  addDense(units: number, activation: ActivationLike = "linear"): this {
    this.assertAlive();
    if (!Number.isInteger(units) || units <= 0)
      throw new Error(`Dense layer units must be a positive integer, got ${units}`);
    this.wasm.raw._nn_add_dense(this.handle, units, resolveActivation(activation));
    this.throwIfNativeError("Could not add dense layer");
    return this;
  }

  /** Spatial input uses channel, height, width order; data remains flattened. */
  addConv2D(filters: number, kernelHeight: number, kernelWidth = kernelHeight,
            options: { strideHeight?: number; strideWidth?: number;
                       paddingHeight?: number; paddingWidth?: number } = {},
            activation: ActivationLike = "linear"): this {
    this.assertAlive();
    const { strideHeight = 1, strideWidth = 1, paddingHeight = 0, paddingWidth = 0 } = options;
    if ([filters, kernelHeight, kernelWidth, strideHeight, strideWidth].some(v => !Number.isSafeInteger(v) || v <= 0) ||
        [paddingHeight, paddingWidth].some(v => !Number.isSafeInteger(v) || v < 0))
      throw new Error("Invalid convolution dimensions");
    this.wasm.raw._nn_add_conv2d(this.handle, filters, kernelHeight, kernelWidth,
      strideHeight, strideWidth, paddingHeight, paddingWidth, resolveActivation(activation));
    this.throwIfNativeError("Could not add Conv2D layer");
    return this;
  }

  addMaxPool2D(kernelHeight = 2, kernelWidth = kernelHeight,
               strideHeight = kernelHeight, strideWidth = kernelWidth): this {
    this.assertAlive();
    if ([kernelHeight, kernelWidth, strideHeight, strideWidth].some(v => !Number.isSafeInteger(v) || v <= 0))
      throw new Error("Pooling dimensions must be positive integers");
    this.wasm.raw._nn_add_max_pool2d(this.handle, kernelHeight, kernelWidth, strideHeight, strideWidth);
    this.throwIfNativeError("Could not add MaxPool2D layer");
    return this;
  }

  addFlatten(): this {
    this.assertAlive();
    this.wasm.raw._nn_add_flatten(this.handle);
    this.throwIfNativeError("Could not add Flatten layer");
    return this;
  }

  addLayerNorm(epsilon = 1e-5): this {
    this.assertAlive();
    this.wasm.raw._nn_add_layer_norm(this.handle, epsilon);
    this.throwIfNativeError("Could not add LayerNorm layer");
    return this;
  }

  addDropout(rate = 0.5): this {
    this.assertAlive();
    this.wasm.raw._nn_add_dropout(this.handle, rate);
    this.throwIfNativeError("Could not add Dropout layer");
    return this;
  }

  get inputDim(): number {
    this.assertAlive();
    return this.wasm.raw._nn_get_input_dim(this.handle);
  }

  get outputDim(): number {
    this.assertAlive();
    return this.wasm.raw._nn_get_output_dim(this.handle);
  }

  /** Returns a portable copy of all trainable parameters in model order. */
  exportParameters(): Float32Array {
    this.assertAlive();
    const count = this.wasm.raw._nn_get_parameter_count(this.handle);
    const ptr = this.wasm.memory.allocOutput(count);
    try {
      if (!this.wasm.raw._nn_export_parameters(this.handle, ptr, count))
        throw new Error("Failed to export neural-network parameters");
      return new Float32Array(this.wasm.memory.readArray(ptr, count));
    } finally {
      this.wasm.memory.free(ptr);
    }
  }

  /** Replaces model parameters. The target architecture must match. */
  importParameters(parameters: Float32Array | number[]): void {
    this.assertAlive();
    const values = Array.from(parameters);
    const expected = this.wasm.raw._nn_get_parameter_count(this.handle);
    if (values.length !== expected)
      throw new Error(`Parameter count mismatch: expected ${expected}, got ${values.length}`);
    this.wasm.memory.withArrays([values], ([ptr]) => {
      if (!this.wasm.raw._nn_import_parameters(this.handle, ptr, values.length))
        throw new Error("Failed to import neural-network parameters");
    });
  }

  /** Reinitializes all trainable parameters using each layer's initializer. */
  resetParameters(): void {
    this.assertAlive();
    this.wasm.raw._nn_reset_parameters(this.handle);
    this.throwIfNativeError("Could not reset model parameters");
  }

  /** Copies architecture, weights, gradients and the latest layer activations. */
  inspect(): ModelState {
    this.assertAlive();
    const raw = this.wasm.raw;
    const layers: LayerState[] = [];
    let totalParameters = 0;
    for (let layer = 0; layer < raw._nn_get_layer_count(this.handle); ++layer) {
      const parameters: ParameterState[] = [];
      const parameterCount = raw._nn_get_layer_tensor_count(this.handle, layer);
      for (let parameter = 0; parameter < parameterCount; ++parameter) {
        const item = this.readTensor((count, shape, capacity, rank) =>
          raw._nn_get_layer_parameter_data(this.handle, layer, parameter, count, shape, capacity, rank));
        const gradient = this.readTensor((count, shape, capacity, rank) =>
          raw._nn_get_layer_gradient_data(this.handle, layer, parameter, count, shape, capacity, rank));
        const data = item?.data ?? new Float32Array();
        const parameterState: ParameterState = {
          name: this.readName((out, capacity) =>
            raw._nn_get_layer_parameter_name(this.handle, layer, parameter, out, capacity)),
          gradientName: this.readName((out, capacity) =>
            raw._nn_get_layer_gradient_name(this.handle, layer, parameter, out, capacity)),
          data,
          gradient: gradient?.data ?? null,
          shape: item?.shape ?? [],
          stats: this.readStats(
            (min, max, mean, stddev) => raw._nn_get_layer_parameter_stats(
              this.handle, layer, parameter, min, max, mean, stddev),
            data.length,
          ),
          gradientStats: gradient ? this.readStats(
            (min, max, mean, stddev) => raw._nn_get_layer_gradient_stats(
              this.handle, layer, parameter, min, max, mean, stddev),
            gradient.data.length,
          ) : null,
        };
        totalParameters += data.length;
        parameters.push(parameterState);
      }
      const input = this.readTensor((count, shape, capacity, rank) =>
        raw._nn_get_layer_input_data(this.handle, layer, count, shape, capacity, rank));
      const output = this.readTensor((count, shape, capacity, rank) =>
        raw._nn_get_layer_output_data(this.handle, layer, count, shape, capacity, rank));
      layers.push({
        name: this.readName((out, capacity) => raw._nn_get_layer_name(this.handle, layer, out, capacity)),
        description: this.readName((out, capacity) => raw._nn_get_layer_description(this.handle, layer, out, capacity)),
        parameters,
        input,
        output,
        inputStats: input ? this.readStats(
          (min, max, mean, stddev) =>
            raw._nn_get_layer_input_stats(this.handle, layer, min, max, mean, stddev),
          input.data.length,
        ) : null,
        outputStats: output ? this.readStats(
          (min, max, mean, stddev) =>
            raw._nn_get_layer_output_stats(this.handle, layer, min, max, mean, stddev),
          output.data.length,
        ) : null,
      });
    }
    return { layers, totalParameters };
  }

  /** Saves architecture and parameters in the shared NNW model format. */
  save(path: string): void {
    this.assertAlive();
    this.wasm.files.save(path, (nativePath) => this.saveNative(nativePath));
  }

  /** Returns a model file that can be loaded by any NNW binding. */
  serialize(): Uint8Array {
    this.assertAlive();
    return this.wasm.files.serialize((path) => this.saveNative(path));
  }

  private saveNative(path: string): void {
    const pathPtr = this.wasm.memory.allocCString(path);
    try {
      if (!this.wasm.raw._nn_save_model(this.handle, pathPtr)) {
        throw this.nativeError("Could not save model");
      }
    } finally {
      this.wasm.memory.free(pathPtr);
    }
  }

  /** @internal Use nnw.loadModel(source). */
  static load(wasm: WasmBinding, source: CheckpointSource): NeuralNetwork {
    return wasm.files.load(source, (path) => {
      const pathPtr = wasm.memory.allocCString(path);
      try {
        const handle = wasm.raw._nn_load_model(pathPtr);
        if (!handle) {
          const message = wasm.memory.readCString(wasm.raw._nn_get_last_error());
          wasm.raw._nn_clear_last_error();
          throw new Error(`Could not load model: ${message}`);
        }
        return new NeuralNetwork(wasm, handle, true);
      } finally {
        wasm.memory.free(pathPtr);
      }
    });
  }

  /** @internal */
  static fromHandle(wasm: WasmBinding, handle: number): NeuralNetwork {
    return new NeuralNetwork(wasm, handle, true);
  }

  /** Runs batched inference and returns a flat sample-major output array. */
  predict(inputs: number[] | Float32Array): Float32Array {
    this.wasm.assertSync("predict");
    const request = this.preparePredict(inputs);
    if (!request) return new Float32Array();
    const { values, sampleCount, outputLength } = request;
    const out = this.wasm.memory.allocOutput(outputLength);
    try {
      this.wasm.memory.withArrays([values], ([input]) =>
        this.wasm.call(() =>
          this.wasm.raw._nn_predict(
            this.handle, input, sampleCount, this.inputDim, out, this.outputDim,
          ),
        ),
      );
      return new Float32Array(this.wasm.memory.readArray(out, outputLength));
    } finally {
      this.wasm.memory.free(out);
    }
  }

  /**
   * Like `predict`, but lets the model run on the GPU when this NNW instance has one
   * (`createNNW({ gpu: "auto" })`). On a CPU instance it behaves exactly like `predict`.
   */
  async predictAsync(inputs: number[] | Float32Array): Promise<Float32Array> {
    const request = this.preparePredict(inputs);
    if (!request) return new Float32Array();
    const { values, sampleCount, outputLength } = request;
    const out = this.wasm.memory.allocOutput(outputLength);
    try {
      await this.wasm.runAsync(() =>
        this.wasm.memory.withArraysAsync([values], async ([input]) => {
          try {
            await this.wasm.raw._nn_predict(
              this.handle, input, sampleCount, this.inputDim, out, this.outputDim,
            );
          } catch (error) {
            throw new Error(this.wasm.describeError(error));
          }
        }),
      );
      return new Float32Array(this.wasm.memory.readArray(out, outputLength));
    } finally {
      this.wasm.memory.free(out);
    }
  }

  /**
   * Brings activations kept on the GPU back to the host so `inspect()` sees them. Only needed on
   * a GPU instance after `predictAsync`/`trainAsync`; a no-op on the CPU.
   */
  async syncHost(): Promise<void> {
    this.assertAlive();
    await this.wasm.runAsync(async () => {
      await this.wasm.raw._nn_materialize(this.handle);
    });
  }

  /** `syncHost()` followed by `inspect()`. */
  async inspectAsync(): Promise<ModelState> {
    await this.syncHost();
    return this.inspect();
  }

  private preparePredict(
    inputs: number[] | Float32Array,
  ): { values: number[]; sampleCount: number; outputLength: number } | null {
    this.assertAlive();
    if (this.outputDim === 0) {
      throw new Error("Cannot run prediction before adding an output layer");
    }
    const values = Array.from(inputs);
    if (values.length === 0) return null;
    if (values.length % this.inputDim !== 0)
      throw new Error(`Input length must be a multiple of ${this.inputDim}`);
    const sampleCount = values.length / this.inputDim;
    return { values, sampleCount, outputLength: sampleCount * this.outputDim };
  }

  /** @internal raw wasm handle, used by PPOAgent when wiring actor/critic together */
  get id(): number {
    this.assertAlive();
    return this.handle;
  }

  private readName(read: (output: number, capacity: number) => number): string {
    const size = read(0, 0);
    if (!size) return "";
    const ptr = this.wasm.memory.allocOutput(size);
    try {
      read(ptr, size);
      return this.wasm.memory.readCString(ptr);
    } finally { this.wasm.memory.free(ptr); }
  }

  private readStats(read: (min: number, max: number, mean: number, stddev: number) => number, count = 0): TensorStats | null {
    const ptr = this.wasm.memory.allocOutput(4);
    try {
      if (!read(ptr, ptr + 4, ptr + 8, ptr + 12)) return null;
      const values = new Float32Array(this.wasm.raw.HEAPF32.buffer, ptr, 4);
      return { count, min: values[0]!, max: values[1]!, mean: values[2]!, stddev: values[3]! };
    } finally { this.wasm.memory.free(ptr); }
  }

  private readTensor(read: (count: number, shape: number, capacity: number, rank: number) => number): TensorState | null {
    const countPtr = this.wasm.memory.allocOutput(1);
    const shapePtr = this.wasm.memory.allocOutput(8);
    const rankPtr = this.wasm.memory.allocOutput(1);
    const capacity = 8;
    try {
      const dataPtr = read(countPtr, shapePtr, capacity, rankPtr);
      if (!dataPtr) return null;
      const heap32 = this.wasm.raw.HEAPU32;
      const count = heap32[countPtr >> 2]!;
      const rank = heap32[rankPtr >> 2]!;
      const data = new Float32Array(this.wasm.raw.HEAPF32.buffer, dataPtr, count).slice();
      const shape = Array.from(heap32.subarray(shapePtr >> 2, (shapePtr >> 2) + rank));
      return { data, shape };
    } finally {
      this.wasm.memory.free(countPtr);
      this.wasm.memory.free(shapePtr);
      this.wasm.memory.free(rankPtr);
    }
  }

  private nativeError(prefix: string): Error {
    const message = this.wasm.memory.readCString(this.wasm.raw._nn_get_last_error());
    this.wasm.raw._nn_clear_last_error();
    return new Error(`${prefix}: ${message || "unknown native error"}`);
  }

  private throwIfNativeError(prefix: string): void {
    const errorPtr = this.wasm.raw._nn_get_last_error();
    if (this.wasm.memory.readCString(errorPtr)) throw this.nativeError(prefix);
  }

  /** Frees the underlying wasm model. Safe to call more than once. */
  dispose(): void {
    if (this.disposed) return;
    this.wasm.raw._nn_free_model(this.handle);
    this.disposed = true;
  }

  private assertAlive(): void {
    if (this.disposed) throw new Error("NeuralNetwork used after dispose()");
  }
}

/** Supervised trainer for a neural network. */
export class NeuralNetworkTrainer {
  private handle: number;
  private disposed = false;

  constructor(
    private readonly wasm: WasmBinding,
    private readonly model: NeuralNetwork,
    config: TrainerConfig = {},
  ) {
    if (model.outputDim === 0) throw new Error("Cannot create a trainer for a model without layers");
    const batchSize = config.batchSize ?? 32;
    const learningRate = config.learningRate ?? 1e-3;
    if (!Number.isInteger(batchSize) || batchSize <= 0)
      throw new Error(`batchSize must be a positive integer, got ${batchSize}`);
    if (!Number.isFinite(learningRate) || learningRate <= 0)
      throw new Error(`learningRate must be positive, got ${learningRate}`);
    const ptr = wasm.memory.allocUint32(4);
    try {
      // NN_TrainerConfig: size_t epochs, size_t batch_size, int shuffle, float learning_rate.
      wasm.memory.writeUint32(ptr, [1, batchSize, config.shuffle === false ? 0 : 1]);
      wasm.memory.writeFloat32(ptr, 12, learningRate);
      this.handle = wasm.call(() =>
        wasm.raw._nn_create_trainer(
          model.id,
          config.optimizer === "sgd" ? 0 : 1,
          config.loss === "binaryCrossEntropy" ? 1 : 0,
          ptr,
        ),
      );
    } finally {
      wasm.memory.free(ptr);
    }
    if (!this.handle) {
      const message = wasm.memory.readCString(wasm.raw._nn_get_last_error());
      wasm.raw._nn_clear_last_error();
      throw new Error(`Could not create trainer: ${message || "unknown native error"}`);
    }
  }

  /** Trains one epoch and returns the average loss. */
  train(inputs: number[] | Float32Array, targets: number[] | Float32Array,
        callback?: (update: TrainingUpdate) => void): number {
    this.wasm.assertSync("train");
    const { x, y, sampleCount } = this.prepareTrain(inputs, targets);
    const { callbackPtr, callbackErrors } = this.installCallback(callback);
    try {
      const loss = this.wasm.memory.withArrays([x, y], ([xPtr, yPtr]) =>
        this.wasm.call(() =>
          this.wasm.raw._nn_train_fit(
            this.handle, xPtr, sampleCount, this.model.inputDim, yPtr, this.model.outputDim,
          ),
        ),
      ) as number;
      this.finishTrain(callbackErrors);
      return loss;
    } finally {
      this.removeCallback(callbackPtr);
    }
  }

  /**
   * Like `train`, but lets the model run on the GPU when this NNW instance has one
   * (`createNNW({ gpu: "auto" })`). On a CPU instance it behaves exactly like `train`.
   */
  async trainAsync(inputs: number[] | Float32Array, targets: number[] | Float32Array,
                   callback?: (update: TrainingUpdate) => void): Promise<number> {
    const { x, y, sampleCount } = this.prepareTrain(inputs, targets);
    return this.wasm.runAsync(async () => {
      const { callbackPtr, callbackErrors } = this.installCallback(callback);
      try {
        const loss = await this.wasm.memory.withArraysAsync([x, y], async ([xPtr, yPtr]) => {
          try {
            return await this.wasm.raw._nn_train_fit(
              this.handle, xPtr, sampleCount, this.model.inputDim, yPtr, this.model.outputDim,
            );
          } catch (error) {
            throw new Error(this.wasm.describeError(error));
          }
        });
        this.finishTrain(callbackErrors);
        return loss;
      } finally {
        this.removeCallback(callbackPtr);
      }
    });
  }

  private prepareTrain(inputs: number[] | Float32Array, targets: number[] | Float32Array) {
    this.assertAlive();
    const x = Array.from(inputs);
    const y = Array.from(targets);
    if (x.length === 0) throw new Error("Training inputs cannot be empty");
    if (x.length % this.model.inputDim !== 0)
      throw new Error(`Input length must be a multiple of ${this.model.inputDim}`);
    const sampleCount = x.length / this.model.inputDim;
    if (y.length !== sampleCount * this.model.outputDim)
      throw new Error(`Expected ${sampleCount * this.model.outputDim} target values, got ${y.length}`);
    return { x, y, sampleCount };
  }

  setLrSchedule(schedule: "none" | "linear" | "cosine", minLearningRate = 0): this {
    if (this.disposed) throw new Error("NeuralNetworkTrainer used after dispose()");
    const code = schedule === "linear" ? 1 : schedule === "cosine" ? 2 : 0;
    this.wasm.raw._nn_clear_last_error();
    this.wasm.raw._nn_trainer_set_lr_schedule(this.handle, code, minLearningRate);
    this.finishTrain([]);
    return this;
  }

  private installCallback(callback?: (update: TrainingUpdate) => void) {
    let callbackPtr = 0;
    const callbackErrors: unknown[] = [];
    if (callback) {
      const addFunction = this.wasm.raw.addFunction;
      if (!addFunction) throw new Error("This WebAssembly build does not support callbacks");
      callbackPtr = addFunction((...args: number[]) => {
        const [loss, epoch, step] = args;
        try { callback({ loss, epoch, step, state: this.model.inspect() }); }
        catch (error) { callbackErrors.push(error); }
      }, "vfiiii");
      this.wasm.raw._nn_trainer_set_callback(this.handle, callbackPtr, 0);
    }
    return { callbackPtr, callbackErrors };
  }

  private finishTrain(callbackErrors: unknown[]): void {
    const message = this.wasm.memory.readCString(this.wasm.raw._nn_get_last_error());
    if (message) {
      this.wasm.raw._nn_clear_last_error();
      throw new Error(`Could not train model: ${message}`);
    }
    if (callbackErrors.length) throw callbackErrors[0];
  }

  private removeCallback(callbackPtr: number): void {
    if (!callbackPtr) return;
    this.wasm.raw._nn_trainer_set_callback(this.handle, 0, 0);
    this.wasm.raw.removeFunction?.(callbackPtr);
  }

  dispose(): void {
    if (this.disposed) return;
    this.wasm.raw._nn_free_trainer(this.handle);
    this.disposed = true;
  }

  private assertAlive(): void {
    if (this.disposed) throw new Error("NeuralNetworkTrainer used after dispose()");
  }
}
