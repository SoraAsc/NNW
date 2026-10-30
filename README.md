# NNW

NNW is a C++17 library for feed-forward neural networks and reinforcement learning. It provides a stable C API and bindings for TypeScript/WebAssembly, Unity, C#, and Python.

## Features

- Dense neural networks with linear, ReLU, sigmoid, tanh, and softmax activations.
- Supervised training with SGD or AdamW and mean squared error or binary cross-entropy.
- PPO with discrete, continuous, multi-discrete, and multi-binary action spaces.
- Tabular Q-learning.
- Model checkpoints and parameter import/export.
- Native and WebAssembly builds.

The learning features are available in all bindings. Saved models, Q-learning
agents, and Q-tables can be loaded in another language. See the
[capability comparison](docs/capabilities.md) for the public API differences.

## Native build

Requirements:

- CMake 3.15 or newer
- A C++17 compiler

```sh
cmake -S . -B build -DBUILD_EXAMPLES=ON
cmake --build build --config Release
```

## GPU acceleration (optional)

Large `Dense` and `Conv2D` layers can run on the GPU through WebGPU ([wgpu-native](https://github.com/gfx-rs/wgpu-native)),
so the same WGSL kernels work on NVIDIA, AMD, Intel and Apple GPUs (Vulkan, Metal or Direct3D 12).
It is off by default and falls back to the CPU kernels when no GPU is found or the work is too small.

```sh
./scripts/fetch_wgpu_native.sh                      # downloads into third_party/wgpu-native
cmake -S . -B build -DNNW_ENABLE_WEBGPU=ON
cmake --build build --target nn
```

`just python-native-gpu` does the same for the Python runtime. In Python, `nnw.gpu_device()` returns the
active GPU name (or `None`), and `NNW_GPU=0` forces the CPU. Software adapters (llvmpipe) are ignored.
`NNW_GPU_PROFILE=1` prints per-kernel upload/compute/readback times when the process exits.

When every layer of a model is `Dense`, `Conv2D` or `Flatten` with an elementwise activation, the
whole network runs on the device: the input is uploaded once, activations stay on the GPU between
layers and between forward and backward, and only the final output and the parameter gradients
come back. Models with other layers (pooling, softmax) or small batches use the CPU kernels.

Measured on an RTX 3060 (one PPO update of a two-conv + dense actor/critic on 42x42x2 frames,
batch 256): 9.3 s on the CPU vs 0.6 s with the GPU. The WebAssembly build does not use the GPU yet.

## Native C++ API

The native entry point is the C-compatible API in [`include/api_nn.h`](include/api_nn.h),
which can be used directly from C++. It covers model creation, training, prediction,
parameter import/export, inspection, and error handling. See the
[C API guide](docs/c_api.md) for use from C and the
[ABI guide](docs/cpp_api.md) for use from C++.

For the recommended ergonomic C++ interface, use [`include/nnw/nnw.h`](include/nnw/nnw.h)
and read the [C++ guide](docs/cpp_guide.md). The C++ facade and the C-compatible API
share the same underlying model and training implementation.

## Python API

The Python binding provides both a concise fluent API and an explicit
`Sequential` API, with NumPy inputs, typed training updates, model inspection,
and parameter import/export. See the [Python API reference](docs/python_api.md).

Run its tests with:

```sh
just python-test
```

## API guides

Each binding provides language-appropriate names and resource management over
the NNW capabilities. See the guide for the language you are using:

| Language | Guide |
| --- | --- |
| C | [C API](docs/c_api.md) |
| C++ | [C++ guide](docs/cpp_guide.md) and [C ABI from C++](docs/cpp_api.md) |
| Python | [Python API](docs/python_api.md) |
| C# | [C# API](docs/csharp_api.md) |
| Unity | [Unity API](docs/unity_api.md) |
| TypeScript / WebAssembly | [TypeScript API](docs/typescript_api.md) |

## WebAssembly build

With Emscripten available in the current shell:

```sh
emcmake cmake -S . -B build-wasm -DBUILD_EXAMPLES=OFF
cmake --build build-wasm --config Release
```

The build produces a legacy runtime (`nn.js` and `nn.wasm`) and an ES module runtime (`nn_esm.mjs` and `nn_esm.wasm`).

## TypeScript

The package runs in Node.js through ESM imports and the bundled WebAssembly
runtime. Node integration tests cover supervised training, Q-learning, and all
four PPO action spaces. The package does not provide a CommonJS entry point.

```ts
import { createNNW } from "nnw";

const nnw = await createNNW();
const model = nnw
  .createModel(2)
  .addDense(4, "tanh")
  .addDense(1, "sigmoid");

const trainer = nnw.createTrainer(model, {
  optimizer: "adamw",
  learningRate: 0.03,
  batchSize: 4,
});

const inputs = [0, 0, 0, 1, 1, 0, 1, 1];
const targets = [0, 1, 1, 0];

for (let epoch = 0; epoch < 500; epoch++) {
  trainer.train(inputs, targets);
}

console.log(model.predict(inputs));

trainer.dispose();
model.dispose();
```

Build the TypeScript package after compiling the WebAssembly runtime:

```sh
cd bindings/typescript
pnpm install
pnpm build:full
```

## Examples

The examples use the same three scenarios in the supported command-line bindings: XOR for supervised training, Q-learning in a visual five-by-five maze, and PPO training on CartPole. Run `just example python` (or `c`, `cpp`, `csharp`, or `typescript`) and select a scenario from the menu. You can pass a scenario directly, for example `just example cpp q-learning`. [Neural Playground](https://soraasc.github.io/NeuralPlayground/) provides interactive browser demonstrations built with NNW.

A Python [cats-versus-dogs image classification example](examples/python/cats_vs_dogs/README.md) trains a CNN on Hugging Face images and saves a model usable by the other bindings.

## Releases

Tags matching `v*` trigger the release workflow, which builds native libraries, WebAssembly artifacts, the TypeScript package, Python wheel, C# package, and Unity package.

## Verification

Run `just test`, `just python-test`, `just csharp-test`, and `just typescript-test`
to check the core and bindings. The C# command also tests the Unity runtime
sources outside the Editor; the TypeScript command also checks the Unity WebGL
bridge against the public C ABI and a real WASM runtime. These checks run on
pushes and pull requests through the verification workflow.

Use `just python-package` to build a wheel with the native runtime included.
Python wheels are platform-specific and do not depend on the CPython ABI.
`just cross-language-test` exchanges trained models and agents between Python,
Node, C#, Unity runtime sources, and C/C++. See [verification](docs/verification.md)
for the commands.
