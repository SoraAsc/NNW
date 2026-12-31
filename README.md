# NNW

**English** | [Português](README.pt.md)

NNW is a C++17 library for feed-forward neural networks and reinforcement learning. It provides a stable C API and bindings for TypeScript/WebAssembly, Unity, C#, and Python.

## Features

- `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `LayerNorm`, and `Dropout` layers with linear, ReLU, sigmoid, tanh, and softmax activations.
- Supervised training with SGD or AdamW, MSE or binary cross-entropy, and Linear / Cosine learning-rate schedulers.
- PPO with discrete, continuous, multi-discrete, and multi-binary action spaces.
- Tabular Q-learning.
- Cross-language `.nnw` model checkpoints and parameter import/export.
- Native CPU (SIMD + built-in thread pool), optional WebGPU acceleration, and WebAssembly builds.

The learning features are available in all bindings. Saved models, Q-learning
agents, and Q-tables can be loaded in another language. See the
[capability comparison](docs/en/capabilities.md) for the public API differences.

## Installation

Prebuilt packages (including optional WebGPU support on Linux x64, Windows x64, and browsers) are
published on [GitHub Releases](https://github.com/SoraAsc/NNW/releases). Replace `0.7.0` with the
release version you want.

### Python

```sh
# Download the wheel for your OS from GitHub Releases, then:
pip install nnw-0.7.0-*.whl
```

### TypeScript / JavaScript (WebAssembly)

```sh
npm install https://github.com/SoraAsc/NNW/releases/download/v0.7.0/nnw-0.7.0.tgz
# or with pnpm:
pnpm add https://github.com/SoraAsc/NNW/releases/download/v0.7.0/nnw-0.7.0.tgz
```

### C# (.NET)

Download the `.nupkg` from GitHub Releases and add it from a local NuGet source, or copy `nn.dll` /
`nn.so` next to your executable.

### Unity

In Unity, open **Window → Package Manager → Add package from git URL…** and enter:

```text
https://github.com/SoraAsc/NNW.git#unity
```

To pin a specific release, replace `#unity` with `#upm/v0.7.0`. The package ships with Linux/Windows
native plugins and WebGL support.

### C / C++

Download `nn.so` (Linux) or `nn.dll` (Windows) from GitHub Releases alongside `include/`, or build
from source with CMake below.

## Native build

Requirements:

- CMake 3.15 or newer
- A C++17 compiler

```sh
cmake -S . -B build -DBUILD_EXAMPLES=ON
cmake --build build --config Release
```

## CPU threading

Native builds use a built-in C++17 thread pool for large matrix multiplications and `Conv2D`
batches, automatically sizing itself to `min(hardware_concurrency, 8)` while keeping small
operations single-threaded to avoid overhead. Set `NNW_THREADS=N` (for example `NNW_THREADS=1`
or `NNW_THREADS=4`) to override the thread count. WebAssembly builds run single-threaded.

## GPU acceleration (optional)

Large `Dense` and `Conv2D` layers can run on the GPU through WebGPU
([wgpu-native](https://github.com/gfx-rs/wgpu-native)), so the same WGSL kernels work on NVIDIA,
AMD, Intel and Apple GPUs (Vulkan, Metal or Direct3D 12).

**The CPU is the default everywhere.** The prebuilt packages (Python wheel, NuGet, Unity UPM, and
the npm package for browsers) already ship with the WebGPU backend on Linux x64, Windows x64, and
browsers — you do **not** need to compile anything to use a GPU. It stays off until you switch it
on, and if no working graphics driver is found (Vulkan on Linux, Direct3D 12 on Windows, WebGPU in
the browser), the library falls back to the CPU automatically.

*Only if you are building from source or modifying the library:*

```sh
./scripts/fetch_wgpu_native.sh                      # downloads into third_party/wgpu-native
cmake -S . -B build -DNNW_ENABLE_WEBGPU=ON
cmake --build build --target nn
```

`just python-native-gpu` does the same for the Python runtime. Software adapters (llvmpipe) are
ignored. GPU builds for macOS are not part of the prebuilt packages yet.

| Binding | Is there a GPU? | Switch it on or off |
|---|---|---|
| C | `nn_gpu_available()`, `nn_gpu_device_name()` | `nn_gpu_set_enabled(1)` / `(0)` |
| Python | `nnw.gpu_available()`, `nnw.gpu_device()` | `nnw.set_gpu_enabled(True)` / `False` |
| C# and Unity | `Gpu.IsAvailable`, `Gpu.DeviceName` | `Gpu.IsEnabled = true` / `false` |
| TypeScript (browser) | `nnw.gpu` | `createNNW({ gpu: "auto" })`, `nnw.setGpuEnabled(...)` |

The environment variable `NNW_GPU=1` switches the GPU on when the process starts (`0` or unset
leaves it off). `NNW_GPU=force` also removes the minimum-work thresholds that normally keep small
calls on the CPU; it exists for tests.

When every layer of a model is `Dense`, `Conv2D` or `Flatten` with an elementwise activation, the
whole network runs on the device: the input is uploaded once, activations stay on the GPU between
layers and between forward and backward, and only the final output and the parameter gradients
come back. `fit` goes further: the loss and the optimizer (SGD or AdamW) also run on the GPU, so
during training only the loss comes back, and the parameters return to the host when `fit` ends or
before each update callback. Models with other layers (pooling, softmax) or small batches use the
CPU kernels.

In the browser the same kernels run through Emscripten's `emdawnwebgpu` port (`just wasm-gpu`,
`-DNNW_ENABLE_WEBGPU=ON` with `emcmake`). That build needs WebGPU and JSPI, so the module can wait
for the GPU, and its heavy operations are asynchronous: see the
[TypeScript API](docs/en/typescript_api.md#gpu-in-the-browser-optional).

## Native C++ API

The native entry point is the C-compatible API in [`include/api_nn.h`](include/api_nn.h),
which can be used directly from C++. It covers model creation, training, prediction,
parameter import/export, inspection, and error handling. See the
[C API guide](docs/en/c_api.md) for use from C and the
[ABI guide](docs/en/cpp_api.md) for use from C++.

For the recommended ergonomic C++ interface, use [`include/nnw/nnw.h`](include/nnw/nnw.h)
and read the [C++ guide](docs/en/cpp_guide.md). The C++ facade and the C-compatible API
share the same underlying model and training implementation.

## Python API

The Python binding provides both a concise fluent API and an explicit
`Sequential` API, with NumPy inputs, typed training updates, model inspection,
and parameter import/export. See the [Python API reference](docs/en/python_api.md).

Run its tests with:

```sh
just python-test
```

## API guides

Each binding provides language-appropriate names and resource management over
the NNW capabilities. See the guide for the language you are using:

| Language | Guide |
| --- | --- |
| C | [C API](docs/en/c_api.md) |
| C++ | [C++ guide](docs/en/cpp_guide.md) and [C ABI from C++](docs/en/cpp_api.md) |
| Python | [Python API](docs/en/python_api.md) |
| C# | [C# API](docs/en/csharp_api.md) |
| Unity | [Unity API](docs/en/unity_api.md) |
| TypeScript / WebAssembly | [TypeScript API](docs/en/typescript_api.md) |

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
