set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

# Build directories can be overridden, for example: just native BUILD_DIR=/tmp/nnw-build
BUILD_DIR := "build"
WASM_BUILD_DIR := "build-wasm"
TEST_BUILD_DIR := "build-test"
PYTHON_VENV := ".venv"
PYTHON := PYTHON_VENV + "/bin/python"

default:
    @just --list

# Configure and build the native library and examples.
native:
    cmake -S . -B {{BUILD_DIR}} -DBUILD_EXAMPLES=ON -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF
    cmake --build {{BUILD_DIR}} --config Release --parallel

# Configure and build only the native library.
native-lib:
    cmake -S . -B {{BUILD_DIR}} -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=ON
    cmake --build {{BUILD_DIR}} --config Release --parallel

# Configure, build, and run the native test suite in an isolated build directory.
test:
    cmake -S . -B {{TEST_BUILD_DIR}} -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=OFF
    cmake --build {{TEST_BUILD_DIR}} --config Release --parallel
    ctest --test-dir {{TEST_BUILD_DIR}} --output-on-failure

# Build and run local core benchmarks.
benchmark iterations="100":
    cmake -S . -B build-benchmark -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=ON
    cmake --build build-benchmark --config Release --parallel
    ./build-benchmark/nn_tensor_benchmark_scalar {{iterations}}
    ./build-benchmark/nn_tensor_benchmark_simd {{iterations}}
    ./build-benchmark/nn_training_benchmark_scalar {{iterations}}
    ./build-benchmark/nn_training_benchmark_simd {{iterations}}

# Run examples for a supported language. Omit the scenario to choose interactively.
example language scenario="":
    #!/usr/bin/env bash
    set -euo pipefail
    scenario="{{scenario}}"
    case "{{language}}" in
        c|cpp)
            cmake -S . -B {{BUILD_DIR}} -DBUILD_EXAMPLES=ON -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF
            cmake --build {{BUILD_DIR}} --config Release --parallel
            if [[ -n "$scenario" ]]; then ./{{BUILD_DIR}}/nnw_{{language}}_examples "$scenario"; else ./{{BUILD_DIR}}/nnw_{{language}}_examples; fi
            ;;
        python)
            cmake -S . -B build-python -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF
            cmake --build build-python --config Release --target nn --parallel
            if [[ -n "$scenario" ]]; then PYTHONPATH=bindings/python python3 bindings/python/nnw_examples.py "$scenario"; else PYTHONPATH=bindings/python python3 bindings/python/nnw_examples.py; fi
            ;;
        csharp)
            if [[ -n "$scenario" ]]; then dotnet run --project bindings/c# -- "$scenario"; else dotnet run --project bindings/c#; fi
            ;;
        typescript)
            emcmake cmake -S . -B {{WASM_BUILD_DIR}}
            cmake --build {{WASM_BUILD_DIR}} --config Release --parallel
            cd bindings/typescript
            pnpm install --frozen-lockfile
            if [[ -n "$scenario" ]]; then pnpm example "$scenario"; else pnpm example; fi
            ;;
        *) echo "Language must be c, cpp, python, csharp, or typescript" >&2; exit 2 ;;
    esac

# Configure and build the WebAssembly artifacts.
wasm:
    emcmake cmake -S . -B {{WASM_BUILD_DIR}}
    cmake --build {{WASM_BUILD_DIR}} --config Release --parallel

# Build the WebAssembly runtime with WebGPU (needs the Emscripten emdawnwebgpu port; the browser
# must support WebGPU and JSPI). Produces build-wasm-gpu/nn_gpu_esm.{mjs,wasm}, which the
# TypeScript package uses for createNNW({ gpu: "auto" }).
wasm-gpu:
    emcmake cmake -S . -B build-wasm-gpu -DNNW_ENABLE_WEBGPU=ON
    cmake --build build-wasm-gpu --config Release --parallel

# Build the TypeScript package using the existing WebAssembly runtime.
typescript: wasm
    cd bindings/typescript && pnpm install --frozen-lockfile && pnpm build

# Build the TypeScript package and copy WebAssembly artifacts into dist.
typescript-full: wasm
    cd bindings/typescript && pnpm install --frozen-lockfile && pnpm build:full

# Create the local Python virtual environment if it does not exist.
python-venv:
    if [ ! -x "{{PYTHON}}" ]; then python3 -m venv {{PYTHON_VENV}}; fi

# Build and stage the native runtime for Python.
python-native:
    cmake -S . -B build-python -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF
    cmake --build build-python --config Release --target nn --parallel
    python3 bindings/python/prepare_runtime.py build-python

# Build the Python runtime with the optional WebGPU backend (GPU for large dense/conv layers).
python-native-gpu:
    ./scripts/fetch_wgpu_native.sh
    cmake -S . -B build-python -DNNW_ENABLE_WEBGPU=ON -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF
    cmake --build build-python --config Release --target nn --parallel
    python3 bindings/python/prepare_runtime.py build-python

# Install the Python binding into the project's virtual environment.
python-install: python-venv python-native
    {{PYTHON}} -m pip install -e bindings/python

# Build the Python wheel with its native runtime.
python-package: python-venv python-native
    {{PYTHON}} -m pip install --upgrade build
    {{PYTHON}} -m build -w bindings/python

# Build the native library and run the Python binding tests.
python-test: python-native
    PYTHONPATH=bindings/python python3 -m unittest discover -s bindings/python/tests -v

# Run TypeScript integration and Unity WebGL bridge checks against fresh WASM.
typescript-test: typescript-full
    cd bindings/typescript && pnpm test
    NNW_WASM_DIR={{WASM_BUILD_DIR}} node tests/bindings/unity-webgl.test.mjs

# Exercise C# and Unity runtime bindings against the native library.
csharp-test: native-lib
    LD_LIBRARY_PATH="$(pwd)/{{BUILD_DIR}}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" dotnet run --project tests/bindings/csharp/Bindings.csproj
    LD_LIBRARY_PATH="$(pwd)/{{BUILD_DIR}}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" dotnet run --project tests/bindings/unity/UnityBindings.csproj

# Exchange trained checkpoints between every binding.
cross-language-test: typescript-full csharp-test
    python3 tests/bindings/checkpoint_exchange.py --build-dir {{BUILD_DIR}}

# Remove generated build directories.
clean:
    rm -rf {{BUILD_DIR}} {{WASM_BUILD_DIR}} {{TEST_BUILD_DIR}} build-benchmark

# Show available commands.
list:
    @just --list
