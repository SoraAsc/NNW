set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

# Diretórios de build. Podem ser sobrescritos, por exemplo:
# just native BUILD_DIR=/tmp/nnw-build
BUILD_DIR := "build"
WASM_BUILD_DIR := "build-wasm"
TEST_BUILD_DIR := "build-test"
PYTHON_VENV := ".venv"
PYTHON := PYTHON_VENV + "/bin/python"

default:
    @just --list

# Configura e compila a biblioteca nativa e os exemplos.
native:
    cmake -S . -B {{BUILD_DIR}} -DBUILD_EXAMPLES=ON -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF
    cmake --build {{BUILD_DIR}} --config Release --parallel

# Configura e compila somente a biblioteca nativa.
native-lib:
    cmake -S . -B {{BUILD_DIR}} -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=ON
    cmake --build {{BUILD_DIR}} --config Release --parallel

# Configura, compila e executa os testes em uma build isolada.
test:
    cmake -S . -B {{TEST_BUILD_DIR}} -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=OFF
    cmake --build {{TEST_BUILD_DIR}} --config Release --parallel
    ctest --test-dir {{TEST_BUILD_DIR}} --output-on-failure

# Compila e executa benchmarks locais do núcleo.
benchmark iterations="100":
    cmake -S . -B build-benchmark -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=ON
    cmake --build build-benchmark --config Release --parallel
    ./build-benchmark/nn_tensor_benchmark_scalar {{iterations}}
    ./build-benchmark/nn_tensor_benchmark_simd {{iterations}}
    ./build-benchmark/nn_training_benchmark_scalar {{iterations}}
    ./build-benchmark/nn_training_benchmark_simd {{iterations}}

# Executa um exemplo já compilado. Uso: just run-example xor
run-example example="": native
    if [ -z "{{example}}" ]; then echo "Uso: just run-example <exemplo>"; echo; echo "Exemplos disponíveis:"; just list-examples; else ./{{BUILD_DIR}}/{{example}}; fi

# Lista os exemplos C++ disponíveis para execução.
list-examples:
    @find examples -maxdepth 1 -type f -name '*.cpp' -printf '%f\n' | cut -d. -f1 | sort

# Configura e compila os artefatos WebAssembly.
wasm:
    emcmake cmake -S . -B {{WASM_BUILD_DIR}} -DBUILD_EXAMPLES=OFF
    cmake --build {{WASM_BUILD_DIR}} --config Release --parallel

# Compila o pacote TypeScript usando o runtime WebAssembly existente.
typescript: wasm
    cd bindings/typescript && pnpm install --frozen-lockfile && pnpm build

# Compila o pacote TypeScript e copia os artefatos WebAssembly para dist.
typescript-full: wasm
    cd bindings/typescript && pnpm install --frozen-lockfile && pnpm build:full

# Cria a virtualenv Python local, caso ainda não exista.
python-venv:
    if [ ! -x "{{PYTHON}}" ]; then python3 -m venv {{PYTHON_VENV}}; fi

# Cria o wheel Python usando exclusivamente a virtualenv do projeto.
python-package: python-venv
    {{PYTHON}} -m pip install --upgrade build
    {{PYTHON}} -m build -w bindings/python

# Compila a biblioteca nativa e executa os testes do binding Python.
python-test:
    cmake -S . -B build-python -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF
    cmake --build build-python --config Release --target nn --parallel
    PYTHONPATH=bindings/python python3 -m unittest discover -s bindings/python/tests -v

# Remove apenas os diretórios de build gerados pelo projeto.
clean:
    rm -rf {{BUILD_DIR}} {{WASM_BUILD_DIR}} {{TEST_BUILD_DIR}} build-benchmark

# Mostra os comandos disponíveis.
list:
    @just --list
