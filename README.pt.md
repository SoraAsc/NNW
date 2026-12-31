# NNW

[English](README.md) | **Português**

NNW é uma biblioteca C++17 para redes neurais feed-forward e aprendizado por reforço. Ela oferece uma C API estável e bindings para TypeScript/WebAssembly, Unity, C# e Python.

## Recursos

- Camadas `Dense`, `Conv2D`, `MaxPool2D`, `Flatten`, `LayerNorm` e `Dropout`, com ativações linear, ReLU, sigmoid, tanh e softmax.
- Treino supervisionado com SGD ou AdamW, MSE ou binary cross-entropy, e schedulers de learning rate Linear / Cosine.
- PPO com espaços de ação discreto, contínuo, multi-discreto e multi-binário.
- Q-learning tabular.
- Checkpoints `.nnw` portáveis entre linguagens e import/export de parâmetros.
- CPU nativa (SIMD + thread pool embutido), aceleração opcional via WebGPU e builds WebAssembly.

Os recursos de aprendizado estão disponíveis em todos os bindings. Modelos salvos, agentes Q-learning e Q-tables podem ser carregados em outra linguagem. Veja o [comparativo de capacidades](docs/pt/capabilities.md).

## Instalação

Pacotes pré-compilados (já com suporte opcional a WebGPU em Linux x64, Windows x64 e navegadores) são publicados nas [GitHub Releases](https://github.com/SoraAsc/NNW/releases). Substitua `0.7.0` pela versão desejada.

### Python

```sh
# Baixe o wheel para o seu sistema nas GitHub Releases e instale:
pip install nnw-0.7.0-*.whl
```

### TypeScript / JavaScript (WebAssembly)

```sh
npm install https://github.com/SoraAsc/NNW/releases/download/v0.7.0/nnw-0.7.0.tgz
# ou com pnpm:
pnpm add https://github.com/SoraAsc/NNW/releases/download/v0.7.0/nnw-0.7.0.tgz
```

### C# (.NET)

Baixe o `.nupkg` nas GitHub Releases e adicione via NuGet local, ou copie `nn.dll` / `nn.so` ao lado do executável.

### Unity

Na Unity, abra **Window → Package Manager → Add package from git URL…** e informe:

```text
https://github.com/SoraAsc/NNW.git#unity
```

Para fixar uma release específica, substitua `#unity` por `#upm/v0.7.0`. O pacote já inclui plugins nativos para Linux/Windows e suporte a WebGL.

### C / C++

Baixe `nn.so` (Linux) ou `nn.dll` (Windows) nas GitHub Releases junto com `include/`, ou compile do código-fonte com CMake abaixo.

## Threading na CPU

Builds nativos usam um thread pool C++17 embutido para multiplicações de matrizes grandes e batches de `Conv2D`, ajustando automaticamente para `min(hardware_concurrency, 8)` enquanto mantém operações pequenas em single-thread para evitar overhead. Defina `NNW_THREADS=N` (ex: `NNW_THREADS=1` ou `NNW_THREADS=4`) para sobrescrever. Builds WebAssembly rodam em single-thread.

## Aceleração por GPU (opcional)

Camadas `Dense` e `Conv2D` grandes podem rodar na GPU via WebGPU (`wgpu-native`), funcionando em GPUs NVIDIA, AMD, Intel e Apple (Vulkan, Metal ou Direct3D 12).

**A CPU é o padrão em todos os bindings.** Os pacotes pré-compilados já incluem WebGPU (Linux x64, Windows x64 e navegador) — você **não** precisa compilar nada para usar GPU. Ela permanece desligada até você ativar, e volta para a CPU automaticamente se não houver driver compatível.

| Binding | Há GPU disponível? | Ligar / desligar |
| --- | --- | --- |
| C | `nn_gpu_available()`, `nn_gpu_device_name()` | `nn_gpu_set_enabled(1)` / `(0)` |
| Python | `nnw.gpu_available()`, `nnw.gpu_device()` | `nnw.set_gpu_enabled(True)` / `False` |
| C# e Unity | `Gpu.IsAvailable`, `Gpu.DeviceName` | `Gpu.IsEnabled = true` / `false` |
| TypeScript (navegador) | `nnw.gpu` | `createNNW({ gpu: "auto" })`, `nnw.setGpuEnabled(...)` |

A variável de ambiente `NNW_GPU=1` ativa a GPU ao iniciar o processo (`0` ou indefinida mantém desligada).

## Guias da API

| Linguagem | Guia |
| --- | --- |
| C | [C API](docs/pt/c_api.md) |
| C++ | [Guia C++](docs/pt/cpp_guide.md) e [C ABI em C++](docs/pt/cpp_api.md) |
| Python | [API Python](docs/pt/python_api.md) |
| C# | [API C#](docs/pt/csharp_api.md) |
| Unity | [API Unity](docs/pt/unity_api.md) |
| TypeScript / WebAssembly | [API TypeScript](docs/pt/typescript_api.md) |

## Compilação a partir do código-fonte

Requisitos: CMake 3.15+ e um compilador C++17.

```sh
cmake -S . -B build -DBUILD_EXAMPLES=ON
cmake --build build --config Release
```

Para compilar com WebGPU (apenas se estiver modificando/compilando a biblioteca):

```sh
./scripts/fetch_wgpu_native.sh
cmake -S . -B build -DNNW_ENABLE_WEBGPU=ON
cmake --build build --target nn
```
