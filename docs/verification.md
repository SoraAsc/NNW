# Verificação

Execute os comandos na raiz do repositório.

| Comando | O que verifica |
| --- | --- |
| `just test` | Núcleo C++, API C, operações numéricas, gradientes, treino e RL |
| `just python-test` | API Python, persistência e os quatro espaços de ação de PPO |
| `just csharp-test` | Bindings C# e fontes do runtime Unity |
| `just typescript-test` | API TypeScript e ponte Unity WebGL com WASM real |
| `just cross-language-test` | Troca de checkpoints entre Python, Node, C#, Unity e C/C++ |

O teste de troca treina uma rede supervisionada e uma política PPO em Python, salva as redes, um agente Q-learning e uma Q-table e passa os arquivos por cada binding. Ele compara as predições, continua o treino supervisionado e verifica o avanço do epsilon após a carga. No fim, o Python carrega os arquivos novamente e reproduz as ações determinísticas da política PPO original.

Os testes de Unity fora do Editor compilam os fontes do runtime com um stub do atributo AOT. Os testes WebGL exercitam a ponte JavaScript com duas memórias WASM independentes, incluindo cópia de buffers e callbacks. Para validar uma versão destinada a Unity, execute também um build no Editor e no player IL2CPP/WebGL correspondente.

## Sanitizadores no Linux

```sh
cmake -S . -B /tmp/nnw-sanitized -DCMAKE_BUILD_TYPE=Debug \
  -DNNW_ENABLE_SIMD=ON \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_C_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'
cmake --build /tmp/nnw-sanitized --parallel 4
ctest --test-dir /tmp/nnw-sanitized --output-on-failure
```

Em ambientes executados sob ptrace, o LeakSanitizer não funciona. Nesses ambientes, `ASAN_OPTIONS=detect_leaks=0` permite executar as verificações de acesso à memória e comportamento indefinido; a verificação de vazamentos deve ocorrer em outro ambiente.

## GitHub Actions

`verify.yml` executa as verificações em pushes de branches, pull requests e acionamento manual. Os testes nativos e de bindings rodam em Linux e Windows; WASM e a troca entre linguagens rodam em Linux.

`build-artifacts.yml` gera e publica os pacotes quando uma tag `v*` é enviada. A publicação é independente do workflow de verificação.
