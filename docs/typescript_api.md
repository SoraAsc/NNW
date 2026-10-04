# Binding TypeScript e WebAssembly

O pacote fica em `bindings/typescript`. `createNNW()` carrega o runtime WebAssembly ESM e devolve uma instância para criar modelos, trainers e agentes. Arrays de entrada e saída são planos, em ordem por amostra (`sample-major`).

## Build e verificação

Gere os artefatos WASM na raiz do repositório; depois instale e compile o pacote:

```sh
emcmake cmake -S . -B build-wasm -DBUILD_EXAMPLES=OFF
cmake --build build-wasm --config Release

cd bindings/typescript
pnpm install
pnpm typecheck
pnpm build:full
```

`typecheck` executa `tsc --noEmit`. `build:full` compila os arquivos TypeScript e copia `build-wasm/nn_esm.mjs` e `nn_esm.wasm` para `dist/libs`.

## Rede e treino

```ts
import { createNNW } from "nnw";

const nnw = await createNNW();
const model = nnw.createModel(2)
  .addDense(4, "tanh")
  .addDense(1, "sigmoid");
const trainer = nnw.createTrainer(model, {
  optimizer: "adamw",
  loss: "binaryCrossEntropy",
  learningRate: 0.03,
  batchSize: 4,
});

const inputs = [0, 0, 0, 1, 1, 0, 1, 1];
const targets = [0, 1, 1, 0];
trainer.train(inputs, targets);
console.log(model.predict(inputs));

trainer.dispose();
model.dispose();
```

`model.inspect()` devolve cópias. Ativações e estatísticas de entrada/saída podem ser `null` antes de inferência; gradientes e estatísticas de gradiente podem ser `null` antes de treino.

## Q-learning e PPO

Use `nnw.createQLearningAgent` para Q-learning tabular ou `nnw.createQTable` para uma tabela independente. `nnw.loadQTable(path)` carrega uma tabela independente. `agent.telemetry` fornece contagem e métricas de episódio. Chame `notifyEpisodeEnd()` quando o ambiente terminar fora de uma transição marcada como terminal. Agentes salvam checkpoints em `ArrayBuffer`; tabelas independentes usam `save(path)`/`loadQTable(path)` no filesystem disponível ao runtime. Sempre chame `dispose()` nos objetos nativos.

PPO usa modelos actor/critic, `collectStep`, `storeTransition` e `train`. `setUpdateCallback` entrega losses, entropia, época/passo e snapshots copiados; passar `undefined` remove o callback. A build WASM do projeto exporta `addFunction` e `removeFunction` para suportar callbacks.

## Erros e limites do runtime

Erros nativos são convertidos em `Error` com a mensagem do canal NN, RL ou PPO. Exceções lançadas em callbacks são guardadas e reapresentadas após `train`, pois não podem atravessar diretamente a fronteira WASM/C++.

Salvar por caminho depende do filesystem configurado pelo runtime WASM/host. Em browser, configure um filesystem apropriado ou use os checkpoints em memória da API. Callback, persistência e cópia de snapshots devem também ser verificados no runtime final (browser/Node), não apenas pelo compilador.
