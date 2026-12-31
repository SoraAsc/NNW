# TypeScript e JavaScript

A NNW funciona em Node.js e no navegador através de WebAssembly. Use importação ESM. Os arrays são planos e agrupados por amostra.

## Build

Na raiz do repositório:

```sh
just typescript-full
```

Para executar os testes:

```sh
just typescript-test
```

## Criar e treinar uma rede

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
for (let epoch = 0; epoch < 500; ++epoch) {
  trainer.train(inputs, targets);
}
console.log(model.predict(inputs));

model.save("xor.nnw");
trainer.dispose();
model.dispose();
```

No Node, `save(path)` grava o arquivo no disco. O diretório de destino deve existir.

## Carregar e continuar treinando

```ts
const model = nnw.loadModel("xor.nnw");
console.log(model.predict([0, 1]));

const trainer = nnw.createTrainer(model, {
  optimizer: "adamw",
  learningRate: 0.01,
});
trainer.train(inputs, targets);
model.save("xor-updated.nnw");
trainer.dispose();
model.dispose();
```

Os arquivos de modelo são compartilhados com C/C++, Python, C# e Unity. A carga reconstrói a arquitetura e recupera os pesos.

No navegador, carregue bytes de um arquivo ou resposta HTTP:

```ts
const response = await fetch("/models/xor.nnw");
const model = nnw.loadModel(await response.arrayBuffer());
const bytes = model.serialize();
```

`serialize()` devolve um `Uint8Array` que pode ser enviado ao servidor, armazenado ou baixado como arquivo.

## Inspeção e callbacks

`model.inspect()` devolve cópias dos parâmetros, gradientes, ativações e estatísticas. Os dados de entrada/saída podem ser `null` antes da primeira inferência.

```ts
trainer.train(inputs, targets, (update) => {
  console.log(update.loss, update.state.totalParameters);
});
```

## Q-learning

```ts
const agent = nnw.createQLearningAgent({ states: 16, actions: 4 });
agent.setEpsilonDecay(1, 0.02, 0.0002, "exponential", "episode");
const action = agent.chooseAction(0);
agent.update(0, action, 1, 1, true);
console.log(agent.telemetry.averageReward);
agent.save("agent.nnw");
agent.dispose();

const restored = nnw.loadQLearningAgent("agent.nnw");
restored.training = false;
console.log(restored.chooseAction(0));
restored.dispose();
```

O arquivo guarda a Q-table, a política, as configurações e o avanço do decay de epsilon. Use `notifyEpisodeEnd()` para encerramentos externos ao passo terminal. `createQTable` e `loadQTable` atendem tabelas independentes.

Modelos, agentes e Q-tables aceitam arquivos ou bytes na carga e oferecem `serialize()`. Para transferir entre linguagens, use `save`/`serialize` e o carregador correspondente.

## PPO

Crie redes actor e critic e passe-as a `nnw.createPPOAgent`. O ciclo é `collectStep` → interação com o ambiente → `storeTransition` → `train`. São suportados os espaços `discrete`, `continuous`, `multiDiscrete` e `multiBinary`.

`setUpdateCallback` recebe losses, entropia, época/passo e snapshots das redes. Passe `undefined` para remover o callback. `agent.training = false` habilita avaliação determinística.

Para transferir uma política treinada, salve actor e critic com `save` e carregue-os com `loadModel` na aplicação de destino.

## Recursos e erros

Descarte trainers e agentes antes dos modelos que eles utilizam. Chame `dispose()` quando terminar. Erros são lançados como `Error`; exceções de callbacks são reapresentadas depois da chamada de treinamento.

## Redes convolucionais

```ts
const model = nnw.createModel([1, 28, 28])
  .addConv2D(8, 3, 3, {}, "relu")
  .addMaxPool2D(2).addFlatten().addDense(1, "sigmoid");
```

Passe os dados como um vetor contínuo, na ordem `[batch, canais, altura, largura]`.

Conv2D usa stride 1 e padding zero por padrão. MaxPool2D usa janelas válidas, com stride igual ao tamanho da janela. Flatten transforma a saída espacial em um vetor para Dense. `model.addLayerNorm(epsilon)` normaliza vetores 1D com `gamma` e `beta` aprendíveis, e `model.addDropout(rate)` aplica inverted dropout durante o treino. No trainer, `trainer.setLrSchedule("linear" | "cosine", minLr)` decai o learning rate automaticamente entre épocas. Modelos CNN podem ser salvos e carregados entre as linguagens.

## GPU no navegador (opcional)

Em navegadores com WebGPU, camadas `Dense` e `Conv2D` podem rodar na GPU, com o mesmo resultado
numérico da CPU (dentro da precisão de ponto flutuante). A CPU é o padrão: `createNNW()` sem
opções carrega o build de CPU, com a API síncrona de sempre. A GPU usa um segundo binário
WebAssembly, o `nn_gpu_esm`, gerado por `just wasm-gpu` (CMake com `-DNNW_ENABLE_WEBGPU=ON` e a
porta `emdawnwebgpu` do Emscripten). Ele precisa de WebGPU e de JSPI (Chrome e Edge recentes).

```ts
import { createNNW } from "nnw";

const nnw = await createNNW({ gpu: "auto" }); // "off" (padrão), "auto" ou "require"
console.log(nnw.gpu); // { enabled: true, device: "nvidia ampere", build: true }

const model = nnw
  .createModel([2, 42, 42])
  .addConv2D(32, 5, 5, { strideHeight: 2, strideWidth: 2 }, "relu")
  .addFlatten()
  .addDense(10, "linear");
const output = await model.predictAsync(input);
```

- `"off"` mantém tudo na CPU. `"auto"` pede a GPU e cai para a CPU quando o navegador não a
  oferece (por exemplo, no Node). `"require"` falha com uma mensagem clara quando não há GPU.
- Esperar a GPU suspende o módulo WebAssembly, por isso numa instância com GPU (`gpu.build`)
  `predict`, `NeuralNetworkTrainer.train`, `PPOAgent.collectStep` e `PPOAgent.train` só existem na
  forma assíncrona: `predictAsync`, `trainAsync`, `collectStepAsync` e `trainAsync`. Chamar a versão
  síncrona lança um erro explicando isso. Numa instância de CPU as versões assíncronas se comportam
  exatamente como as síncronas, então o mesmo código serve para os dois casos.
- As chamadas de uma instância são serializadas. Depois de `predictAsync` ou `trainAsync`, use
  `await model.inspectAsync()` para ver as ativações; `inspect()` só enxerga os dados já copiados
  para a CPU.
- `nnw.setGpuEnabled(false)` volta aos kernels de CPU em tempo de execução.
- Modelos com camadas sem kernel de GPU (como `MaxPool2D`) e lotes pequenos continuam na CPU.

O exemplo `examples/webgpu/index.html` roda uma rede convolucional na CPU e na GPU do seu
navegador e compara os resultados.
