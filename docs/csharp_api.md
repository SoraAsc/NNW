# Binding C#

O binding C# fica em `bindings/c#` e apresenta wrappers .NET sobre a API nativa. `Model`, `Trainer`, `QTable`, `QLearningAgent` e `PPOAgent` possuem recursos nativos; use `using` para garantir a liberação determinística dos handles.

## Build

O projeto usa .NET 8:

```sh
dotnet build "bindings/c#/nnw.csproj"
```

Em execução, a biblioteca nativa `nn` precisa estar disponível para a plataforma atual. O projeto copia `build/nn.so` ou `build/nn.dll` quando esses arquivos existem durante o build. Consulte `NativeNNResolver` para as regras de busca.

## Modelo, treino e predição

```csharp
using NNW.Core.NN;

using var model = Model.Create(2);
model.AddDense(4, Activation.TANH);
model.AddDense(1, Activation.SIGMOID);

var config = new TrainerConfig
{
    Epochs = 500,
    BatchSize = 4,
    Shuffle = true,
    LearningRate = 0.03f,
};
using var trainer = Trainer.Create(model, Optimizer.ADAMW,
    Loss.BinaryCrossEntropy, config);

float[,] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
float[,] targets = { { 0 }, { 1 }, { 1 }, { 0 } };
float loss = trainer.Fit(inputs, targets, update =>
    Console.WriteLine($"epoch={update.Epoch} step={update.Step} loss={update.Loss}"));

float[,] predictions = model.Predict(inputs);
```

`model.Inspect()` copia arquitetura, parâmetros, gradientes, ativações e estatísticas. `ExportParameters` e `ImportParameters` transferem apenas valores treináveis; a arquitetura precisa ser criada antes e ter a mesma ordem e quantidade de parâmetros. `Save` e `Load` persistem o modelo.

Gradiente, ativação e algumas estatísticas podem ainda não existir antes do treino ou de uma predição. Por isso `ParameterState.Gradient`, `Stats`, `GradientStats` e os estados de entrada/saída de `LayerState` são nullable.

## Q-learning

```csharp
using NNW.Core.RL;

using var agent = QLearningAgent.Create(numStates: 16, numActions: 4);
agent.SetEpsilonDecay(1.0, 0.02, 0.0002, EpsilonDecayType.Exponential);

uint action = agent.ChooseAction(state: 0);
agent.Update(state: 0, action: action, reward: 1, next_state: 1, done: true);
Console.WriteLine(agent.Telemetry.AverageReward);
```

`QTable` também pode ser criada separadamente. O agente expõe configuração da política, modo de treino, tratamento de recompensas, Q-table, telemetria, `NotifyEpisodeEnd`, `Reset`, `Save` e `Load`. O checkpoint guarda o estado tabular e a configuração, não o histórico de telemetria.

## PPO

Crie modelos actor e critic com `Model.Create`, adicione suas camadas e passe-os a `PPOAgent.Create`. O wrapper C# não tem etapa `compile`: o agente cria seus próprios otimizadores. O ciclo é `CollectStep` → interação com o ambiente → `StoreTransition` → `Train`, com bootstrap para os ambientes. `SetUpdateCallback` recebe losses, entropia, índices da atualização e snapshots de actor/critic. Passar `null` remove o callback.

## Erros e callbacks

Falhas nativas são lançadas como exceções .NET com a mensagem do canal NN, RL ou PPO apropriado. Exceções lançadas pelo callback são capturadas durante a chamada nativa e reapresentadas como falha do treino depois que o controle retorna ao managed code.

Veja exemplos em `bindings/c#/src/Examples`.

## Redes convolucionais

```csharp
using var model = Model.Create(1, 28, 28);
model.AddConv2D(8, 3, 3, Activation.RELU);
model.AddMaxPool2D(2);
model.AddFlatten();
model.AddDense(1, Activation.SIGMOID);
```

Treino e predição recebem `float[batch, features]`. Organize cada amostra por canal, linha e coluna.

Conv2D usa stride 1 e padding zero por padrão. MaxPool2D usa janelas válidas, com stride igual ao tamanho da janela. Flatten transforma a saída espacial em um vetor para Dense. `model.AddLayerNorm(epsilon)` normaliza vetores 1D com `gamma` e `beta` aprendíveis, e `model.AddDropout(rate)` aplica inverted dropout durante o treino. No trainer, `trainer.SetLrSchedule(1 /* linear */ | 2 /* cosine */, minLr)` decai o learning rate automaticamente entre épocas. Modelos CNN podem ser salvos e carregados entre as linguagens.

## GPU (opcional)

Camadas `Dense` e `Conv2D` grandes podem rodar na GPU (WebGPU). Isso exige uma biblioteca nativa
compilada com `-DNNW_ENABLE_WEBGPU=ON` (veja o README) e uma GPU. A CPU é o padrão: nada usa a
GPU até você ligá-la, e sem suporte os membros abaixo apenas informam que ela não existe. Os
modelos não mudam.

```csharp
using NNW.Core.NN;

Console.WriteLine(Gpu.IsAvailable);          // há suporte e um dispositivo utilizável?
Console.WriteLine(Gpu.DeviceName ?? "nenhum"); // nome da GPU, ou null

Gpu.IsEnabled = true;   // usar a GPU (sem efeito se não houver)
Gpu.IsEnabled = false;  // voltar à CPU
```

A variável de ambiente `NNW_GPU=1` liga a GPU na partida do processo. Apenas modelos cujas
camadas sejam `Dense`, `Conv2D` e `Flatten` com ativação elementwise usam a GPU, e só com lotes
grandes o bastante para compensar a transferência. O exemplo
`dotnet run --project bindings/c# -- gpu` mostra o estado e compara as predições da CPU e da GPU.
