# Binding para Unity

O pacote Unity está em `bindings/unity` (`com.soraasc.nnw`). As APIs ficam nos namespaces `NNW.Core.NN` e `NNW.Core.RL`; os wrappers C# usam plugins nativos por plataforma.

## Instalação e plataformas

Adicione o pacote pelo Package Manager com esta URL:

```text
https://github.com/SoraAsc/NNW.git#unity
```

Para fixar uma release, substitua `#unity` por `#upm/<tag-da-release>`. O pacote inclui os plugins nativos para Linux/Windows e os arquivos necessários para WebGL.

No desenvolvimento a partir do checkout, copie os binários compilados para `Runtime/Plugins`. Descarte os objetos nativos quando a aplicação terminar de utilizá-los.

## Rede neural

```csharp
using NNW.Core.NN;

var model = Model.Create(2);
model.AddDense(8, Activation.TANH);
model.AddDense(1, Activation.SIGMOID);

var config = new TrainerConfig
{
    Epochs = 300,
    BatchSize = 4,
    Shuffle = true,
    LearningRate = 0.03f,
};
var trainer = Trainer.Create(model, Optimizer.ADAMW,
    Loss.BinaryCrossEntropy, config);

float[,] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
float[,] targets = { { 0 }, { 1 }, { 1 }, { 0 } };
trainer.Fit(inputs, targets, update => Debug.Log(update.Loss));
float[,] predictions = model.Predict(inputs);
trainer.Dispose();
model.Dispose();
```

Descarte `Model` e `Trainer` com `Dispose`/escopo. O trainer mantém uma referência segura ao modelo enquanto vive.

## Q-learning e PPO

`QLearningAgent.Create` cria um agente tabular; `ChooseAction` seleciona ações, `Update` recebe transições e `Telemetry` expõe métricas de episódio. Configure decay de epsilon, clipping/normalização de recompensa e modo de avaliação pelos métodos da classe. `NotifyEpisodeEnd` registra término externo, `Reset` limpa a Q-table e reinicia epsilon, e `Save`/`Load` persistem agente e tabela.

`QTable` também pode ser usada sem agente. `PPOAgent.Create` recebe modelos actor/critic criados com suas camadas e um `PPOAgentConfig`. Não há etapa `compile` no wrapper Unity: o agente cria seus próprios otimizadores. O ciclo coleta ações, armazena transições e treina rollouts; `SetUpdateCallback` entrega métricas e snapshots dos modelos.

## Erros, callbacks e estado observado

Erros nativos tornam-se exceções .NET. Callbacks são síncronos, na thread que executa treino/atualização; mantenha o callback curto e evite acessar objetos Unity que exigem a main thread se o treino ocorrer em outra thread. Exceções do callback são guardadas e reapresentadas depois da operação nativa.

A API nativa pode não ter gradientes, ativações ou estatísticas disponíveis antes do treino ou da inferência. Considere esses campos ausentes ao usar `Model.Inspect()`.

No WebGL, callbacks atravessam C#, IL2CPP e JavaScript. Os testes locais cobrem o runtime C# e a ponte JavaScript com WASM real, incluindo callbacks e transferência de dados. A integração completa com IL2CPP ainda precisa ser exercitada em um build WebGL real no navegador. Antes de usar a API no player WebGL, chame `NNW.Core.NativeLibrary.Initialize()` e aguarde `NNW.Core.NativeLibrary.IsReady()` retornar `true`.

## Redes convolucionais

```csharp
using var model = Model.Create(1, 28, 28);
model.AddConv2D(8, 3, 3, Activation.RELU);
model.AddMaxPool2D(2);
model.AddFlatten();
model.AddLayerNorm(); // opcional para vetores 1D
model.AddDropout(0.2f); // opcional (ativo só no treino)
// No trainer: trainer.SetLrSchedule(2 /* cosine */, 1e-4f);
model.AddDense(1, Activation.SIGMOID);
```

Treino e predição recebem `float[batch, features]`. Organize cada amostra por canal, linha e coluna.

## GPU (opcional)

Em plataformas desktop com uma biblioteca nativa compilada com `-DNNW_ENABLE_WEBGPU=ON`, camadas
`Dense` e `Conv2D` grandes podem rodar na GPU sem mudar o código do modelo. A CPU é o padrão: a
GPU só é usada depois que você a liga. `NNW.Core.NN.Gpu` informa e controla isso:

```csharp
using NNW.Core.NN;

Debug.Log(Gpu.IsAvailable);          // há suporte e um dispositivo utilizável?
Debug.Log(Gpu.DeviceName ?? "nenhum"); // nome da GPU, ou null
Gpu.IsEnabled = true;                // usar a GPU (sem efeito se não houver)
Gpu.IsEnabled = false;               // voltar à CPU
```

No WebGL a biblioteca é a versão WebAssembly sem GPU: `Gpu.IsAvailable` retorna `false`. Veja a
[API C#](csharp_api.md#gpu-opcional) para as condições em que a GPU é usada.
