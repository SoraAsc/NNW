# Binding para Unity

O pacote Unity está em `bindings/unity` (`com.soraasc.nnw`). As APIs ficam nos namespaces `NNW.Core.NN` e `NNW.Core.RL`; os wrappers C# usam plugins nativos por plataforma.

## Instalação e plataformas

Adicione o pacote pelo Package Manager usando o repositório NNW ou copie a pasta do pacote para `Packages`. O pacote de release já inclui as bibliotecas nativas em `Runtime/Plugins`; o Unity as importa conforme a plataforma habilitada nos arquivos `.meta`. Para WebGL, a action também inclui a ponte `.jslib`, `nn.js` e `nn.wasm`.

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

`QTable` também pode ser usada sem agente. `PPOAgent.Create` recebe modelos actor/critic compilados. O ciclo coleta ações, armazena transições e treina rollouts; `SetUpdateCallback` entrega métricas e snapshots dos modelos.

## Erros, callbacks e estado observado

Erros nativos tornam-se exceções .NET. Callbacks são síncronos, na thread que executa treino/atualização; mantenha o callback curto e evite acessar objetos Unity que exigem a main thread se o treino ocorrer em outra thread. Exceções do callback são guardadas e reapresentadas depois da operação nativa.

A API nativa pode não ter gradientes, ativações ou estatísticas disponíveis antes do treino ou da inferência. Considere esses campos ausentes ao usar `Model.Inspect()`.

No WebGL, callbacks atravessam C#, IL2CPP e JavaScript. A checagem local cobre compilação e sintaxe, mas callbacks, persistência e cópia de snapshots ainda precisam ser exercitados em um build WebGL real no navegador.
