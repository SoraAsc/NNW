# Funcionalidades

A NNW oferece redes densas e convolucionais, treinamento supervisionado, Q-learning e PPO em C/C++, Python, C#, Unity e TypeScript/JavaScript. As APIs seguem as convenções de cada linguagem e usam os mesmos algoritmos e formatos de arquivo.

| Recurso | C/C++ | Python | C# | Unity | TypeScript |
| --- | --- | --- | --- | --- | --- |
| Conv2D, MaxPool2D e Flatten | Sim | Sim | Sim | Sim | Sim |
| LayerNorm | Sim | Sim | Sim | Sim | Sim |
| Dropout | Sim | Sim | Sim | Sim | Sim |
| LR Scheduler (Linear / Cosine) | Sim | Sim | Sim | Sim | Sim |
| Redes densas e inferência em batch | Sim | Sim | Sim | Sim | Sim |
| Linear, ReLU, sigmoid, tanh e softmax | Sim | Sim | Sim | Sim | Sim |
| Treinamento com SGD e AdamW | Sim | Sim | Sim | Sim | Sim |
| Perdas MSE e binary cross-entropy | Sim | Sim | Sim | Sim | Sim |
| Inspeção de parâmetros, gradientes, ativações e estatísticas | Sim | Sim | Sim | Sim | Sim |
| Callbacks de treinamento e PPO | Sim | Sim | Sim | Sim | Sim |
| Importação/exportação de parâmetros | Sim | Sim | Sim | Sim | Sim |
| Salvar e carregar arquitetura e pesos | Sim | Sim | Sim | Sim | Sim |
| Q-table independente e Q-learning | Sim | Sim | Sim | Sim | Sim |
| Política greedy/epsilon-greedy e decay linear/exponencial | Sim | Sim | Sim | Sim | Sim |
| Tratamento de recompensas e telemetria | Sim | Sim | Sim | Sim | Sim |
| Salvar e carregar agentes Q-learning e Q-tables | Sim | Sim | Sim | Sim | Sim |
| PPO discreto, contínuo, multi-discreto e multi-binário | Sim | Sim | Sim | Sim | Sim |
| Modo de treino e avaliação dos agentes | Sim | Sim | Sim | Sim | Sim |

## Configuração inicial

O treino supervisionado usa uma época por chamada, batch de 32 amostras e learning rate de `0.001` quando essas opções não são informadas. Python e TypeScript usam AdamW por padrão; as APIs C, C# e Unity recebem o otimizador explicitamente.

Q-learning começa com learning rate `0.1`, discount factor `0.99` e epsilon `0.1`. O decay fica desativado até ser configurado.

## Usar um modelo em outra linguagem

Um arquivo de modelo contém a arquitetura, as ativações e os pesos. Carregar o arquivo reconstrói as camadas; não é necessário declarar a arquitetura novamente.

Salve o modelo treinado em Python:

```python
model.save("model.nnw")
```

Carregue em Node:

```ts
const nnw = await createNNW();
const model = nnw.loadModel("model.nnw");
console.log(model.predict([0, 1]));
model.dispose();
```

Ou em C#/Unity:

```csharp
using var model = Model.Load("model.nnw");
float[,] result = model.Predict(new float[,] { { 0, 1 } });
```

Ou em C++:

```cpp
auto model = nnw::Model::load("model.nnw");
auto result = model.predict(nnw::Tensor({0, 1}, {1, 2}));
```

Para continuar treinando, carregue o modelo e crie um trainer com o otimizador, a perda e as opções desejadas. Em Python, essa etapa usa `model.compile(...)`.

## Q-learning

O arquivo do agente guarda a Q-table, a política, a configuração de recompensas e o avanço do decay de epsilon. Uma Q-table também pode ser salva separadamente.

| Operação | Python | C#/Unity | TypeScript |
| --- | --- | --- | --- |
| Salvar modelo ou agente | `obj.save(path)` | `obj.Save(path)` | `obj.save(path)` |
| Carregar modelo | `nnw.Sequential.load(path)` | `Model.Load(path)` | `nnw.loadModel(path)` |
| Carregar agente | `nnw.QLearningAgent.load(path)` | `QLearningAgent.Load(path)` | `nnw.loadQLearningAgent(path)` |
| Carregar Q-table | `nnw.QTable.load(path)` | `QTable.Load(path)` | `nnw.loadQTable(path)` |

Em C, use `nn_save_model`/`nn_load_model`, `rl_save_agent`/`rl_load_agent` e `rl_qtable_save`/`rl_qtable_load`.

## PPO

Salve os modelos actor e critic e carregue-os na linguagem de destino. Crie o agente com o mesmo espaço de ação e as opções desejadas. As redes mantêm os pesos aprendidos. Para inferência determinística, desative o modo de treino do agente.

Arquivos de modelo guardam arquitetura e pesos. Criar um trainer ou agente inicia um novo estado de otimização; os arquivos não incluem os momentos do AdamW nem transições de um rollout em andamento.

## Navegador

No navegador, use bytes para carregar arquivos selecionados pelo usuário ou recebidos por rede:

```ts
const model = nnw.loadModel(await file.arrayBuffer());
const bytes = model.serialize();
```

Modelos, agentes Q-learning e Q-tables oferecem `serialize()` em TypeScript. Os bytes usam o mesmo formato dos arquivos salvos pelas outras linguagens.

Conv2D aceita Linear, ReLU, sigmoid e tanh. Softmax está disponível em Dense.
