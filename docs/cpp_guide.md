# API C++ recomendada

Para uso direto em C++, a NNW oferece uma fachada moderna em
`include/nnw/nnw.h`. Ela reutiliza o mesmo `Model`, `Trainer`, `Tensor`, losses e
optimizers do núcleo. A API C documentada em `cpp_api.md` continua existindo para
bindings e interoperabilidade.

## Caminho guiado

```cpp
#include "nnw/nnw.h"

auto model = nnw::sequential()
    .input(2)
    .dense(4, nnw::ActivationType::TANH)
    .dense(1, nnw::ActivationType::SIGMOID)
    .build();

model.compile(nnw::AdamW{0.03f}, nnw::BinaryCrossEntropy{},
              nnw::FitOptions{500, 4, true});

nnw::Tensor x({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
nnw::Tensor y({0, 1, 1, 0}, {4, 1});
model.fit(x, y);
auto predictions = model.predict(x);
```

## Caminho avançado

Quando o usuário precisa controlar a construção passo a passo:

```cpp
nnw::Model model(2);
model.add_dense(4, nnw::ActivationType::RELU)
     .add_dense(1, nnw::ActivationType::SIGMOID);
model.compile(nnw::OptimizerType::SGD,
              nnw::LossType::BINARY_CROSS_ENTROPY, 0.1f);
```

Para acompanhar o treino, registre um callback depois de `compile`:

```cpp
model.on_update([](const TrainingUpdate& update) {
  std::cout << "epoch=" << update.epoch
            << " loss=" << update.loss << '\n';
});
```

O callback é chamado durante o treino. As views presentes no estado da atualização
só devem ser usadas enquanto o callback estiver executando.

O modelo também permite consultar a arquitetura e o estado observado:

```cpp
auto info = model.inspect();
auto state = model.inspect_state();
```

Os dois caminhos produzem o mesmo tipo `nnw::Model` e podem ser misturados com
`nnw::Tensor` e com o Inspector.

## Convoluções e camadas densas

Informe o formato de uma amostra, sem o eixo do lote. Para uma entrada espacial,
use `{canais, altura, largura}`:

```cpp
auto model = nnw::sequential()
    .input({1, 28, 28})
    .conv2d(8, 3, 3, nnw::Conv2DOptions{}, nnw::Activation::RELU)
    .max_pool2d(2, 2)
    .flatten()
    .dense(1, nnw::Activation::SIGMOID)
    .build();

model.compile(nnw::AdamW{0.001f}, nnw::BinaryCrossEntropy{});
nnw::Tensor inputs({4, 1, 28, 28});
nnw::Tensor targets({4, 1});
// Preencha inputs e targets com os dados antes de treinar.
model.fit(inputs, targets);
model.save("model.nnw");

auto restored = nnw::Model::load("model.nnw");
auto predictions = restored.predict(inputs);
```

`Flatten` preserva a ordem dos elementos e transforma os mapas da convolução em
um vetor por amostra. A construção rejeita uma camada densa ligada diretamente
a uma saída espacial. A forma passo a passo usa `nnw::Model({1, 28, 28})`,
`add_conv2d`, `add_max_pool2d`, `add_flatten`, `add_layer_norm`, `add_dropout` e `add_dense`.

`max_pool2d(2, 2)` escolhe o maior valor de cada janela `2×2`, com stride `2×2`.
Para outro passo, use `max_pool2d(altura, largura, stride_altura, stride_largura)`.
O pooling preserva os canais, não tem parâmetros treináveis e usa apenas janelas
completas, sem padding. Dimensões que não completam uma janela na borda são
descartadas. Empates escolhem o primeiro máximo na ordem das linhas; no backward,
contribuições de janelas sobrepostas são somadas na posição escolhida.

`input_shape()` e `output_shape()` retornam os formatos sem o lote;
`input_dim()` e `output_dim()` retornam a quantidade de elementos por amostra.
O arquivo salvo preserva a arquitetura e os parâmetros. Para continuar o treino
de um modelo carregado, chame `compile` antes de `fit`.

## Reinforcement learning

A fachada `nnw::Model` foca na rede supervisionada. Para RL nativo, os headers
do núcleo oferecem `QLearningAgent`, `QTable`, `ActorCriticPolicy` e `PPOAgent`.
Essas classes usam `Tensor` e tipos do núcleo; o [guia da API C](c_api.md)
documenta a superfície estável usada pelos bindings.

```cpp
#include <iostream>
#include "rl/tabular/q_learning_agent.h"

QLearningAgent agent(16, 4, 0.1f, 0.99f);
const size_t action = agent.choose_action(0);
agent.update(0, action, 1.0f, 1, true);
std::cout << agent.get_average_reward() << '\n';
```

O estado de treino e a telemetria pertencem ao agente. Chame
`notify_episode_end()` se o episódio terminar sem uma transição `done`. Para
supervisionado e PPO, callbacks são síncronos; os dados de estado entregues como
views devem ser copiados se forem usados depois do callback. A fachada lança
exceções C++; a ABI C registra erros nos canais descritos no guia da API C.

## Formato dos dados

Para treinamento supervisionado com entradas vetoriais, use tensores batched:

- entrada: `{batch, input_dim}`;
- alvo: `{batch, output_dim}`.

Para entradas espaciais, a entrada é `{batch, canais, altura, largura}`. O alvo
deve seguir `{batch, ...output_shape()}`: pode ser um vetor após uma camada densa
ou um tensor espacial quando a última camada é uma convolução.

O número de amostras precisa ser igual nos dois tensores. Para classificação
binária, use uma saída sigmoid e `BINARY_CROSS_ENTROPY`; para regressão, use uma
saída linear e `MSE`.
