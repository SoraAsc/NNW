# API C

A API C é a fronteira ABI estável da NNW. Ela oferece handles opacos, buffers contíguos e códigos de sucesso/erro para programas C e para bindings de outras linguagens. Os headers públicos ficam em `include/api_nn.h`, `include/api_q_learning.h` e `include/api_ppo.h`.

## Build e link

Compile a biblioteca nativa pelo CMake:

```sh
cmake -S . -B build -DBUILD_EXAMPLES=OFF
cmake --build build --config Release
```

Inclua os headers e faça link com a biblioteca compartilhada `nn` produzida no diretório de build. As flags e o nome do arquivo dependem do sistema operacional.

## Rede e treino

Dados de entrada e alvo são arrays `float` contíguos, organizados por amostra:

```c
#include "api_nn.h"

NN_Model* model = nn_create_model(2);
if (!model) return 1;
nn_add_dense(model, 4, NNW_ACT_TANH);
nn_add_dense(model, 1, NNW_ACT_SIGMOID);

NN_TrainerConfig config = {
    .epochs = 500, .batch_size = 4, .shuffle = 1, .learning_rate = 0.03f,
};
NN_Trainer* trainer = nn_create_trainer(
    model, NNW_OPT_ADAMW, NNW_LOSS_BINARY_CROSS_ENTROPY, &config);
if (!trainer) { nn_free_model(model); return 1; }

const float x[] = {0, 0, 0, 1, 1, 0, 1, 1};
const float y[] = {0, 1, 1, 0};
float loss = nn_train_fit(trainer, x, 4, 2, y, 1);
nn_free_trainer(trainer);
nn_free_model(model);
```

O trainer não possui o modelo: destrua o trainer antes do modelo. `nn_predict` recebe dimensões e buffers do chamador; a saída contém `sample_count * output_dim` valores.

## Callbacks e inspeção

`nn_trainer_set_callback` chama uma função após cada atualização do treino, com loss, época, passo, handle do modelo e `user_data`. Consulte pesos, gradientes, ativações e estatísticas pelas funções `nn_get_layer_*`. Ponteiros de tensores pertencem ao modelo; copie os dados se precisar mantê-los após uma mutação ou depois do callback.

O PPO tem callback próprio (`rl_ppo_set_update_callback`) por minibatch, com métricas e handles de actor/critic. Trate os dados observados como válidos apenas durante o callback e copie o que for reter.

## Q-learning e telemetria

`api_q_learning.h` oferece Q-table independente, agente, política, decay de epsilon por passo ou episódio, modo treino/avaliação, tratamento de recompensa, telemetria e persistência. Passe `done != 0` em `rl_update_agent` ao fim de um episódio; se o ambiente terminar por parada externa, chame `rl_notify_agent_episode_end`.

As métricas são consultadas por polling: contagem, última recompensa, média, duração do último episódio e duração média. O checkpoint guarda a Q-table e a configuração do agente; a telemetria acumulada reinicia após carregar.

## Erros

NN, RL tabular e PPO têm canais independentes (`nn_get_last_error`, `rl_get_last_error`, `rl_ppo_get_last_error`). Limpe o canal antes da operação e consulte-o após uma falha ou uma função sem retorno booleano:

```c
nn_clear_last_error();
nn_add_dense(model, 0, NNW_ACT_RELU);
const char* message = nn_get_last_error();
if (message && message[0]) { /* copie message se precisar guardá-la */ }
nn_clear_last_error();
```

As mensagens pertencem à biblioteca, não devem ser liberadas e podem ser substituídas pela próxima operação do mesmo canal. Os canais são locais à thread. Exceções C++ não devem atravessar a ABI.

## Ownership

- `nn_create_model` / `nn_load_model` → `nn_free_model`.
- `nn_create_trainer` → `nn_free_trainer`; o modelo vive mais que o trainer.
- Camadas adicionais: `nn_add_layer_norm(model, epsilon)` e `nn_add_dropout(model, rate)` (ativo automaticamente durante o treino).
- Decaimento de learning rate: `nn_trainer_set_lr_schedule(trainer, NNW_LR_LINEAR | NNW_LR_COSINE, min_lr)`.
- `rl_create_agent` / `rl_load_agent` → `rl_free_agent`.
- `rl_create_qtable` / `rl_qtable_load` → `rl_free_qtable`.
- Buffers passados à API pertencem ao chamador; não libere ponteiros emprestados pelos getters de inspeção.

Veja também a [fachada C++](cpp_guide.md) e o [uso da ABI a partir de C++](cpp_api.md).

## GPU (opcional)

Quando a biblioteca é compilada com `NNW_ENABLE_WEBGPU=ON`, camadas `Dense` e `Conv2D` grandes
podem rodar na GPU. A CPU é sempre o padrão: nada usa a GPU até você ligá-la.

```c
if (nn_gpu_init() && nn_gpu_available()) {
  printf("GPU: %s\n", nn_gpu_device_name());
  nn_gpu_set_enabled(1);   /* usar a GPU */
}
nn_gpu_set_enabled(0);     /* voltar à CPU */
```

- `nn_gpu_available()` indica se há suporte e um dispositivo utilizável; `nn_gpu_device_name()`
  devolve o nome dele (string vazia se não houver). Consultar inicializa a GPU.
- `nn_gpu_enabled()` indica se a GPU está em uso; só é verdadeiro depois de `nn_gpu_set_enabled(1)`
  e se houver GPU. `NNW_GPU=1` no ambiente liga a GPU na partida do processo.
- `nn_gpu_init()` inicializa a GPU e devolve se ela está disponível. No WebAssembly essa chamada
  é assíncrona, e `nn_gpu_set_blocking` e `nn_materialize` existem para esse caso (veja o guia de
  TypeScript); em código nativo você não precisa delas.
- Sem GPU, ou em modelos com camadas sem kernel de GPU, tudo continua na CPU.

