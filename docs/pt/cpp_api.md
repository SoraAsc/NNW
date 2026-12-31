# API nativa para C++

A entrada nativa da NNW está em [`include/api_nn.h`](../include/api_nn.h). Embora a
interface use tipos C (`NN_Model*` e `NN_Trainer*`), ela pode ser usada diretamente
em C++ e é a mesma base usada pelos bindings.

## Modelo mínimo

```cpp
#include "api_nn.h"

int main() {
  NN_Model* model = nn_create_model(2);
  if (!model) return 1;

  nn_add_dense(model, 4, NNW_ACT_RELU);
  nn_add_dense(model, 1, NNW_ACT_SIGMOID);

  // ... treino e predição ...
  nn_free_model(model);
}
```

`nn_create_model` cria um modelo vazio. Cada chamada a `nn_add_dense` adiciona uma
camada e atualiza a dimensão de saída. As funções de criação retornam ponteiros
possuídos pelo chamador: todo modelo deve terminar com `nn_free_model`.

## Treinamento supervisionado

```cpp
NN_TrainerConfig config{
  .epochs = 500,
  .batch_size = 4,
  .shuffle = 1,
  .learning_rate = 0.01f,
};

NN_Trainer* trainer = nn_create_trainer(
    model, NNW_OPT_ADAMW, NNW_LOSS_BINARY_CROSS_ENTROPY, &config);

float inputs[] = {0, 0, 0, 1, 1, 0, 1, 1}; // 4 amostras, 2 entradas
float targets[] = {0, 1, 1, 0};            // 4 amostras, 1 saída

float loss = nn_train_fit(
    trainer, inputs, 4, 2, targets, 1);

nn_free_trainer(trainer);
```

Os dados são armazenados de forma contígua, em ordem sample-major:

- `inputs`: `n_samples * x_dim` valores;
- `targets`: `n_samples * y_dim` valores;
- `nn_train_fit` recebe as dimensões explicitamente para validar o lote.

O trainer não assume ownership do modelo. Portanto, o modelo deve permanecer vivo
até o trainer ser destruído.

Losses disponíveis atualmente:

- `NNW_LOSS_MSE`;
- `NNW_LOSS_BINARY_CROSS_ENTROPY`.

Otimizadores disponíveis:

- `NNW_OPT_SGD`;
- `NNW_OPT_ADAMW`.

Use BCE com uma saída sigmoid para classificação binária. Para regressão, use MSE
e normalmente uma saída linear.

## Predição

```cpp
float inputs[] = {0, 0, 1, 1}; // 2 amostras com 2 entradas
float outputs[2]{};

nn_predict(model, inputs, 2, 2, outputs, 1);
```

`nn_predict` escreve em um buffer fornecido pelo chamador. O buffer precisa ter
`n_samples * y_dim` elementos, e `y_dim` deve corresponder à saída do modelo.

## Erros

As funções da API C não lançam exceções através da fronteira C. Após uma operação
que pode falhar, consulte a mensagem:

```cpp
nn_add_dense(model, 0, NNW_ACT_RELU);
const char* error = nn_get_last_error();
if (error && error[0]) {
  // registrar ou exibir error
}
nn_clear_last_error();
```

`nn_get_last_error` retorna uma string mantida internamente pela biblioteca. Não
libere esse ponteiro e copie a mensagem se precisar mantê-la por mais tempo.

## Inspeção do modelo

A API permite consultar camadas, parâmetros, gradientes e estatísticas sem assumir
ownership da memória:

```cpp
size_t layers = nn_get_layer_count(model);
size_t count = 0;
size_t shape[2]{};
size_t rank = 0;

const float* weights = nn_get_layer_parameter_data(
    model, 0, 0, &count, shape, 2, &rank);

// weights aponta para a memória interna do modelo.
// Não use free/delete e copie os valores se precisar mantê-los.
```

Para camadas densas, os parâmetros são normalmente `weights` e `bias`. Use
`nn_get_layer_parameter_name` para não depender da posição. Os gradientes ficam
disponíveis após uma operação de treino através de
`nn_get_layer_gradient_data`.

Os ponteiros retornados permanecem válidos enquanto o modelo não for modificado
nem destruído. Depois de `nn_add_dense`, `nn_reset_parameters`, importação de
parâmetros ou destruição do modelo, consulte os dados novamente.

## Importação e exportação

```cpp
size_t count = nn_get_parameter_count(model);
std::vector<float> parameters(count);

nn_export_parameters(model, parameters.data(), parameters.size());
// ... salvar parameters ...
nn_import_parameters(model, parameters.data(), parameters.size());
```

A arquitetura deve estar criada antes da importação e a quantidade de valores
precisa ser exatamente igual. A importação não reconstrói camadas.

## Regras de ownership

- `nn_create_model` → `nn_free_model`;
- `nn_create_trainer` → `nn_free_trainer`;
- o trainer usa o modelo, mas não o destrói;
- buffers de entrada e saída pertencem ao usuário;
- ponteiros de parâmetros e gradientes pertencem ao modelo e não devem ser liberados.

Os exemplos C++ compartilhados ficam em [`examples/cpp/nnw_examples.cpp`](../examples/cpp/nnw_examples.cpp).
Execute `just example cpp` para selecionar um cenário interativamente, ou passe
o cenário diretamente como segundo argumento, por exemplo `just example cpp ppo`.
