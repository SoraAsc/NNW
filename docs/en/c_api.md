# C API

[Português](../pt/c_api.md) | **English**

Public headers: [`include/api_nn.h`](../../include/api_nn.h), [`include/api_ppo.h`](../../include/api_ppo.h), [`include/api_q_learning.h`](../../include/api_q_learning.h).

## Minimal Example

```c
#include "api_nn.h"

NN_Model *model = nn_create_model(2);
nn_add_dense(model, 16, NNW_ACT_RELU);
nn_add_layer_norm(model, 1e-5f);
nn_add_dropout(model, 0.2f);
nn_add_dense(model, 1, NNW_ACT_SIGMOID);

NN_TrainerConfig cfg = {.epochs = 100, .batch_size = 4, .shuffle = 1, .learning_rate = 0.01f};
NN_Trainer *trainer = nn_create_trainer(model, NNW_OPT_ADAMW, NNW_LOSS_BCE, &cfg);
nn_trainer_set_lr_schedule(trainer, NNW_LR_COSINE, 1e-4f);

nn_train(trainer, x, y, samples);
nn_predict(model, x, out, samples);

nn_free_trainer(trainer);
nn_free_model(model);
```

## Notes

- Always free trainers before freeing the model they reference (`nn_free_trainer` → `nn_free_model`).
- Check errors via `nn_get_last_error()` and clear with `nn_clear_last_error()`.
- Enable GPU acceleration with `nn_gpu_set_enabled(1)` (check with `nn_gpu_available()`).
