#include "api_nn.h"
#include "test_helpers.h"
#include <cmath>
#include <cstring>

int main() {
  int failures = 0;

  nn_clear_last_error();
  failures += !(nn_create_model(0) == nullptr);
  failures += !(std::strstr(nn_get_last_error(), "input dimension") != nullptr);

  NN_Model* model = nn_create_model(2);
  failures += !(model != nullptr);
  nn_add_dense(model, 2, NNW_ACT_RELU);
  nn_add_dense(model, 1, NNW_ACT_SIGMOID);
  failures += !(nn_get_input_dim(model) == 2);
  failures += !(nn_get_output_dim(model) == 1);
  failures += !(nn_get_parameter_count(model) == 9);

  nn_add_dense(model, 1, static_cast<NNW_Activation>(99));
  failures += !(std::strstr(nn_get_last_error(), "activation") != nullptr);

  NN_TrainerConfig config{1, 2, 0, 0.01f};
  NN_Trainer* invalid_trainer = nn_create_trainer(
      model, static_cast<NNW_Optimizer>(99), NNW_LOSS_MSE, &config);
  failures += !(invalid_trainer == nullptr);
  failures += !(std::strstr(nn_get_last_error(), "optimizer") != nullptr);

  NN_Trainer* trainer = nn_create_trainer(
      model, NNW_OPT_SGD, NNW_LOSS_BINARY_CROSS_ENTROPY, &config);
  failures += !(trainer != nullptr);

  float inputs[] = {0.0f, 0.0f, 1.0f, 1.0f};
  float targets[] = {0.0f, 1.0f};
  const float loss = nn_train_fit(trainer, inputs, 2, 2, targets, 1);
  failures += !(loss >= 0.0f);

  float output[2] = {};
  nn_predict(model, inputs, 2, 2, output, 1);
  failures += !std::isfinite(output[0]);
  failures += !(output[0] >= 0.0f && output[0] <= 1.0f);
  failures += !std::isfinite(output[1]);
  failures += !(output[1] >= 0.0f && output[1] <= 1.0f);

  nn_predict(model, inputs, 2, 99, output, 1);
  failures += !(std::strstr(nn_get_last_error(), "dimensions") != nullptr);

  nn_free_trainer(trainer);
  nn_free_model(model);
  return finish_tests(failures);
}
