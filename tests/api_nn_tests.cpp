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
  failures += !(nn_get_layer_count(model) == 2);
  failures += !(nn_get_layer_parameter_count(model, 0) == 6);
  char name[64] = {};
  failures += !(nn_get_layer_name(model, 0, name, sizeof(name)) > 1);
  char parameter_name[32] = {};
  failures += !(nn_get_layer_parameter_name(model, 0, 0, parameter_name,
                                            sizeof(parameter_name)) > 1);
  failures += !(std::strcmp(parameter_name, "weights") == 0);
  size_t count = 0, shape[2] = {}, rank = 0;
  const float* parameter_data = nn_get_layer_parameter_data(
      model, 0, 0, &count, shape, 2, &rank);
  failures += !(parameter_data != nullptr && count == 4 && rank == 2 &&
                shape[0] == 2 && shape[1] == 2);
  float min_value = 0.0f, max_value = 0.0f, mean = 0.0f, stddev = 0.0f;
  failures += !nn_get_layer_parameter_stats(
      model, 0, 0, &min_value, &max_value, &mean, &stddev);

  // Invalid inspection requests must fail without exposing memory.
  failures += !(nn_get_layer_name(model, 99, name, sizeof(name)) == 0);
  failures += !(nn_get_layer_parameter_name(model, 0, 99, parameter_name,
                                             sizeof(parameter_name)) == 0);
  failures += !(nn_get_layer_parameter_data(model, 99, 0, &count, shape, 2,
                                            &rank) == nullptr);
  failures += !(nn_get_layer_gradient_data(model, 0, 99, &count, shape, 2,
                                           &rank) == nullptr);
  failures += !(!nn_get_layer_parameter_stats(model, 0, 99, &min_value,
                                              &max_value, &mean, &stddev));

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

  // Training must produce an addressable gradient with the same shape as
  // the corresponding parameter tensor.
  size_t gradient_count = 0, gradient_shape[2] = {}, gradient_rank = 0;
  const float* gradient_data = nn_get_layer_gradient_data(
      model, 0, 0, &gradient_count, gradient_shape, 2, &gradient_rank);
  failures += !(gradient_data != nullptr && gradient_count == 4 &&
                gradient_rank == 2 && gradient_shape[0] == 2 &&
                gradient_shape[1] == 2);
  if (gradient_data) {
    for (size_t i = 0; i < gradient_count; ++i)
      failures += !std::isfinite(gradient_data[i]);
  }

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
  const size_t spatial_shape[] = {1, 6, 6};
  NN_Model* cnn = nn_create_model_with_shape(spatial_shape, 3);
  nn_add_conv2d(cnn, 2, 3, 3, 1, 1, 0, 0, NNW_ACT_RELU);
  nn_add_max_pool2d(cnn, 2, 2, 2, 2);
  nn_add_flatten(cnn);
  nn_add_dense(cnn, 1, NNW_ACT_SIGMOID);
  failures += !(nn_get_last_error()[0] == '\0');
  float pixels[72] = {}, predictions[2] = {};
  nn_predict(cnn, pixels, 2, 36, predictions, 1);
  failures += !(nn_get_last_error()[0] == '\0');
  failures += !std::isfinite(predictions[0]);
  NN_TrainerConfig cnn_config = {1, 2, 0, 0.01f};
  NN_Trainer* cnn_trainer = nn_create_trainer(cnn, NNW_OPT_SGD, NNW_LOSS_MSE, &cnn_config);
  const float labels[2] = {0, 1};
  failures += !std::isfinite(nn_train_fit(cnn_trainer, pixels, 2, 36, labels, 1));
  failures += !(nn_get_last_error()[0] == '\0');
  nn_free_trainer(cnn_trainer);
  nn_free_model(cnn);
  return finish_tests(failures);
}
