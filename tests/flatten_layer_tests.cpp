#include "nn/layers/conv2d_layer.h"
#include "nn/layers/dense_layer.h"
#include "nn/layers/flatten_layer.h"
#include "nn/layers/max_pool2d_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/training/trainer.h"
#include "test_helpers.h"

#include <functional>
#include <stdexcept>

namespace {

template <typename Exception, typename Function> int expect_throw(Function function) {
  try {
    function();
  } catch (const Exception &) {
    return 0;
  }
  std::cerr << "FAIL: FlattenLayer accepted an invalid operation\n";
  return 1;
}

int check_shape_and_order(const std::vector<size_t> &shape) {
  FlattenLayer layer;
  Tensor input(shape);
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = static_cast<float>(i);
  const Tensor output = layer.forward(input);
  int failures = output.shape() != std::vector<size_t>{shape[0], input.numel() / shape[0]};
  Tensor upstream(output.shape());
  for (size_t i = 0; i < upstream.numel(); ++i)
    upstream.data()[i] = static_cast<float>(i) * -0.5f;
  const Tensor grad_input = layer.backward(upstream);
  failures += grad_input.shape() != shape;
  for (size_t i = 0; i < input.numel(); ++i) {
    failures +=
        !check_close(output.data()[i], input.data()[i], 0, "Flatten preserves element order");
    failures +=
        !check_close(grad_input.data()[i], upstream.data()[i], 0, "Flatten restores gradients");
  }
  input.fill(-99.0f);
  const TensorView input_view = layer.input_view(), output_view = layer.output_view();
  failures += input_view.shape() != shape || output_view.shape() != output.shape();
  failures += !check_close(input_view.data()[1], 1.0f, 0, "Flatten inspection snapshot");
  failures += !check_close(output_view.data()[1], 1.0f, 0, "Flatten output inspection");
  failures += !layer.get_parameters().empty() || !layer.parameter_names().empty();
  return failures;
}

Model make_cnn(bool pooling = false) {
  Model model;
  model.add_layer(
      std::make_unique<Conv2DLayer>(1, 2, 2, 2, nnw::Conv2DOptions{}, ActivationType::TANH));
  if (pooling)
    model.add_layer(std::make_unique<MaxPool2DLayer>());
  model.add_layer(std::make_unique<FlattenLayer>());
  // Two 2x2 maps give 8 features, or 2 features after optional 2x2 pooling.
  model.add_layer(std::make_unique<DenseLayer>(pooling ? 2 : 8, 1));
  for (const auto &layer : model.layers()) {
    for (const auto &parameter : layer->get_parameters()) {
      for (size_t i = 0; i < parameter.first->numel(); ++i)
        parameter.first->data()[i] = 0.05f * (static_cast<int>(i % 7) - 2);
    }
  }
  return model;
}

double weighted_prediction(Model &model, const Tensor &input, const Tensor &upstream) {
  const Tensor output = model.forward(input);
  double result = 0;
  for (size_t i = 0; i < output.numel(); ++i)
    result += static_cast<double>(output.data()[i]) * upstream.data()[i];
  return result;
}

int check_derivative(Tensor &variable, const Tensor &analytical,
                     const std::function<double()> &objective) {
  constexpr float epsilon = 1e-3f;
  int failures = 0;
  for (size_t i = 0; i < variable.numel(); ++i) {
    const float original = variable.data()[i];
    variable.data()[i] = original + epsilon;
    const double plus = objective();
    variable.data()[i] = original - epsilon;
    const double minus = objective();
    variable.data()[i] = original;
    const float numerical = static_cast<float>((plus - minus) / (2 * epsilon));
    failures += !check_close(analytical.data()[i], numerical, 2e-4f + 2e-3f * std::fabs(numerical),
                             "Conv2D -> Flatten -> Dense gradient");
  }
  return failures;
}

int check_cnn_gradients(bool pooling = false) {
  Model model = make_cnn(pooling);
  Tensor input({2, 1, 3, 3});
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = 0.1f * (static_cast<int>(i % 9) - 4);
  const Tensor upstream(std::vector<float>{0.3f, -0.4f}, {2, 1});
  model.forward(input);
  const Tensor grad_input = model.backward(upstream);
  const auto objective = [&] { return weighted_prediction(model, input, upstream); };
  int failures = check_derivative(input, grad_input, objective);
  for (const auto &layer : model.layers()) {
    for (const auto &parameter : layer->get_parameters()) {
      const Tensor analytical = *parameter.second;
      failures += check_derivative(*parameter.first, analytical, objective);
    }
  }
  const auto state = model.inspect_state();
  const size_t flatten_index = pooling ? 2 : 1;
  const size_t side = pooling ? 1 : 2;
  failures += state.layers[flatten_index].input.shape() != std::vector<size_t>{2, 2, side, side};
  failures += state.layers[flatten_index].output.shape() != std::vector<size_t>{2, 2 * side * side};
  failures += state.layers[flatten_index].info.parameter_count != 0;
  return failures;
}

int check_cnn_training() {
  Model model = make_cnn();
  Tensor input({8, 1, 3, 3}), target({8, 1});
  for (size_t sample = 0; sample < 8; ++sample) {
    for (size_t i = 0; i < 9; ++i) {
      const float value = 0.1f * (static_cast<int>((sample * 7 + i) % 17) - 8);
      input.data()[sample * 9 + i] = value;
      target.data()[sample] += 0.2f * value;
    }
  }
  MSELoss loss;
  AdamW optimizer(model, 0.03f, 0.9f, 0.999f, 1e-8f, 0.0f);
  TrainerConfig config;
  config.batch_size = 4;
  config.shuffle = false;
  Trainer trainer(&model, &loss, &optimizer, config);
  const float before = loss.forward(model.forward(input), target);
  for (size_t epoch = 0; epoch < 150; ++epoch)
    trainer.train_epoch(input, target);
  const float after = loss.forward(model.forward(input), target);
  if (!std::isfinite(after) || after >= before * 0.01f) {
    std::cerr << "FAIL: CNN training did not reduce loss sufficiently (" << before << " -> "
              << after << ")\n";
    return 1;
  }
  return 0;
}

int check_validation_and_reset() {
  FlattenLayer layer;
  int failures = expect_throw<std::logic_error>([&] { layer.backward(Tensor({2, 8})); });
  failures += expect_throw<std::invalid_argument>([&] { layer.forward(Tensor({8})); });
  failures += expect_throw<std::invalid_argument>([&] { layer.forward(Tensor({0, 2, 2, 2})); });
  failures += expect_throw<std::invalid_argument>([&] { layer.forward(Tensor({2, 0, 2, 2})); });
  layer.forward(Tensor({2, 2, 2, 2}));
  failures += expect_throw<std::invalid_argument>([&] { layer.backward(Tensor({4, 4})); });
  // A later forward updates the expected shape, including a different batch size.
  layer.forward(Tensor({1, 3, 2}));
  const Tensor gradient = layer.backward(Tensor({1, 6}));
  failures += gradient.shape() != std::vector<size_t>{1, 3, 2};
  layer.reset_parameters();
  failures += expect_throw<std::logic_error>([&] { layer.backward(Tensor({1, 6})); });
  failures += layer.input_view().numel() != 0 || layer.output_view().numel() != 0;
  return failures;
}

} // namespace

int main() {
  int failures = check_shape_and_order({2, 3});
  failures += check_shape_and_order({2, 3, 4});
  failures += check_shape_and_order({2, 3, 4, 5});
  failures += check_shape_and_order({1, 2, 3, 4, 5});
  failures += check_validation_and_reset();
  failures += check_cnn_gradients();
  failures += check_cnn_gradients(true);
  failures += check_cnn_training();
  return finish_tests(failures);
}
