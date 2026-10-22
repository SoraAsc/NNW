#include "nn/layers/conv2d_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/training/optimizer/sgd_optimizer.h"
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
  std::cerr << "FAIL: Conv2DLayer accepted an invalid operation\n";
  return 1;
}

void initialize_parameters(Layer &layer) {
  const auto parameters = layer.get_parameters();
  for (size_t i = 0; i < parameters[0].first->numel(); ++i)
    parameters[0].first->data()[i] = 0.03f * (static_cast<int>(i % 7) - 3);
  for (size_t i = 0; i < parameters[1].first->numel(); ++i)
    parameters[1].first->data()[i] = i % 2 == 0 ? 0.3f : -0.3f;
}

double weighted_output(const Tensor &output, const Tensor &upstream) {
  double result = 0.0;
  for (size_t i = 0; i < output.numel(); ++i)
    result += static_cast<double>(output.data()[i]) * upstream.data()[i];
  return result;
}

// Central differences validate the derivatives independently of the matrix/folding implementation.
int check_derivative(Tensor &variable, const Tensor &analytical,
                     const std::function<double()> &objective, const char *message) {
  int failures = 0;
  constexpr float epsilon = 1e-3f;
  for (size_t i = 0; i < variable.numel(); ++i) {
    const float original = variable.data()[i];
    variable.data()[i] = original + epsilon;
    const double plus = objective();
    variable.data()[i] = original - epsilon;
    const double minus = objective();
    variable.data()[i] = original;
    const float numerical = static_cast<float>((plus - minus) / (2 * epsilon));
    failures += !check_close(analytical.data()[i], numerical, 2e-4f + 2e-3f * std::fabs(numerical),
                             message);
  }
  return failures;
}

int check_gradients(ActivationType activation, const nnw::Conv2DOptions &options,
                    size_t kernel_height = 2, size_t kernel_width = 3) {
  Conv2DLayer layer(2, 2, kernel_height, kernel_width, options, activation);
  initialize_parameters(layer);
  Tensor input({2, 2, 3, 4});
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = 0.05f * (static_cast<int>(i % 11) - 5);
  const Tensor output = layer.forward(input);
  Tensor upstream(output.shape());
  for (size_t i = 0; i < upstream.numel(); ++i)
    upstream.data()[i] = 0.1f * (static_cast<int>(i % 9) - 4);

  // A backward pass replaces stale gradients rather than accumulating across calls.
  for (const auto &parameter : layer.get_parameters())
    parameter.second->fill(99.0f);
  const Tensor grad_input = layer.backward(upstream);
  int failures = grad_input.shape() != input.shape();
  const auto objective = [&] { return weighted_output(layer.forward(input), upstream); };
  for (const auto &parameter : layer.get_parameters()) {
    const Tensor analytical = *parameter.second;
    failures +=
        check_derivative(*parameter.first, analytical, objective, "Conv2D parameter gradient");
  }
  failures += check_derivative(input, grad_input, objective, "Conv2D input gradient");
  return failures;
}

int check_stacked_layers() {
  Model model;
  model.add_layer(
      std::make_unique<Conv2DLayer>(1, 2, 2, 2, nnw::Conv2DOptions{}, ActivationType::TANH));
  model.add_layer(std::make_unique<Conv2DLayer>(2, 1, 1, 1));
  for (const auto &layer : model.layers())
    initialize_parameters(*layer);
  Tensor input({2, 1, 3, 4});
  input.fill(0.2f);
  const Tensor output = model.forward(input);
  Tensor upstream(output.shape());
  upstream.fill(0.3f);
  const Tensor grad_input = model.backward(upstream);
  const auto objective = [&] { return weighted_output(model.forward(input), upstream); };
  int failures = check_derivative(input, grad_input, objective, "Stacked Conv2D input gradient");
  for (const auto &layer : model.layers()) {
    for (const auto &parameter : layer->get_parameters()) {
      const Tensor analytical = *parameter.second;
      failures += check_derivative(*parameter.first, analytical, objective,
                                   "Stacked Conv2D parameter gradient");
    }
  }
  const auto state = model.inspect_state();
  if (state.layers.size() != 2 || state.layers[0].input.shape() != input.shape() ||
      state.layers[1].output.shape() != output.shape()) {
    std::cerr << "FAIL: Conv2D model inspection\n";
    ++failures;
  }
  return failures;
}

int check_training(bool use_adamw) {
  Model model;
  model.add_layer(std::make_unique<Conv2DLayer>(1, 1, 2, 2));
  for (const auto &parameter : model.layers()[0]->get_parameters())
    parameter.first->zero();
  Tensor input({4, 1, 3, 4});
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = 0.15f * (static_cast<int>(i % 13) - 6);
  const Tensor teacher_weights(std::vector<float>{0.2f, -0.1f, 0.4f, 0.3f}, {1, 1, 2, 2});
  const Tensor teacher_bias(std::vector<float>{-0.2f}, {1});
  const Tensor target = nnw::conv2d(input, teacher_weights, teacher_bias);
  MSELoss loss;
  std::unique_ptr<Optimizer> optimizer;
  if (use_adamw)
    optimizer = std::make_unique<AdamW>(model, 0.03f, 0.9f, 0.999f, 1e-8f, 0.0f);
  else
    optimizer = std::make_unique<SGD>(model, 0.1f);
  TrainerConfig config;
  config.batch_size = 2;
  config.shuffle = false;
  Trainer trainer(&model, &loss, optimizer.get(), config);
  const float before = loss.forward(model.forward(input), target);
  for (size_t epoch = 0; epoch < 100; ++epoch)
    trainer.train_epoch(input, target);
  const float after = loss.forward(model.forward(input), target);
  if (!std::isfinite(after) || after >= before * 0.01f) {
    std::cerr << "FAIL: Conv2D training did not reduce loss sufficiently (" << before << " -> "
              << after << ")\n";
    return 1;
  }
  return 0;
}

int check_state_and_validation() {
  Conv2DLayer layer(1, 1, 2, 2);
  Tensor input({1, 1, 3, 3}), upstream({1, 1, 2, 2});
  int failures = expect_throw<std::logic_error>([&] { layer.backward(upstream); });
  failures += expect_throw<std::invalid_argument>([] { Conv2DLayer invalid(0, 1, 2, 2); });
  failures += expect_throw<std::invalid_argument>([] { Conv2DLayer invalid(1, 1, 0, 2); });
  failures += expect_throw<std::invalid_argument>(
      [] { Conv2DLayer invalid(1, 1, 2, 2, nnw::Conv2DOptions{0, 1, 0, 0}); });
  failures += expect_throw<std::invalid_argument>(
      [] { Conv2DLayer invalid(1, 1, 2, 2, {}, ActivationType::SOFTMAX); });
  initialize_parameters(layer);
  input.fill(0.2f);
  upstream.fill(1.0f);
  layer.forward(input);
  failures += expect_throw<std::invalid_argument>([&] { layer.backward(Tensor({1, 1, 1, 1})); });
  layer.backward(upstream);
  const auto parameters = layer.get_parameters();
  const Tensor original = *parameters[0].first;
  const Tensor gradient = *parameters[0].second;
  layer.update(0.1f);
  for (size_t i = 0; i < original.numel(); ++i)
    failures +=
        !check_close(parameters[0].first->data()[i], original.data()[i] - 0.1f * gradient.data()[i],
                     1e-6f, "Conv2D SGD update");
  layer.zero_grad();
  for (const auto &parameter : parameters)
    for (size_t i = 0; i < parameter.second->numel(); ++i)
      failures += !check_close(parameter.second->data()[i], 0.0f, 0.0f, "Conv2D zero gradients");
  layer.reset_parameters();
  failures += expect_throw<std::logic_error>([&] { layer.backward(upstream); });
  if (layer.input_view().numel() != 0 || layer.output_view().numel() != 0)
    ++failures;
  return failures;
}

} // namespace

int main() {
  int failures = 0;
  for (ActivationType activation : {ActivationType::LINEAR, ActivationType::RELU,
                                    ActivationType::SIGMOID, ActivationType::TANH})
    failures += check_gradients(activation, {});
  failures += check_gradients(ActivationType::TANH, {2, 2, 1, 2});
  failures += check_gradients(ActivationType::LINEAR, {1, 1, 2, 3});
  failures += check_gradients(ActivationType::LINEAR, {3, 4, 0, 0}, 1, 1);
  failures += check_gradients(ActivationType::TANH, {}, 1, 1);
  failures += check_stacked_layers();
  failures += check_training(false);
  failures += check_training(true);
  failures += check_state_and_validation();
  return finish_tests(failures);
}
