#include "nn/layers/dense_layer.h"
#include "nn/loss/mse_loss.h"
#include "test_helpers.h"

#include <stdexcept>
#include <vector>

namespace {

int check_dense_gradients(ActivationType activation, const char *label) {
  int failures = 0;
  DenseLayer layer(3, 2, activation);
  MSELoss loss;

  Tensor input(std::vector<float>{0.2f, -0.4f, 0.5f, 0.7f, 0.3f, -0.6f}, {2, 3});
  Tensor target(std::vector<float>{0.1f, 0.8f, -0.2f, 0.4f}, {2, 2});

  Tensor prediction = layer.forward(input);
  Tensor analytical = loss.backward(prediction, target);
  Tensor grad_input = layer.backward(analytical, true);

  failures += !check_shape(grad_input.shape(), input.shape(), "Dense grad_input shape");

  constexpr float eps = 1e-3f;
  constexpr float tolerance = 2e-2f;
  for (auto &[parameter, gradient] : layer.get_parameters()) {
    for (size_t i = 0; i < parameter->numel(); ++i) {
      const float original = parameter->data()[i];
      parameter->data()[i] = original + eps;
      const float plus = loss.forward(layer.forward(input), target);
      parameter->data()[i] = original - eps;
      const float minus = loss.forward(layer.forward(input), target);
      parameter->data()[i] = original;
      failures +=
          !check_close(gradient->data()[i], (plus - minus) / (2.0f * eps), tolerance, label);
    }
  }

  return failures;
}

int test_dense_shapes_and_lifecycle() {
  int failures = 0;
  DenseLayer layer(3, 2, ActivationType::LINEAR);

  failures += !check_shape(layer.infer_output_shape({3}), {2}, "Dense infer_output_shape");
  failures += !check_throws<std::invalid_argument>(
      [&]() { (void)layer.infer_output_shape({2}); },
      "Dense infer_output_shape rejects mismatched feature count");

  Tensor input(std::vector<float>{1.0f, -1.0f, 0.5f}, {1, 3});
  Tensor target(std::vector<float>{0.5f, -0.5f}, {1, 2});
  MSELoss loss;

  Tensor pred = layer.forward(input);
  Tensor grad_out = loss.backward(pred, target);
  Tensor skipped = layer.backward(grad_out, false);
  failures += !check_true(skipped.numel() == 0, "Dense backward skips input grad when false");

  // Save a copy of weights, run SGD update, and verify parameters moved.
  auto params = layer.get_parameters();
  const float weight_before = params[0].first->data()[0];
  const float grad_w0 = params[0].second->data()[0];
  layer.update(0.1f);
  failures += !check_close(params[0].first->data()[0], weight_before - 0.1f * grad_w0, 1e-6f,
                           "Dense SGD update");

  layer.zero_grad();
  for (auto &[parameter, gradient] : params) {
    (void)parameter;
    for (size_t i = 0; i < gradient->numel(); ++i) {
      failures += !check_close(gradient->data()[i], 0.0f, 0.0f, "Dense zero_grad clears buffer");
    }
  }

  return failures;
}

} // namespace

int main() {
  int failures = 0;
  failures += check_dense_gradients(ActivationType::LINEAR, "Dense LINEAR gradient");
  failures += check_dense_gradients(ActivationType::SIGMOID, "Dense SIGMOID gradient");
  failures += check_dense_gradients(ActivationType::TANH, "Dense TANH gradient");
  failures += test_dense_shapes_and_lifecycle();
  return finish_tests(failures);
}
