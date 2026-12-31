#include "nn/layers/dense_layer.h"
#include "nn/layers/layer_norm_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/model_serialization.h"
#include "test_helpers.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int test_forward_normalization() {
  int failures = 0;
  LayerNormLayer ln(4, 1e-5f);
  Tensor input(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 10.0f, 20.0f, 30.0f, 40.0f}, {2, 4});
  Tensor output = ln.forward(input);

  failures += !check_shape(output.shape(), {2, 4}, "LayerNorm output shape");
  for (size_t b = 0; b < 2; ++b) {
    float mean = 0.0f;
    for (size_t i = 0; i < 4; ++i) mean += output.data()[b * 4 + i];
    mean /= 4.0f;
    float var = 0.0f;
    for (size_t i = 0; i < 4; ++i) {
      const float d = output.data()[b * 4 + i] - mean;
      var += d * d;
    }
    var /= 4.0f;
    failures += !check_close(mean, 0.0f, 1e-5f, "LayerNorm row mean is zero");
    failures += !check_close(var, 1.0f, 1e-4f, "LayerNorm row variance is one");
  }
  return failures;
}

int test_numerical_gradients() {
  int failures = 0;
  LayerNormLayer ln(4, 1e-5f);
  auto params = ln.get_parameters();
  // Non-trivial gamma/beta to test full gradient expressions.
  for (size_t i = 0; i < 4; ++i) {
    params[0].first->data()[i] = 0.5f + 0.3f * static_cast<float>(i);
    params[1].first->data()[i] = -0.2f + 0.1f * static_cast<float>(i);
  }

  Tensor input(std::vector<float>{0.2f, -1.3f, 2.1f, 0.7f, -0.5f, 0.9f, -1.1f, 1.4f}, {2, 4});
  Tensor target(std::vector<float>{0.1f, 0.2f, -0.3f, 0.4f, -0.2f, 0.5f, 0.1f, -0.6f}, {2, 4});
  MSELoss loss;

  Tensor pred = ln.forward(input);
  Tensor grad_out = loss.backward(pred, target);
  Tensor grad_in = ln.backward(grad_out, true);

  constexpr float eps = 1e-3f;
  constexpr float tol = 2e-2f;
  // Check dInput.
  for (size_t i = 0; i < input.numel(); ++i) {
    Tensor plus = input, minus = input;
    plus.data()[i] += eps;
    minus.data()[i] -= eps;
    const float num =
        (loss.forward(ln.forward(plus), target) - loss.forward(ln.forward(minus), target)) /
        (2.0f * eps);
    failures += !check_close(grad_in.data()[i], num, tol, "LayerNorm dInput gradient");
  }
  // Check dGamma and dBeta.
  for (auto &[param, grad] : params) {
    for (size_t i = 0; i < param->numel(); ++i) {
      const float orig = param->data()[i];
      param->data()[i] = orig + eps;
      const float p = loss.forward(ln.forward(input), target);
      param->data()[i] = orig - eps;
      const float m = loss.forward(ln.forward(input), target);
      param->data()[i] = orig;
      failures += !check_close(grad->data()[i], (p - m) / (2.0f * eps), tol,
                               "LayerNorm parameter gradient");
    }
  }
  return failures;
}

int test_serialization_roundtrip() {
  int failures = 0;
  Model original;
  original.add_layer(std::make_unique<DenseLayer>(4, 6, ActivationType::LINEAR));
  original.add_layer(std::make_unique<LayerNormLayer>(6, 1e-4f));
  original.add_layer(std::make_unique<DenseLayer>(6, 2, ActivationType::TANH));

  Tensor input(std::vector<float>{0.3f, -0.4f, 0.5f, 0.6f, -0.1f, 0.2f, -0.8f, 0.9f}, {2, 4});
  Tensor expected = original.forward(input);

  const std::string path = "nnw_layer_norm_roundtrip.nnw";
  nnw::serialization::save(original, std::vector<size_t>{4}, path);
  std::vector<size_t> shape;
  auto loaded = nnw::serialization::load(path, shape);
  std::remove(path.c_str());

  Tensor actual = loaded->forward(input);
  for (size_t i = 0; i < expected.numel(); ++i)
    failures += !check_close(actual.data()[i], expected.data()[i], 1e-6f,
                             "LayerNorm serialized predictions match");
  return failures;
}

} // namespace

int main() {
  int failures = 0;
  failures += test_forward_normalization();
  failures += test_numerical_gradients();
  failures += test_serialization_roundtrip();
  return finish_tests(failures);
}
