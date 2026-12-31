#include "nn/activation/activation.h"
#include "test_helpers.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

int test_relu() {
  int failures = 0;
  auto relu = create_activation(ActivationType::RELU);

  Tensor values(std::vector<float>{-2.0f, -0.5f, 0.0f, 1.5f, 3.0f}, {1, 5});
  relu->forward(values);
  failures += !check_close(values.data()[0], 0.0f, 1e-6f, "ReLU negative");
  failures += !check_close(values.data()[2], 0.0f, 1e-6f, "ReLU zero");
  failures += !check_close(values.data()[4], 3.0f, 1e-6f, "ReLU positive");

  Tensor grad(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, {1, 5});
  relu->backward(grad, values);
  failures += !check_close(grad.data()[0], 0.0f, 1e-6f, "ReLU backward negative");
  failures += !check_close(grad.data()[2], 0.0f, 1e-6f, "ReLU backward zero");
  failures += !check_close(grad.data()[3], 4.0f, 1e-6f, "ReLU backward positive");
  failures += !check_close(grad.data()[4], 5.0f, 1e-6f, "ReLU backward tail positive");
  return failures;
}

int test_sigmoid() {
  int failures = 0;
  auto sigmoid = create_activation(ActivationType::SIGMOID);

  Tensor values(std::vector<float>{-2.0f, 0.0f, 2.0f, 4.0f, -4.0f}, {1, 5});
  sigmoid->forward(values);
  failures += !check_close(values.data()[1], 0.5f, 1e-6f, "Sigmoid(0)");
  failures += !check_close(values.data()[0] + values.data()[2], 1.0f, 1e-6f, "Sigmoid symmetry");

  Tensor grad(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, {1, 5});
  sigmoid->backward(grad, values);
  for (size_t i = 0; i < values.numel(); ++i) {
    const float expected = values.data()[i] * (1.0f - values.data()[i]);
    failures += !check_close(grad.data()[i], expected, 1e-6f, "Sigmoid backward");
  }

  // Sweep SIMD + tail accuracy across [-20, 20] and extreme underflow.
  std::vector<float> sweep;
  for (int i = -200; i <= 200; ++i) sweep.push_back(static_cast<float>(i) * 0.1f);
  sweep.push_back(-100.0f);
  Tensor curve(sweep, {1, sweep.size()});
  sigmoid->forward(curve);
  float worst = 0.0f;
  for (size_t i = 0; i < sweep.size(); ++i) {
    const float ref = 1.0f / (1.0f + std::exp(-sweep[i]));
    worst = std::max(worst, std::fabs(curve.data()[i] - ref));
  }
  failures += !check_close(worst, 0.0f, 1e-6f, "Sigmoid SIMD accuracy");
  return failures;
}

int test_softmax() {
  int failures = 0;
  auto softmax = create_activation(ActivationType::SOFTMAX);

  Tensor logits(std::vector<float>{1.0f, 2.0f, 3.0f}, {1, 3});
  softmax->forward(logits);
  failures += !check_close(Tensor::sum(logits), 1.0f, 1e-6f, "Softmax sum");

  // Large shifted logits must produce identical probabilities without overflow.
  Tensor shifted(std::vector<float>{1001.0f, 1002.0f, 1003.0f}, {1, 3});
  softmax->forward(shifted);
  for (size_t i = 0; i < 3; ++i) {
    failures +=
        !check_close(shifted.data()[i], logits.data()[i], 1e-6f, "Softmax shift invariance");
  }

  // Softmax backward: dL/dz_i = y_i * (g_i - sum_j y_j * g_j).
  Tensor grad(std::vector<float>{0.5f, -1.0f, 2.0f}, {1, 3});
  const float dot = logits.data()[0] * 0.5f + logits.data()[1] * -1.0f + logits.data()[2] * 2.0f;
  softmax->backward(grad, logits);
  const float expected[3] = {logits.data()[0] * (0.5f - dot), logits.data()[1] * (-1.0f - dot),
                             logits.data()[2] * (2.0f - dot)};
  for (size_t i = 0; i < 3; ++i) {
    failures += !check_close(grad.data()[i], expected[i], 1e-6f, "Softmax backward");
  }
  return failures;
}

int test_tanh() {
  int failures = 0;
  auto tanh_activation = create_activation(ActivationType::TANH);

  // An odd count covers both the vector kernel and its tail.
  std::vector<float> inputs;
  for (int i = -2401; i <= 2401; ++i) inputs.push_back(static_cast<float>(i) * 0.005f);
  Tensor curve(inputs, {1, inputs.size()});
  tanh_activation->forward(curve);

  float worst = 0.0f;
  bool bounded = true;
  for (size_t i = 0; i < inputs.size(); ++i) {
    worst = std::max(worst, std::fabs(curve.data()[i] - std::tanh(inputs[i])));
    bounded = bounded && std::fabs(curve.data()[i]) <= 1.0f;
  }
  failures += !check_close(worst, 0.0f, 1e-6f, "Tanh accuracy");
  failures += !check_true(bounded, "Tanh stays within [-1, 1]");

  // Backward derivative: 1 - y^2.
  Tensor grad({1, 5});
  grad.fill(2.0f);
  Tensor sample(std::vector<float>{-1.0f, -0.5f, 0.0f, 0.5f, 1.0f}, {1, 5});
  tanh_activation->forward(sample);
  tanh_activation->backward(grad, sample);
  for (size_t i = 0; i < 5; ++i) {
    const float expected = 2.0f * (1.0f - sample.data()[i] * sample.data()[i]);
    failures += !check_close(grad.data()[i], expected, 1e-6f, "Tanh backward");
  }

  const float inf = std::numeric_limits<float>::infinity();
  Tensor special(std::vector<float>{inf, -inf, std::nanf(""), 0.0f, std::nanf("")}, {1, 5});
  tanh_activation->forward(special);
  failures += !check_close(special.data()[0], 1.0f, 1e-6f, "Tanh +inf");
  failures += !check_close(special.data()[1], -1.0f, 1e-6f, "Tanh -inf");
  failures +=
      !check_true(std::isnan(special.data()[2]) && std::isnan(special.data()[4]), "Tanh keeps NaN");

  return failures;
}

} // namespace

int main() {
  int failures = 0;
  failures += test_relu();
  failures += test_sigmoid();
  failures += test_softmax();
  failures += test_tanh();
  return finish_tests(failures);
}
