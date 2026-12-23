#include <cmath>
#include <algorithm>
#include <limits>
#include "nn/activation/activation.h"
#include "test_helpers.h"
int main() {
  int failures = 0;
  auto relu = create_activation(ActivationType::RELU);
  Tensor values(std::vector<float>{-1,0,2}, {1,3}); relu->forward(values);
  failures += !check_close(values.data()[0], 0, 1e-6f, "ReLU negative");
  failures += !check_close(values.data()[2], 2, 1e-6f, "ReLU positive");
  auto softmax = create_activation(ActivationType::SOFTMAX);
  Tensor logits(std::vector<float>{1,2,3}, {1,3}); softmax->forward(logits);
  failures += !check_close(Tensor::sum(logits), 1, 1e-6f, "Softmax sum");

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
  failures += !check_close(worst, 0, 1e-6f, "Tanh accuracy");
  failures += !check_close(bounded ? 1.0f : 0.0f, 1, 0, "Tanh stays within [-1, 1]");
  const float inf = std::numeric_limits<float>::infinity();
  Tensor special(std::vector<float>{inf, -inf, std::nanf(""), 0, std::nanf("")}, {1, 5});
  tanh_activation->forward(special);
  failures += !check_close(special.data()[0], 1, 1e-6f, "Tanh +inf");
  failures += !check_close(special.data()[1], -1, 1e-6f, "Tanh -inf");
  failures += !check_close(std::isnan(special.data()[2]) && std::isnan(special.data()[4]) ? 1.0f : 0.0f, 1, 0, "Tanh keeps NaN");
  return finish_tests(failures);
}
