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
  return finish_tests(failures);
}
