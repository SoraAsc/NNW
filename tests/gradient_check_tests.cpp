#include "nn/activation/activation.h"
#include "nn/loss/binary_cross_entropy_loss.h"
#include "test_helpers.h"

#include <cmath>
#include <memory>

static int check_activation(ActivationType type, const char *name) {
  int failures = 0;
  Tensor input(std::vector<float>{-0.7f, 0.2f, 1.1f, 0.4f, -0.3f, 0.8f}, {2, 3});
  Tensor upstream(std::vector<float>{0.3f, -0.4f, 0.2f, -0.1f, 0.5f, 0.7f}, {2, 3});
  auto activation = create_activation(type);
  Tensor output = input;
  activation->forward(output);
  Tensor analytical = upstream;
  // Activation::backward consumes dJ/d(output) in-place and writes dJ/d(input).
  // The second argument is the cached activation output. Softmax is handled
  // as a row-wise vector operation, including its cross-element terms.
  activation->backward(analytical, output);

  constexpr float epsilon = 1e-3f;
  constexpr float tolerance = 3e-2f;
  for (size_t i = 0; i < input.numel(); ++i) {
    Tensor plus = input;
    plus.data()[i] += epsilon;
    activation->forward(plus);
    Tensor minus = input;
    minus.data()[i] -= epsilon;
    activation->forward(minus);

    float plus_value = Tensor::sum(Tensor::mul(plus, upstream));
    float minus_value = Tensor::sum(Tensor::mul(minus, upstream));
    failures += !check_close(analytical.data()[i], (plus_value - minus_value) / (2.0f * epsilon),
                             tolerance, name);
  }
  return failures;
}

static int check_bce() {
  BinaryCrossEntropyLoss loss;
  Tensor prediction(std::vector<float>{0.2f, 0.7f, 0.4f, 0.8f}, {2, 2});
  Tensor target(std::vector<float>{0.0f, 1.0f, 1.0f, 0.0f}, {2, 2});
  Tensor analytical = loss.backward(prediction, target);
  int failures = 0;
  constexpr float epsilon = 1e-4f;
  constexpr float tolerance = 2e-2f;
  for (size_t i = 0; i < prediction.numel(); ++i) {
    Tensor plus = prediction;
    plus.data()[i] += epsilon;
    Tensor minus = prediction;
    minus.data()[i] -= epsilon;
    const float numerical =
        (loss.forward(plus, target) - loss.forward(minus, target)) / (2.0f * epsilon);
    failures += !check_close(analytical.data()[i], numerical, tolerance, "BCE gradient");
  }
  return failures;
}

int main() {
  int failures = 0;
  failures += check_activation(ActivationType::RELU, "ReLU gradient");
  failures += check_activation(ActivationType::SIGMOID, "Sigmoid gradient");
  failures += check_activation(ActivationType::TANH, "Tanh gradient");
  failures += check_activation(ActivationType::SOFTMAX, "Softmax gradient");
  failures += check_bce();
  return finish_tests(failures);
}
