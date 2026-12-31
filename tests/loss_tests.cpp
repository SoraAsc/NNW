#include "nn/loss/binary_cross_entropy_loss.h"
#include "nn/loss/mse_loss.h"
#include "test_helpers.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

int test_mse_loss() {
  int failures = 0;
  MSELoss mse;

  Tensor prediction(std::vector<float>{0.0f, 1.0f}, {1, 2});
  Tensor target(std::vector<float>{1.0f, 1.0f}, {1, 2});
  failures += !check_close(mse.forward(prediction, target), 0.5f, 1e-6f, "MSE value");

  Tensor grad = mse.backward(prediction, target);
  failures += !check_close(grad.data()[0], -1.0f, 1e-6f, "MSE gradient[0]");
  failures += !check_close(grad.data()[1], 0.0f, 1e-6f, "MSE gradient[1]");

  // Finite-difference check on a 2x2 batch.
  Tensor batch_pred(std::vector<float>{0.2f, -0.5f, 1.3f, 0.7f}, {2, 2});
  Tensor batch_target(std::vector<float>{0.0f, 0.5f, 1.0f, -0.3f}, {2, 2});
  Tensor analytical = mse.backward(batch_pred, batch_target);
  constexpr float eps = 1e-3f;
  for (size_t i = 0; i < batch_pred.numel(); ++i) {
    Tensor plus = batch_pred;
    Tensor minus = batch_pred;
    plus.data()[i] += eps;
    minus.data()[i] -= eps;
    const float numerical =
        (mse.forward(plus, batch_target) - mse.forward(minus, batch_target)) / (2.0f * eps);
    failures += !check_close(analytical.data()[i], numerical, 1e-3f, "MSE numerical gradient");
  }

  Tensor wrong_shape({2, 3});
  failures += !check_throws<std::invalid_argument>(
      [&]() { (void)mse.forward(batch_pred, wrong_shape); }, "MSE rejects mismatched shapes");

  return failures;
}

int test_bce_loss() {
  int failures = 0;
  BinaryCrossEntropyLoss bce;

  Tensor probabilities(std::vector<float>{0.5f, 0.5f}, {1, 2});
  Tensor labels(std::vector<float>{1.0f, 0.0f}, {1, 2});
  failures += !check_close(bce.forward(probabilities, labels), -std::log(0.5f), 1e-6f, "BCE value");

  Tensor gradient = bce.backward(probabilities, labels);
  failures += !check_close(gradient.data()[0], -1.0f, 1e-6f, "BCE positive gradient");
  failures += !check_close(gradient.data()[1], 1.0f, 1e-6f, "BCE negative gradient");

  // Finite-difference check away from 0/1 boundaries.
  Tensor batch_prob(std::vector<float>{0.2f, 0.8f, 0.65f, 0.35f}, {2, 2});
  Tensor batch_labels(std::vector<float>{1.0f, 0.0f, 1.0f, 0.0f}, {2, 2});
  Tensor analytical = bce.backward(batch_prob, batch_labels);
  constexpr float eps = 1e-3f;
  for (size_t i = 0; i < batch_prob.numel(); ++i) {
    Tensor plus = batch_prob;
    Tensor minus = batch_prob;
    plus.data()[i] += eps;
    minus.data()[i] -= eps;
    const float numerical =
        (bce.forward(plus, batch_labels) - bce.forward(minus, batch_labels)) / (2.0f * eps);
    failures += !check_close(analytical.data()[i], numerical, 2e-3f, "BCE numerical gradient");
  }

  // Clamping keeps extreme probabilities finite.
  Tensor extreme(std::vector<float>{0.0f, 1.0f}, {1, 2});
  const float extreme_loss = bce.forward(extreme, labels);
  failures += !check_true(std::isfinite(extreme_loss), "BCE stays finite at 0 and 1");

  return failures;
}

} // namespace

int main() {
  int failures = 0;
  failures += test_mse_loss();
  failures += test_bce_loss();
  return finish_tests(failures);
}
