#include "nn/loss/binary_cross_entropy_loss.h"
#include "nn/backend/loss_backend.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
void validate(const Tensor &predicted, const Tensor &target) {
  if (predicted.shape() != target.shape())
    throw std::invalid_argument(
        "Predicted and target tensors must have the same shape for binary cross-entropy");
  if (predicted.numel() == 0)
    throw std::invalid_argument("Binary cross-entropy cannot operate on an empty tensor");
}
} // namespace

float BinaryCrossEntropyLoss::forward(const Tensor &predicted, const Tensor &target) {
  validate(predicted, target);
  return nnw::backend::cpu::binary_cross_entropy(predicted.data(), target.data(), predicted.numel(),
                                                 EPSILON);
}

Tensor BinaryCrossEntropyLoss::backward(const Tensor &predicted, const Tensor &target) {
  validate(predicted, target);
  Tensor gradient(predicted.shape());
  nnw::backend::cpu::binary_cross_entropy_backward(predicted.data(), target.data(), gradient.data(),
                                                   predicted.numel(), EPSILON);
  return gradient;
}
