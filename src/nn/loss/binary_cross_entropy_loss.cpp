#include "nn/loss/binary_cross_entropy_loss.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
constexpr float EPS = 1e-7f;
void validate(const Tensor& predicted, const Tensor& target) {
  if (predicted.shape() != target.shape())
    throw std::invalid_argument("Predicted and target tensors must have the same shape for binary cross-entropy");
  if (predicted.numel() == 0)
    throw std::invalid_argument("Binary cross-entropy cannot operate on an empty tensor");
}
}

float BinaryCrossEntropyLoss::forward(const Tensor& predicted, const Tensor& target) {
  validate(predicted, target);
  const float* p = predicted.data();
  const float* y = target.data();
  float total = 0.0f;
  for (size_t i = 0; i < predicted.numel(); ++i) {
    const float probability = std::clamp(p[i], EPS, 1.0f - EPS);
    total += -y[i] * std::log(probability) - (1.0f - y[i]) * std::log(1.0f - probability);
  }
  return total / static_cast<float>(predicted.numel());
}

Tensor BinaryCrossEntropyLoss::backward(const Tensor& predicted, const Tensor& target) {
  validate(predicted, target);
  Tensor gradient(predicted.shape());
  const float* p = predicted.data();
  const float* y = target.data();
  float* g = gradient.data();
  const float scale = 1.0f / static_cast<float>(predicted.numel());
  for (size_t i = 0; i < predicted.numel(); ++i) {
    const float probability = std::clamp(p[i], EPS, 1.0f - EPS);
    g[i] = ((probability - y[i]) / (probability * (1.0f - probability))) * scale;
  }
  return gradient;
}
