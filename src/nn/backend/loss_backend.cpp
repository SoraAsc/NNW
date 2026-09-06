#include "nn/backend/loss_backend.h"
#include <algorithm>
#include <cmath>
namespace nnw::backend::cpu {
float binary_cross_entropy(const float* predicted, const float* target,
                           std::size_t count, float epsilon) {
  float total = 0.0f;
  for (std::size_t i = 0; i < count; ++i) {
    const float p = std::clamp(predicted[i], epsilon, 1.0f - epsilon);
    total += -target[i] * std::log(p) - (1.0f - target[i]) * std::log(1.0f - p);
  }
  return total / static_cast<float>(count);
}
void binary_cross_entropy_backward(const float* predicted, const float* target,
                                   float* gradient, std::size_t count, float epsilon) {
  const float scale = 1.0f / static_cast<float>(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float p = std::clamp(predicted[i], epsilon, 1.0f - epsilon);
    gradient[i] = ((p - target[i]) / (p * (1.0f - p))) * scale;
  }
}
}
