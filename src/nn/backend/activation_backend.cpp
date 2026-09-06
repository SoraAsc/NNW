#include "nn/backend/activation_backend.h"
#include <cmath>

namespace nnw::backend::cpu {
void relu_forward(float* values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) if (values[i] < 0.0f) values[i] = 0.0f;
}
void relu_backward(float* gradient, const float* output, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) gradient[i] *= output[i] > 0.0f ? 1.0f : 0.0f;
}
void sigmoid_forward(float* values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) values[i] = 1.0f / (1.0f + std::exp(-values[i]));
}
void sigmoid_backward(float* gradient, const float* output, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) gradient[i] *= output[i] * (1.0f - output[i]);
}
void tanh_forward(float* values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) values[i] = std::tanh(values[i]);
}
void tanh_backward(float* gradient, const float* output, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) gradient[i] *= 1.0f - output[i] * output[i];
}
void softmax_backward(float* gradient, const float* output,
                      std::size_t batch, std::size_t classes) {
  for (std::size_t b = 0; b < batch; ++b) {
    const std::size_t offset = b * classes;
    float dot = 0.0f;
    for (std::size_t c = 0; c < classes; ++c)
      dot += gradient[offset + c] * output[offset + c];
    for (std::size_t c = 0; c < classes; ++c)
      gradient[offset + c] = output[offset + c] * (gradient[offset + c] - dot);
  }
}
}
