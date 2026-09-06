#include "nn/backend/optimizer_backend.h"

#include <cmath>

namespace nnw::backend::cpu {

void sgd_update(float* parameters, const float* gradients,
                float learning_rate, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i)
    parameters[i] -= learning_rate * gradients[i];
}

void adamw_update(float* parameters, const float* gradients, float* first_moment,
                  float* second_moment, std::size_t count, float beta1,
                  float beta2, float one_minus_beta1, float one_minus_beta2,
                  float bias_correction1, float bias_correction2, float epsilon,
                  float learning_rate, float weight_decay) {
  for (std::size_t i = 0; i < count; ++i) {
    const float gradient = gradients[i];
    first_moment[i] = beta1 * first_moment[i] + one_minus_beta1 * gradient;
    second_moment[i] = beta2 * second_moment[i] +
                       one_minus_beta2 * gradient * gradient;
    const float corrected_first = first_moment[i] / bias_correction1;
    const float corrected_second = second_moment[i] / bias_correction2;
    const float update = corrected_first / (std::sqrt(corrected_second) + epsilon) +
                         weight_decay * parameters[i];
    parameters[i] -= learning_rate * update;
  }
}

} // namespace nnw::backend::cpu
