#include "nn/activation/sigmoid_activation.h"
#include "nn/backend/activation_backend.h"

#include <cmath>
#include <stdexcept>

void SigmoidActivation::forward(Tensor& data) {
  nnw::backend::cpu::sigmoid_forward(data.data(), data.numel());
}

void SigmoidActivation::backward(Tensor& grad, const Tensor& grad_output) {
  if (grad.shape() != grad_output.shape()) {
    throw std::invalid_argument("Shapes do not match in Sigmoid backward");
  }

  nnw::backend::cpu::sigmoid_backward(grad.data(), grad_output.data(), grad.numel());
}

const char* SigmoidActivation::name() const {
  return "Sigmoid";
}
