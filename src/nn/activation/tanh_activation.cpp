#include "nn/activation/tanh_activation.h"
#include "nn/backend/activation_backend.h"

#include <cmath>
#include <stdexcept>

void TanhActivation::forward(Tensor& data) {
  nnw::backend::cpu::tanh_forward(data.data(), data.numel());
}

void TanhActivation::backward(Tensor& grad, const Tensor& grad_output) {
  if (grad.shape() != grad_output.shape()) {
    throw std::invalid_argument("Shapes do not match in Tanh backward");
  }

  nnw::backend::cpu::tanh_backward(grad.data(), grad_output.data(), grad.numel());
}

const char* TanhActivation::name() const {
  return "Tanh";
}
