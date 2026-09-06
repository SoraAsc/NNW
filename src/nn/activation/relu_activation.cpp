#include "nn/activation/relu_activation.h"
#include "nn/backend/activation_backend.h"

#include <stdexcept>

void ReLUActivation::forward(Tensor& data) {
  nnw::backend::cpu::relu_forward(data.data(), data.numel());
}

void ReLUActivation::backward(Tensor& grad, const Tensor& grad_output) {
  if (grad.shape() != grad_output.shape()) {
    throw std::invalid_argument("Shapes do not match in ReLU backward");
  }

  nnw::backend::cpu::relu_backward(grad.data(), grad_output.data(), grad.numel());
}

const char* ReLUActivation::name() const {
  return "ReLU";
}
