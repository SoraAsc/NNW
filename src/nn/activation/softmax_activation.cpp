#include "nn/activation/softmax_activation.h"
#include "nn/backend/activation_backend.h"
#include <stdexcept>

void SoftmaxActivation::forward(Tensor& data) {
  data = Tensor::softmax(data);
}

void SoftmaxActivation::backward(Tensor& grad, const Tensor& output) {
  if (grad.shape() != output.shape() || output.shape().size() != 2) {
    throw std::invalid_argument("Softmax backward expects matching 2-D tensors [B, C]");
  }

  const size_t batch = output.shape()[0];
  const size_t classes = output.shape()[1];

  nnw::backend::cpu::softmax_backward(
      grad.data(), output.data(), batch, classes);
}
