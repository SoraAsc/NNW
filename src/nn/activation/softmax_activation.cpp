#include "nn/activation/softmax_activation.h"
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

  float* grad_ptr = grad.data();
  const float* output_ptr = output.data();

  for (size_t b = 0; b < batch; ++b) {
    const size_t offset = b * classes;

    float dot = 0.0f;
    for (size_t c = 0; c < classes; ++c) {
      dot += grad_ptr[offset + c] * output_ptr[offset + c];
    }

    for (size_t c = 0; c < classes; ++c) {
      grad_ptr[offset + c] = output_ptr[offset + c] * (grad_ptr[offset + c] - dot);
    }
  }
}