#pragma once

#include "nn/tensor.h"

namespace nnw {

struct Conv2DOptions {
  size_t stride_height = 1;
  size_t stride_width = 1;
  size_t padding_height = 0;
  size_t padding_width = 0;
};

// Shape of one output sample, excluding the batch axis.
std::vector<size_t> conv2d_output_shape(const std::vector<size_t> &input_shape,
                                        size_t output_channels, size_t kernel_height,
                                        size_t kernel_width, const Conv2DOptions &options = {});

// Input: [batch, input_channels, height, width].
// Weights: [output_channels, input_channels, kernel_height, kernel_width].
// Bias: [output_channels]. Output keeps the input's batch/channel/spatial order.
// Filters are applied without flipping, following the usual neural network convention.
Tensor conv2d(const Tensor &input, const Tensor &weights, const Tensor &bias,
              const Conv2DOptions &options = {});

// Returns the input gradient (an empty tensor when need_input_grad is false) and overwrites the
// supplied weight/bias gradients. Gradient buffers must match the parameter shapes and must not
// alias the inputs.
Tensor conv2d_backward(const Tensor &input, const Tensor &weights, const Tensor &grad_output,
                       Tensor &grad_weights, Tensor &grad_bias, const Conv2DOptions &options = {},
                       bool need_input_grad = true);

} // namespace nnw
