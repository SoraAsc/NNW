#pragma once

#include "nn/layers/layer.h"

class MaxPool2DLayer : public Layer {
public:
  // Valid windows only (no padding), with floor output sizing. Default stride equals kernel size.
  explicit MaxPool2DLayer(size_t kernel_size = 2);
  MaxPool2DLayer(size_t kernel_height, size_t kernel_width);
  MaxPool2DLayer(size_t kernel_height, size_t kernel_width, size_t stride_height,
                 size_t stride_width);

  std::vector<size_t> infer_output_shape(const std::vector<size_t> &input_shape) const override;
  Tensor forward(const Tensor &input) override;
  // Ties choose the first maximum in row-major order; overlapping windows accumulate gradients.
  // NaNs propagate, with the first NaN receiving the gradient.
  Tensor backward(const Tensor &grad_output) override;
  bool gpu_capable() const override { return true; }
  nnw::backend::gpu::DeviceArray forward_gpu(const nnw::backend::gpu::DeviceArray &in, size_t batch,
                                             const std::vector<size_t> &sample_shape) override;
  nnw::backend::gpu::DeviceArray backward_gpu(const nnw::backend::gpu::DeviceArray &grad,
                                              size_t batch, bool need_input_grad) override;
  void materialize_host_caches() override;
  void update(float learning_rate) override;
  void zero_grad() override;
  void reset_parameters() override;
  std::vector<std::pair<Tensor *, Tensor *>> get_parameters() override;
  TensorView input_view() const override;
  TensorView output_view() const override;
  std::string info() override;
  std::string detailed_info() override;

  size_t kernel_height() const { return window_height; }
  size_t kernel_width() const { return window_width; }
  size_t stride_height() const { return step_height; }
  size_t stride_width() const { return step_width; }

private:
  size_t window_height, window_width, step_height, step_width;
  Tensor input_cache, output_cache;
  std::vector<size_t> winners;
  bool has_forward = false;

  nnw::backend::gpu::DeviceArray dev_in, dev_out, dev_winners;
  nnw::backend::gpu::MaxPool2DShape dev_shape{};
  bool host_stale = false;
};
