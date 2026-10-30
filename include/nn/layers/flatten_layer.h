#pragma once

#include "nn/layers/layer.h"

class FlattenLayer : public Layer {
public:
  std::vector<size_t> infer_output_shape(const std::vector<size_t> &input_shape) const override;
  // Preserves the batch axis: [batch, ...features] -> [batch, flattened_features].
  Tensor forward(const Tensor &input) override;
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

private:
  // One snapshot serves both inspection views: flattening preserves element order.
  Tensor input_cache;
  std::vector<size_t> output_shape;
  bool has_forward = false;

  // Device-side snapshot of the last GPU forward pass.
  nnw::backend::gpu::DeviceArray dev_in;
  std::vector<size_t> dev_shape;  // [batch, ...sample shape]
  bool host_stale = false;
};
