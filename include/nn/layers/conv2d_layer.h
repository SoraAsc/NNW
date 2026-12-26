#pragma once

#include "nn/activation/activation.h"
#include "nn/conv2d.h"
#include "nn/layers/gpu_weight_cache.h"
#include "nn/layers/layer.h"

class Conv2DLayer : public Layer {
public:
  std::vector<size_t> infer_output_shape(const std::vector<size_t> &input_shape) const override;
  // Accepts [batch, channels, height, width]; activation is applied elementwise.
  Conv2DLayer(size_t input_channels, size_t output_channels, size_t kernel_height,
              size_t kernel_width, const nnw::Conv2DOptions &options = {},
              ActivationType activation_type = ActivationType::LINEAR);

  Tensor forward(const Tensor &input) override;
  // Replaces the previous parameter gradients, matching DenseLayer semantics.
  Tensor backward(const Tensor &grad_output) override { return backward(grad_output, true); }
  Tensor backward(const Tensor &grad_output, bool need_input_grad) override;
  bool gpu_capable() const override;
  double gpu_macs(const std::vector<size_t> &sample_shape) const override;
  nnw::backend::gpu::DeviceArray forward_gpu(const nnw::backend::gpu::DeviceArray &in, size_t batch,
                                             const std::vector<size_t> &sample_shape) override;
  nnw::backend::gpu::DeviceArray backward_gpu(const nnw::backend::gpu::DeviceArray &grad,
                                              size_t batch, bool need_input_grad) override;
  std::vector<GpuParameter *> gpu_parameters() override { return {&gpu_weights, &gpu_biases}; }
  void materialize_host_caches() override;
  void update(float learning_rate) override;
  void zero_grad() override;
  void reset_parameters() override;
  std::vector<std::pair<Tensor *, Tensor *>> get_parameters() override;
  std::vector<std::string> parameter_names() const override;
  TensorView input_view() const override;
  TensorView output_view() const override;
  std::string info() override;
  std::string detailed_info() override;

  size_t input_channels() const;
  size_t output_channels() const;
  size_t kernel_height() const;
  size_t kernel_width() const;
  const nnw::Conv2DOptions &options() const;
  ActivationType activation_kind() const;

private:
  nnw::Conv2DOptions convolution_options;
  ActivationType activation_type;
  std::unique_ptr<Activation> activation;
  Tensor weights; // [output_channels, input_channels, kernel_height, kernel_width]
  Tensor biases;
  Tensor grad_weights;
  Tensor grad_biases;
  Tensor input_cache;
  Tensor output_cache;
  bool has_forward = false;

  // Device-side state of the last GPU forward pass.
  nnw::backend::gpu::DeviceArray dev_in, dev_out, dev_weights;
  nnw::backend::gpu::Conv2DShape dev_shape{};
  bool host_stale = false;
  GpuParameter gpu_weights, gpu_biases;
};
