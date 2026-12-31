#pragma once

#include "nn/layers/layer.h"
#include <cstddef>
#include <string>
#include <vector>

class LayerNormLayer : public Layer {
public:
  explicit LayerNormLayer(size_t features, float epsilon = 1e-5f);

  std::vector<size_t> infer_output_shape(const std::vector<size_t> &input_shape) const override;
  Tensor forward(const Tensor &input) override;
  Tensor backward(const Tensor &grad_output) override { return backward(grad_output, true); }
  Tensor backward(const Tensor &grad_output, bool need_input_grad) override;

  bool gpu_capable() const override { return true; }
  nnw::backend::gpu::DeviceArray forward_gpu(const nnw::backend::gpu::DeviceArray &in, size_t batch,
                                             const std::vector<size_t> &sample_shape) override;
  nnw::backend::gpu::DeviceArray backward_gpu(const nnw::backend::gpu::DeviceArray &grad,
                                              size_t batch, bool need_input_grad) override;
  std::vector<GpuParameter *> gpu_parameters() override { return {&m_gpu_gamma, &m_gpu_beta}; }
  void materialize_host_caches() override;

  void update(float learning_rate) override;
  void zero_grad() override;
  void reset_parameters() override;

  std::vector<std::pair<Tensor *, Tensor *>> get_parameters() override;
  std::vector<std::string> parameter_names() const override;
  TensorView input_view() const override;
  TensorView output_view() const override;

  size_t features() const { return m_features; }
  float epsilon() const { return m_epsilon; }

  std::string info() override;
  std::string detailed_info() override;

private:
  size_t m_features;
  float m_epsilon;
  Tensor m_gamma;
  Tensor m_beta;
  Tensor m_grad_gamma;
  Tensor m_grad_beta;

  Tensor m_input_cache;
  Tensor m_output_cache;
  Tensor m_normalized;
  std::vector<float> m_inv_std;

  GpuParameter m_gpu_gamma, m_gpu_beta;
  nnw::backend::gpu::DeviceArray m_dev_in, m_dev_out, m_dev_normalized, m_dev_inv_std, m_dev_gamma;
  size_t m_dev_batch = 0;
  bool m_host_stale = false;
};
