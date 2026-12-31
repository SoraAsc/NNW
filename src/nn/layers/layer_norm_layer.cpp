#include "nn/layers/layer_norm_layer.h"
#include "nn/backend/optimizer_backend.h"

#include <cmath>
#include <sstream>
#include <stdexcept>

LayerNormLayer::LayerNormLayer(size_t features, float epsilon)
    : m_features(features), m_epsilon(epsilon), m_gamma({features}), m_beta({features}),
      m_grad_gamma({features}), m_grad_beta({features}) {
  if (features == 0) throw std::invalid_argument("LayerNorm features must be positive");
  if (!std::isfinite(epsilon) || epsilon <= 0.0f)
    throw std::invalid_argument("LayerNorm epsilon must be positive and finite");
  reset_parameters();
}

std::vector<size_t>
LayerNormLayer::infer_output_shape(const std::vector<size_t> &input_shape) const {
  if (input_shape != std::vector<size_t>{m_features})
    throw std::invalid_argument("LayerNorm expects 1-D vector input matching its feature count");
  return input_shape;
}

void LayerNormLayer::reset_parameters() {
  m_gamma.fill(1.0f);
  m_beta.zero();
  zero_grad();
}

Tensor LayerNormLayer::forward(const Tensor &input) {
  if (input.shape().size() != 2 || input.shape()[1] != m_features)
    throw std::invalid_argument("LayerNorm forward expects [batch, features]");

  const size_t batch = input.shape()[0];
  m_input_cache = input;
  m_normalized = Tensor({batch, m_features});
  m_inv_std.resize(batch);
  Tensor output({batch, m_features});

  const float *x = input.data();
  const float *gamma = m_gamma.data();
  const float *beta = m_beta.data();
  float *x_hat = m_normalized.data();
  float *y = output.data();
  const float inv_n = 1.0f / static_cast<float>(m_features);

  for (size_t b = 0; b < batch; ++b) {
    const float *row = x + b * m_features;
    float *norm_row = x_hat + b * m_features;
    float *out_row = y + b * m_features;

    float mean = 0.0f;
    for (size_t i = 0; i < m_features; ++i) mean += row[i];
    mean *= inv_n;

    float var = 0.0f;
    for (size_t i = 0; i < m_features; ++i) {
      const float diff = row[i] - mean;
      var += diff * diff;
    }
    var *= inv_n;

    const float inv_std = 1.0f / std::sqrt(var + m_epsilon);
    m_inv_std[b] = inv_std;
    for (size_t i = 0; i < m_features; ++i) {
      const float normalized = (row[i] - mean) * inv_std;
      norm_row[i] = normalized;
      out_row[i] = normalized * gamma[i] + beta[i];
    }
  }

  m_output_cache = output;
  return output;
}

Tensor LayerNormLayer::backward(const Tensor &grad_output, bool need_input_grad) {
  if (grad_output.shape() != m_normalized.shape())
    throw std::invalid_argument("LayerNorm backward gradient shape mismatch");

  const size_t batch = grad_output.shape()[0];
  m_grad_gamma.zero();
  m_grad_beta.zero();

  const float *dy = grad_output.data();
  const float *x_hat = m_normalized.data();
  const float *gamma = m_gamma.data();
  float *dgamma = m_grad_gamma.data();
  float *dbeta = m_grad_beta.data();

  Tensor grad_input = need_input_grad ? Tensor({batch, m_features}) : Tensor();
  float *dx = need_input_grad ? grad_input.data() : nullptr;
  const float inv_n = 1.0f / static_cast<float>(m_features);

  for (size_t b = 0; b < batch; ++b) {
    const float *dy_row = dy + b * m_features;
    const float *xh_row = x_hat + b * m_features;

    float sum_dxhat = 0.0f;
    float sum_dxhat_xhat = 0.0f;
    for (size_t i = 0; i < m_features; ++i) {
      dgamma[i] += dy_row[i] * xh_row[i];
      dbeta[i] += dy_row[i];
      if (need_input_grad) {
        const float dxhat = dy_row[i] * gamma[i];
        sum_dxhat += dxhat;
        sum_dxhat_xhat += dxhat * xh_row[i];
      }
    }

    if (need_input_grad) {
      float *dx_row = dx + b * m_features;
      const float scale = m_inv_std[b];
      const float mean_dxhat = sum_dxhat * inv_n;
      const float mean_dxhat_xhat = sum_dxhat_xhat * inv_n;
      for (size_t i = 0; i < m_features; ++i) {
        const float dxhat = dy_row[i] * gamma[i];
        dx_row[i] = scale * (dxhat - mean_dxhat - xh_row[i] * mean_dxhat_xhat);
      }
    }
  }

  return grad_input;
}

void LayerNormLayer::update(float learning_rate) {
  nnw::backend::cpu::sgd_update(m_gamma.data(), m_grad_gamma.data(), learning_rate, m_features);
  nnw::backend::cpu::sgd_update(m_beta.data(), m_grad_beta.data(), learning_rate, m_features);
}

void LayerNormLayer::zero_grad() {
  m_grad_gamma.zero();
  m_grad_beta.zero();
}

std::vector<std::pair<Tensor *, Tensor *>> LayerNormLayer::get_parameters() {
  return {{&m_gamma, &m_grad_gamma}, {&m_beta, &m_grad_beta}};
}

std::vector<std::string> LayerNormLayer::parameter_names() const { return {"gamma", "beta"}; }

TensorView LayerNormLayer::input_view() const {
  if (m_input_cache.numel() == 0) return {};
  return TensorView(m_input_cache.data(), m_input_cache.shape(), m_input_cache.numel());
}

TensorView LayerNormLayer::output_view() const {
  if (m_output_cache.numel() == 0) return {};
  return TensorView(m_output_cache.data(), m_output_cache.shape(), m_output_cache.numel());
}

std::string LayerNormLayer::info() {
  std::ostringstream oss;
  oss << "LayerNorm Layer: Features=" << m_features << ", Epsilon=" << m_epsilon;
  return oss.str();
}

std::string LayerNormLayer::detailed_info() { return info(); }

nnw::backend::gpu::DeviceArray
LayerNormLayer::forward_gpu(const nnw::backend::gpu::DeviceArray &in, size_t batch,
                            const std::vector<size_t> &sample_shape) {
  using namespace nnw::backend::gpu;
  if (sample_shape != std::vector<size_t>{m_features} || in.size() != batch * m_features) return {};
  DeviceArray gamma = m_gpu_gamma.current(m_gamma);
  DeviceArray beta = m_gpu_beta.current(m_beta);
  const LayerNormResult res = layer_norm_forward(in, gamma, beta, batch, m_features, m_epsilon);
  if (!res.output.valid()) return {};
  m_dev_in = in;
  m_dev_out = res.output;
  m_dev_normalized = res.normalized;
  m_dev_inv_std = res.inv_std;
  m_dev_gamma = gamma;
  m_dev_batch = batch;
  m_host_stale = true;
  return res.output;
}

nnw::backend::gpu::DeviceArray
LayerNormLayer::backward_gpu(const nnw::backend::gpu::DeviceArray &grad, size_t batch,
                             bool need_input_grad) {
  using namespace nnw::backend::gpu;
  if (!m_dev_normalized.valid() || batch != m_dev_batch) return {};
  DeviceArray dx, dg, db;
  if (!layer_norm_backward(grad, m_dev_normalized, m_dev_gamma, m_dev_inv_std, batch, m_features,
                           need_input_grad ? &dx : nullptr, dg, db))
    return {};
  m_gpu_gamma.gradient = dg;
  m_gpu_beta.gradient = db;
  m_gpu_gamma.gradient_stale = m_gpu_beta.gradient_stale = true;
  return need_input_grad ? dx : m_dev_in;
}

void LayerNormLayer::materialize_host_caches() {
  if (!m_host_stale) return;
  m_input_cache = Tensor({m_dev_batch, m_features});
  m_output_cache = Tensor({m_dev_batch, m_features});
  const bool ok =
      nnw::backend::gpu::download(m_dev_in, m_input_cache.data(), m_input_cache.numel()) &&
      nnw::backend::gpu::download(m_dev_out, m_output_cache.data(), m_output_cache.numel());
  if (ok) {
    m_host_stale = false;
  } else {
    m_input_cache = Tensor();
    m_output_cache = Tensor();
  }
}
