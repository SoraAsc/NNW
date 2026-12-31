#include "nn/layers/dropout_layer.h"

#include <cmath>
#include <sstream>
#include <stdexcept>

DropoutLayer::DropoutLayer(float rate) : m_rate(rate), m_rng(std::random_device{}()) {
  if (!std::isfinite(rate) || rate < 0.0f || rate >= 1.0f)
    throw std::invalid_argument("Dropout rate must be in [0, 1)");
}

std::vector<size_t> DropoutLayer::infer_output_shape(const std::vector<size_t> &input_shape) const {
  if (input_shape.empty()) throw std::invalid_argument("Dropout input shape cannot be empty");
  return input_shape;
}

Tensor DropoutLayer::forward(const Tensor &input) {
  m_input_cache = input;
  if (!m_training || m_rate == 0.0f) {
    m_mask.clear();
    m_output_cache = input;
    return input;
  }

  const size_t n = input.numel();
  m_mask.resize(n);
  Tensor output(input.shape());
  const float keep_prob = 1.0f - m_rate;
  const float scale = 1.0f / keep_prob;
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  const float *x = input.data();
  float *y = output.data();
  for (size_t i = 0; i < n; ++i) {
    const float kept = (dist(m_rng) < keep_prob) ? scale : 0.0f;
    m_mask[i] = kept;
    y[i] = x[i] * kept;
  }

  m_output_cache = output;
  return output;
}

Tensor DropoutLayer::backward(const Tensor &grad_output, bool need_input_grad) {
  if (!need_input_grad) return Tensor();
  if (!m_training || m_rate == 0.0f || m_mask.empty()) return grad_output;
  if (grad_output.numel() != m_mask.size())
    throw std::invalid_argument("Dropout backward gradient size mismatch");

  Tensor grad_input(grad_output.shape());
  const float *dy = grad_output.data();
  float *dx = grad_input.data();
  for (size_t i = 0; i < m_mask.size(); ++i) dx[i] = dy[i] * m_mask[i];
  return grad_input;
}

TensorView DropoutLayer::input_view() const {
  if (m_input_cache.numel() == 0) return {};
  return TensorView(m_input_cache.data(), m_input_cache.shape(), m_input_cache.numel());
}

TensorView DropoutLayer::output_view() const {
  if (m_output_cache.numel() == 0) return {};
  return TensorView(m_output_cache.data(), m_output_cache.shape(), m_output_cache.numel());
}

std::string DropoutLayer::info() {
  std::ostringstream oss;
  oss << "Dropout Layer: Rate=" << m_rate;
  return oss.str();
}

std::string DropoutLayer::detailed_info() { return info(); }
