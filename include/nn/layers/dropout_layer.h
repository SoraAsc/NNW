#pragma once

#include "nn/layers/layer.h"
#include <cstddef>
#include <random>
#include <string>
#include <vector>

class DropoutLayer : public Layer {
public:
  explicit DropoutLayer(float rate = 0.5f);

  std::vector<size_t> infer_output_shape(const std::vector<size_t> &input_shape) const override;
  Tensor forward(const Tensor &input) override;
  Tensor backward(const Tensor &grad_output) override { return backward(grad_output, true); }
  Tensor backward(const Tensor &grad_output, bool need_input_grad) override;

  void set_training(bool training) override { m_training = training; }
  bool is_training() const { return m_training; }
  float rate() const { return m_rate; }

  void update(float /*learning_rate*/) override {}
  void zero_grad() override {}
  void reset_parameters() override {}

  std::vector<std::pair<Tensor *, Tensor *>> get_parameters() override { return {}; }
  TensorView input_view() const override;
  TensorView output_view() const override;

  std::string info() override;
  std::string detailed_info() override;

private:
  float m_rate;
  bool m_training = false;
  std::mt19937 m_rng;
  std::vector<float> m_mask;
  Tensor m_input_cache;
  Tensor m_output_cache;
};
