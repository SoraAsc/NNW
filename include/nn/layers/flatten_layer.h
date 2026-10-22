#pragma once

#include "nn/layers/layer.h"

class FlattenLayer : public Layer {
public:
  std::vector<size_t> infer_output_shape(const std::vector<size_t> &input_shape) const override;
  // Preserves the batch axis: [batch, ...features] -> [batch, flattened_features].
  Tensor forward(const Tensor &input) override;
  Tensor backward(const Tensor &grad_output) override;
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
};
