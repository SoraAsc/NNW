#pragma once
#include "layers/layer.h"
#include "nn/model_inspector.h"
#include <memory>

class Model {
public:
  Model() = default;
  ~Model() = default;
  Model(Model&&) noexcept = default;
  Model& operator=(Model&&) noexcept = default;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  void add_layer(std::unique_ptr<Layer> layer);
  std::vector<size_t> infer_output_shape(const std::vector<size_t>& input_shape) const;
  Tensor forward(const Tensor& input); // Forward through all layers (each layer sequentially)
  Tensor backward(const Tensor& grad_output); // Backprop through all layers in reverse order
  void update(float learning_rate); // Apply update to all layers
  void clear_state();
  void reset_parameters();

  std::vector<std::unique_ptr<Layer>>& layers();
  const std::vector<std::unique_ptr<Layer>>& layers() const;
  ModelInfo inspect() const;
  ModelState inspect_state();
private:
  std::vector<std::unique_ptr<Layer>> m_layers;
};
