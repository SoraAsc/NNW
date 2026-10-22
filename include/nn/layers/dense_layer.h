#pragma once
#include "nn/layers/layer.h"
#include "nn/activation/activation.h"

class DenseLayer : public Layer {
public:
  std::vector<size_t> infer_output_shape(const std::vector<size_t>& input_shape) const override;
  DenseLayer(const size_t in_features, const size_t out_features, ActivationType act_type = ActivationType::LINEAR);
  Tensor forward(const Tensor& input) override; // X: [batch_size, in_features] or [in_features] (1D)
  Tensor backward(const Tensor& grad_output) override; // compute gradients and return grad_input
  void update(float learning_rate) override; // apply update to weights and biases
  void zero_grad() override; // clear stored gradients
  void reset_parameters() override;
  std::vector<std::pair<Tensor*, Tensor*>> get_parameters() override; // weights/biases and their gradients
  std::vector<std::string> parameter_names() const override;
  TensorView input_view() const override;
  TensorView output_view() const override;
  std::string info() override;
  std::string detailed_info() override;
  size_t input_features() const;
  size_t output_features() const;
  ActivationType activation_kind() const;
  ~DenseLayer();


private:
  Tensor weights; // [out_features, in_features]
  Tensor biases;  // [out_features]
  Tensor input_cache; // Cache input for backward pass
  Tensor output_cache; // Cache output after activation for backward pass
  
  Tensor grad_weights; // Gradient w.r.t. weights
  Tensor grad_biases;  // Gradient w.r.t. biases

  ActivationType activation_type;
  std::unique_ptr<Activation> activation;
};
