#pragma once
#include "nn/tensor.h"
#include <string>
#include <stdexcept>

class Layer {
public:
  // Shapes describe one sample, excluding the batch axis.
  virtual std::vector<size_t> infer_output_shape(const std::vector<size_t>&) const {
    throw std::logic_error("Shape inference is not implemented for this layer");
  }
  virtual Tensor forward(const Tensor& input) = 0;
  virtual Tensor backward(const Tensor& grad_output) = 0;
  virtual void update(float learning_rate) = 0;
  virtual void zero_grad() = 0;
  virtual void reset_parameters() = 0;
  virtual std::vector<std::pair<Tensor*, Tensor*>> get_parameters() = 0;
  virtual std::vector<std::string> parameter_names() const { return {}; }
  virtual TensorView input_view() const { return {}; }
  virtual TensorView output_view() const { return {}; }
  virtual std::string info() = 0;
  virtual std::string detailed_info() = 0;
  virtual ~Layer() = default;

};
