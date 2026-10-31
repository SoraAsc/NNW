#include "nn/layers/flatten_layer.h"
#include "nn/shape.h"

#include <sstream>
#include <stdexcept>

std::vector<size_t> FlattenLayer::infer_output_shape(const std::vector<size_t> &input_shape) const {
  return {nnw::feature_count(input_shape)};
}

Tensor FlattenLayer::forward(const Tensor &input) {
  has_forward = false;
  host_stale = false;
  if (input.shape().size() < 2 || input.numel() == 0)
    throw std::invalid_argument(
        "FlattenLayer expects a nonempty tensor with batch and feature axes");

  output_shape = {input.shape()[0], input.numel() / input.shape()[0]};
  Tensor output = input.reshape(output_shape);
  input_cache = input;
  has_forward = true;
  return output;
}

Tensor FlattenLayer::backward(const Tensor &grad_output) {
  materialize_host_caches();
  if (!has_forward)
    throw std::logic_error("FlattenLayer backward requires a successful forward pass");
  if (grad_output.shape() != output_shape)
    throw std::invalid_argument("FlattenLayer output gradient has an incompatible shape");
  return grad_output.reshape(input_cache.shape());
}

nnw::backend::gpu::DeviceArray FlattenLayer::forward_gpu(const nnw::backend::gpu::DeviceArray &in,
                                                         size_t batch,
                                                         const std::vector<size_t> &sample_shape) {
  // Row-major data is already flat per sample: only the shape metadata changes.
  size_t features = 1;
  for (size_t d : sample_shape)
    features *= d;
  if (sample_shape.empty() || in.size() != batch * features)
    return {};
  output_shape = {batch, features};
  dev_shape = {batch};
  dev_shape.insert(dev_shape.end(), sample_shape.begin(), sample_shape.end());
  dev_in = in;
  has_forward = true;
  host_stale = true;
  return in;
}

nnw::backend::gpu::DeviceArray FlattenLayer::backward_gpu(const nnw::backend::gpu::DeviceArray &grad,
                                                          size_t, bool) {
  return grad;
}

void FlattenLayer::materialize_host_caches() {
  if (!host_stale)
    return;
  input_cache = Tensor(dev_shape);
  if (nnw::backend::gpu::download(dev_in, input_cache.data(), input_cache.numel()))
    host_stale = false;
  else
    input_cache = Tensor();
}

// Flatten has no trainable parameters, so optimizer updates and zero_grad are no-ops.
void FlattenLayer::update(float /*learning_rate*/) {}
void FlattenLayer::zero_grad() {}

void FlattenLayer::reset_parameters() {
  input_cache = Tensor();
  output_shape.clear();
  has_forward = false;
  host_stale = false;
}

std::vector<std::pair<Tensor *, Tensor *>> FlattenLayer::get_parameters() { return {}; }

TensorView FlattenLayer::input_view() const {
  if (!has_forward)
    return {};
  return TensorView(input_cache.data(), input_cache.shape(), input_cache.numel());
}

TensorView FlattenLayer::output_view() const {
  if (!has_forward)
    return {};
  return TensorView(input_cache.data(), output_shape, input_cache.numel());
}

std::string FlattenLayer::info() { return "Flatten Layer"; }

std::string FlattenLayer::detailed_info() {
  std::ostringstream out;
  out << info();
  if (has_forward) {
    out << "\nInput shape:";
    for (size_t dimension : input_cache.shape())
      out << " " << dimension;
    out << "\nOutput shape: " << output_shape[0] << " " << output_shape[1];
  }
  return out.str();
}
