#include "nn/layers/max_pool2d_layer.h"
#include "nn/backend/pooling_backend.h"
#include "nn/shape.h"

#include <sstream>
#include <stdexcept>

MaxPool2DLayer::MaxPool2DLayer(size_t kernel_size) : MaxPool2DLayer(kernel_size, kernel_size) {}

MaxPool2DLayer::MaxPool2DLayer(size_t kernel_height, size_t kernel_width)
    : MaxPool2DLayer(kernel_height, kernel_width, kernel_height, kernel_width) {}

MaxPool2DLayer::MaxPool2DLayer(size_t kernel_height, size_t kernel_width, size_t stride_height,
                               size_t stride_width)
    : window_height(kernel_height), window_width(kernel_width), step_height(stride_height),
      step_width(stride_width) {
  if (window_height == 0 || window_width == 0 || step_height == 0 || step_width == 0)
    throw std::invalid_argument("MaxPool2D kernel dimensions and strides must be positive");
}

std::vector<size_t> MaxPool2DLayer::infer_output_shape(const std::vector<size_t> &shape) const {
  if (shape.size() != 3) throw std::invalid_argument("MaxPool2D expects [channels, height, width]");
  nnw::feature_count(shape);
  if (window_height > shape[1] || window_width > shape[2])
    throw std::invalid_argument("MaxPool2D kernel exceeds the input");
  return {shape[0], (shape[1] - window_height) / step_height + 1,
          (shape[2] - window_width) / step_width + 1};
}

Tensor MaxPool2DLayer::forward(const Tensor &input) {
  has_forward = false;
  if (input.shape().size() != 4 || input.numel() == 0)
    throw std::invalid_argument(
        "MaxPool2D expects a nonempty [batch, channels, height, width] tensor");
  const auto &shape = input.shape();
  auto output_shape = infer_output_shape({shape[1], shape[2], shape[3]});
  output_shape.insert(output_shape.begin(), shape[0]);
  Tensor output(output_shape);
  winners.resize(output.numel());
  nnw::backend::cpu::max_pool2d(input.data(), output.data(), winners.data(), shape[0] * shape[1],
                                shape[2], shape[3], window_height, window_width, step_height,
                                step_width);
  input_cache = input;
  output_cache = output;
  has_forward = true;
  return output;
}

Tensor MaxPool2DLayer::backward(const Tensor &grad_output) {
  if (!has_forward) throw std::logic_error("MaxPool2D backward requires a successful forward pass");
  if (grad_output.shape() != output_cache.shape())
    throw std::invalid_argument("MaxPool2D output gradient has an incompatible shape");
  Tensor grad_input(input_cache.shape());
  // Several windows can share a winner, so these writes must accumulate.
  for (size_t i = 0; i < winners.size(); ++i)
    grad_input.data()[winners[i]] += grad_output.data()[i];
  return grad_input;
}

void MaxPool2DLayer::update(float /*learning_rate*/) {}
void MaxPool2DLayer::zero_grad() {}

void MaxPool2DLayer::reset_parameters() {
  input_cache = Tensor();
  output_cache = Tensor();
  winners.clear();
  has_forward = false;
}

std::vector<std::pair<Tensor *, Tensor *>> MaxPool2DLayer::get_parameters() { return {}; }

TensorView MaxPool2DLayer::input_view() const {
  if (!has_forward) return {};
  return TensorView(input_cache.data(), input_cache.shape(), input_cache.numel());
}

TensorView MaxPool2DLayer::output_view() const {
  if (!has_forward) return {};
  return TensorView(output_cache.data(), output_cache.shape(), output_cache.numel());
}

std::string MaxPool2DLayer::info() {
  std::ostringstream out;
  out << "MaxPool2D Layer: Kernel=" << window_height << "x" << window_width
      << ", Stride=" << step_height << "x" << step_width;
  return out.str();
}

std::string MaxPool2DLayer::detailed_info() { return info() + "\nParameters: 0\nPadding: none"; }

nnw::backend::gpu::DeviceArray
MaxPool2DLayer::forward_gpu(const nnw::backend::gpu::DeviceArray &in, size_t batch,
                            const std::vector<size_t> &sample_shape) {
  using namespace nnw::backend::gpu;
  if (sample_shape.size() != 3) return {};
  const auto out_shape = infer_output_shape(sample_shape);
  const MaxPool2DShape shape{batch,         sample_shape[0], sample_shape[1], sample_shape[2],
                             window_height, window_width,    out_shape[1],    out_shape[2],
                             step_height,   step_width};
  const MaxPool2DResult res = max_pool2d_forward(in, shape);
  if (!res.output.valid() || !res.winners.valid()) return {};
  dev_in = in;
  dev_out = res.output;
  dev_winners = res.winners;
  dev_shape = shape;
  host_stale = true;
  return res.output;
}

nnw::backend::gpu::DeviceArray
MaxPool2DLayer::backward_gpu(const nnw::backend::gpu::DeviceArray &grad, size_t batch,
                             bool need_input_grad) {
  if (!dev_winners.valid() || batch != dev_shape.batch) return {};
  if (!need_input_grad) return dev_in;
  return nnw::backend::gpu::max_pool2d_backward(grad, dev_winners, dev_shape);
}

void MaxPool2DLayer::materialize_host_caches() {
  if (!host_stale) return;
  input_cache = Tensor({dev_shape.batch, dev_shape.channels, dev_shape.height, dev_shape.width});
  output_cache = Tensor(
      {dev_shape.batch, dev_shape.channels, dev_shape.output_height, dev_shape.output_width});
  const bool ok = nnw::backend::gpu::download(dev_in, input_cache.data(), input_cache.numel()) &&
                  nnw::backend::gpu::download(dev_out, output_cache.data(), output_cache.numel());
  if (ok) {
    has_forward = true;
    host_stale = false;
  } else {
    input_cache = Tensor();
    output_cache = Tensor();
    has_forward = false;
  }
}
