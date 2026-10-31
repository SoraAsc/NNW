#include "nn/layers/conv2d_layer.h"
#include "nn/layers/gpu_activation.h"
#include "nn/backend/optimizer_backend.h"

#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {

std::unique_ptr<Activation> elementwise_activation(ActivationType type) {
  if (type == ActivationType::SOFTMAX)
    throw std::invalid_argument(
        "Conv2DLayer requires an elementwise activation; softmax is unsupported");
  return create_activation(type);
}

std::vector<size_t> weight_shape(size_t input_channels, size_t output_channels,
                                 size_t kernel_height, size_t kernel_width,
                                 const nnw::Conv2DOptions &options) {
  if (input_channels == 0 || output_channels == 0 || kernel_height == 0 || kernel_width == 0)
    throw std::invalid_argument(
        "Conv2DLayer channel counts and kernel dimensions must be positive");
  if (options.stride_height == 0 || options.stride_width == 0)
    throw std::invalid_argument("Conv2DLayer strides must be positive");
  return {output_channels, input_channels, kernel_height, kernel_width};
}

} // namespace

std::vector<size_t> Conv2DLayer::infer_output_shape(const std::vector<size_t> &input_shape) const {
  if (input_shape.size() != 3 || input_shape[0] != input_channels())
    throw std::invalid_argument("Conv2DLayer input shape does not match its channels");
  return nnw::conv2d_output_shape(input_shape, output_channels(), kernel_height(), kernel_width(),
                                  convolution_options);
}

Conv2DLayer::Conv2DLayer(size_t input_channels, size_t output_channels, size_t kernel_height,
                         size_t kernel_width, const nnw::Conv2DOptions &options,
                         ActivationType activation_type)
    : convolution_options(options), activation_type(activation_type),
      activation(elementwise_activation(activation_type)),
      weights(weight_shape(input_channels, output_channels, kernel_height, kernel_width, options)),
      biases({output_channels}), grad_weights(weights.shape()), grad_biases(biases.shape()) {
  reset_parameters();
}

Tensor Conv2DLayer::forward(const Tensor &input) {
  has_forward = false;
  host_stale = false;
  Tensor output = nnw::conv2d(input, weights, biases, convolution_options);
  if (activation)
    activation->forward(output);
  input_cache = input;
  output_cache = output;
  has_forward = true;
  return output;
}

Tensor Conv2DLayer::backward(const Tensor &grad_output, bool need_input_grad) {
  materialize_host_caches();
  if (!has_forward)
    throw std::logic_error("Conv2DLayer backward requires a successful forward pass");
  if (grad_output.shape() != output_cache.shape())
    throw std::invalid_argument("Conv2DLayer output gradient has an incompatible shape");
  if (!activation)
    return nnw::conv2d_backward(input_cache, weights, grad_output, grad_weights, grad_biases,
                                convolution_options, need_input_grad);

  Tensor grad = grad_output;
  activation->backward(grad, output_cache);
  return nnw::conv2d_backward(input_cache, weights, grad, grad_weights, grad_biases,
                              convolution_options, need_input_grad);
}

bool Conv2DLayer::gpu_capable() const {
  nnw::backend::gpu::Act act;
  return to_gpu_activation(activation_type, act);
}

double Conv2DLayer::gpu_macs(const std::vector<size_t> &sample_shape) const {
  if (sample_shape.size() != 3 || sample_shape[0] != input_channels())
    return 0.0;
  const std::vector<size_t> out = infer_output_shape(sample_shape);
  return double(out[0]) * out[1] * out[2] * input_channels() * kernel_height() * kernel_width();
}

nnw::backend::gpu::DeviceArray Conv2DLayer::forward_gpu(const nnw::backend::gpu::DeviceArray &in,
                                                        size_t batch,
                                                        const std::vector<size_t> &sample_shape) {
  using namespace nnw::backend::gpu;
  Act act;
  if (!to_gpu_activation(activation_type, act) || sample_shape.size() != 3 ||
      sample_shape[0] != input_channels())
    return {};
  const std::vector<size_t> out_shape = infer_output_shape(sample_shape);
  Conv2DShape s{batch,
                sample_shape[0],
                sample_shape[1],
                sample_shape[2],
                output_channels(),
                kernel_height(),
                kernel_width(),
                out_shape[1],
                out_shape[2],
                convolution_options.stride_height,
                convolution_options.stride_width,
                convolution_options.padding_height,
                convolution_options.padding_width};
  if (in.size() != batch * sample_shape[0] * sample_shape[1] * sample_shape[2])
    return {};
  DeviceArray w = gpu_parameters.weights(weights);
  DeviceArray b = gpu_parameters.biases(biases);
  DeviceArray out = conv2d_forward(in, w, b, s, act);
  if (!out.valid())
    return {};
  dev_in = in;
  dev_out = out;
  dev_weights = w;
  dev_shape = s;
  host_stale = true;
  has_forward = true;
  return out;
}

nnw::backend::gpu::DeviceArray Conv2DLayer::backward_gpu(const nnw::backend::gpu::DeviceArray &grad,
                                                         size_t batch, bool need_input_grad) {
  using namespace nnw::backend::gpu;
  Act act;
  if (!dev_in.valid() || batch != dev_shape.batch || !to_gpu_activation(activation_type, act))
    return {};
  const Conv2DShape &s = dev_shape;
  const size_t outputs = s.batch * s.filters * s.output_height * s.output_width;
  DeviceArray g = grad;
  if (act != Act::Linear)
    g = activation_backward(grad, dev_out, outputs, act);
  DeviceArray gin, gw, gb;
  if (!conv2d_backward(dev_in, dev_weights, g, s, need_input_grad ? &gin : nullptr, gw, gb))
    return {};
  schedule_download(gw, grad_weights.data(), grad_weights.numel());
  schedule_download(gb, grad_biases.data(), grad_biases.numel());
  return need_input_grad ? gin : dev_in;  // without input gradients the result is ignored
}

void Conv2DLayer::materialize_host_caches() {
  if (!host_stale)
    return;
  const auto &s = dev_shape;
  input_cache = Tensor({s.batch, s.channels, s.height, s.width});
  output_cache = Tensor({s.batch, s.filters, s.output_height, s.output_width});
  const bool ok = nnw::backend::gpu::download(dev_in, input_cache.data(), input_cache.numel()) &&
                  nnw::backend::gpu::download(dev_out, output_cache.data(), output_cache.numel());
  if (ok) {
    host_stale = false;
  } else { // reading back is not possible right now (e.g. a WebAssembly call that cannot wait)
    input_cache = Tensor();
    output_cache = Tensor();
  }
}

void Conv2DLayer::update(float learning_rate) {
  if (!std::isfinite(learning_rate) || learning_rate <= 0.0f)
    throw std::invalid_argument("Conv2DLayer learning rate must be finite and positive");
  nnw::backend::cpu::sgd_update(weights.data(), grad_weights.data(), learning_rate,
                                weights.numel());
  nnw::backend::cpu::sgd_update(biases.data(), grad_biases.data(), learning_rate, biases.numel());
}

void Conv2DLayer::zero_grad() {
  grad_weights.zero();
  grad_biases.zero();
}

void Conv2DLayer::reset_parameters() {
  const size_t fan_in = weights.numel() / output_channels();
  const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
  std::mt19937 generator(std::random_device{}());
  std::uniform_real_distribution<float> distribution(-bound, bound);
  for (size_t i = 0; i < weights.numel(); ++i)
    weights.data()[i] = distribution(generator);
  biases.zero();
  zero_grad();
  input_cache = Tensor();
  output_cache = Tensor();
  has_forward = false;
  host_stale = false;
}

std::vector<std::pair<Tensor *, Tensor *>> Conv2DLayer::get_parameters() {
  return {{&weights, &grad_weights}, {&biases, &grad_biases}};
}

std::vector<std::string> Conv2DLayer::parameter_names() const { return {"weights", "bias"}; }

TensorView Conv2DLayer::input_view() const {
  if (!has_forward)
    return {};
  return TensorView(input_cache.data(), input_cache.shape(), input_cache.numel());
}

TensorView Conv2DLayer::output_view() const {
  if (!has_forward)
    return {};
  return TensorView(output_cache.data(), output_cache.shape(), output_cache.numel());
}

std::string Conv2DLayer::info() {
  std::ostringstream out;
  out << "Conv2D Layer: Channels=" << input_channels() << "->" << output_channels()
      << ", Kernel=" << kernel_height() << "x" << kernel_width()
      << ", Activation=" << (activation ? activation->name() : "Linear");
  return out.str();
}

std::string Conv2DLayer::detailed_info() {
  std::ostringstream out;
  out << info() << "\nStride: " << convolution_options.stride_height << "x"
      << convolution_options.stride_width << "\nPadding: " << convolution_options.padding_height
      << "x" << convolution_options.padding_width << "\nWeights: " << weights.numel()
      << "\nBiases: " << biases.numel();
  return out.str();
}

size_t Conv2DLayer::input_channels() const { return weights.shape()[1]; }
size_t Conv2DLayer::output_channels() const { return weights.shape()[0]; }
size_t Conv2DLayer::kernel_height() const { return weights.shape()[2]; }
size_t Conv2DLayer::kernel_width() const { return weights.shape()[3]; }
const nnw::Conv2DOptions &Conv2DLayer::options() const { return convolution_options; }
ActivationType Conv2DLayer::activation_kind() const { return activation_type; }
