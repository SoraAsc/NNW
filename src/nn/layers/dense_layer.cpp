#include "nn/layers/dense_layer.h"
#include "nn/layers/gpu_activation.h"
#include "nn/backend/optimizer_backend.h"
#include <random>
#include <sstream>
#include <iomanip>
#include <stdexcept>

std::vector<size_t> DenseLayer::infer_output_shape(const std::vector<size_t>& input_shape) const {
  if (input_shape != std::vector<size_t>{input_features()})
    throw std::invalid_argument("DenseLayer requires a vector matching its input features; "
                                "use Flatten for spatial inputs");
  return {output_features()};
}

DenseLayer::DenseLayer(size_t in_features, size_t out_features, ActivationType act_type)
  : weights({out_features, in_features}), biases({out_features}),
    grad_weights({out_features, in_features}), grad_biases({out_features}),
    activation_type(act_type)
{
  reset_parameters();

  activation = create_activation(activation_type);
}

void DenseLayer::reset_parameters() {
  const size_t in_features = weights.shape()[1];
  std::mt19937 gen(std::random_device{}());
  std::uniform_real_distribution<float> dis(-1.0f / std::sqrt((float)in_features), 1.0f / std::sqrt((float)in_features));
  for (size_t i = 0; i < weights.numel(); ++i) weights.data()[i] = dis(gen);
  for (size_t i = 0; i < biases.numel(); ++i) biases.data()[i] = 0.0f;
  zero_grad();
  host_stale = false;
}

DenseLayer::~DenseLayer() {} // Tensors are automatically cleaned up by their destructors

size_t DenseLayer::input_features() const { return weights.shape()[1]; }
size_t DenseLayer::output_features() const { return weights.shape()[0]; }
ActivationType DenseLayer::activation_kind() const { return activation_type; }

Tensor DenseLayer::forward(const Tensor& input) {
  // X: [batch, in]
  host_stale = false;
  input_cache = input; // Cache input for backward pass
  // X @ W^T -> [batch, in] @ [in, out] = [batch, out]
  Tensor output = Tensor::matmul(input_cache, Tensor::transpose(weights));
  // + b (row-wise)
  output = Tensor::add_rowwise(output, biases);

  if(activation) activation->forward(output); // In-place activation
  output_cache = output; // Cache output after activation
  return output;
};

Tensor DenseLayer::backward(const Tensor& grad_output, bool need_input_grad) {
  materialize_host_caches();
  // grad_output: [batch, out]
  Tensor grad = grad_output;
  if(activation) activation->backward(grad, output_cache); // In-place modify grad based on activation derivative
  // dW = grad_output^T @ X -> [out, batch] @ [batch, in] = [out, in]
  grad_weights = Tensor::matmul(Tensor::transpose(grad), input_cache); // [out_features, in_features]
  // db = sum over rows of batch/grad_output -> [out]
  grad_biases = Tensor::reduce_sum_rows(grad); // [out_features]
  // dX = grad_output @ W -> [batch, out] @ [out, in] = [batch, in]
  if (!need_input_grad) return Tensor();
  Tensor grad_input = Tensor::matmul(grad, weights); // [batch_size, in_features]
  return grad_input;
};

void DenseLayer::update(float learning_rate) {
  // W := W - lr * dW (in-place to avoid temporary allocations)
  // b := b - lr * db
  float* weights_data = weights.data();
  const float* grad_w_data = grad_weights.data();
  nnw::backend::cpu::sgd_update(weights_data, grad_w_data, learning_rate, weights.numel());
  
  float* biases_data = biases.data();
  const float* grad_b_data = grad_biases.data();
  nnw::backend::cpu::sgd_update(biases_data, grad_b_data, learning_rate, biases.numel());
};

void DenseLayer::zero_grad() {
  grad_weights.zero();
  grad_biases.zero();
}

std::vector<std::pair<Tensor*, Tensor*>> DenseLayer::get_parameters() {
  std::vector<std::pair<Tensor*, Tensor*>> out;
  out.emplace_back(&weights, &grad_weights);
  out.emplace_back(&biases,  &grad_biases);
  return out;
}

std::vector<std::string> DenseLayer::parameter_names() const {
  return {"weights", "bias"};
}

bool DenseLayer::gpu_capable() const {
  nnw::backend::gpu::Act act;
  return to_gpu_activation(activation_type, act);
}

nnw::backend::gpu::DeviceArray DenseLayer::forward_gpu(const nnw::backend::gpu::DeviceArray& in,
                                                       size_t batch,
                                                       const std::vector<size_t>& sample_shape) {
  using namespace nnw::backend::gpu;
  Act act;
  size_t features = 1;
  for (size_t d : sample_shape) features *= d;
  if (!to_gpu_activation(activation_type, act) || features != input_features() ||
      in.size() != batch * features)
    return {};
  DeviceArray w = gpu_parameters.weights(weights);
  DeviceArray b = gpu_parameters.biases(biases);
  const size_t I = input_features(), O = output_features();
  // out[b,o] = act(sum_k x[b,k] * W[o,k] + bias[o])
  DeviceArray out = gemm(in, w, &b, batch, O, I, I, 1, 1, I, act);
  if (!out.valid()) return {};
  dev_in = in;
  dev_out = out;
  dev_weights = w;
  dev_batch = batch;
  host_stale = true;
  return out;
}

nnw::backend::gpu::DeviceArray DenseLayer::backward_gpu(const nnw::backend::gpu::DeviceArray& grad,
                                                        size_t batch, bool need_input_grad) {
  using namespace nnw::backend::gpu;
  Act act;
  if (!dev_in.valid() || batch != dev_batch || !to_gpu_activation(activation_type, act)) return {};
  const size_t I = input_features(), O = output_features();
  DeviceArray g = grad;
  if (act != Act::Linear) g = activation_backward(grad, dev_out, batch * O, act);
  // dW[o,k] = sum_b g[b,o] * x[b,k];  db[o] = sum_b g[b,o]
  DeviceArray dw = gemm(g, dev_in, nullptr, O, I, batch, 1, O, I, 1, Act::Linear);
  DeviceArray db = column_sums(g, batch, O);
  if (!dw.valid() || !db.valid()) return {};
  schedule_download(dw, grad_weights.data(), O * I);
  schedule_download(db, grad_biases.data(), O);
  if (!need_input_grad) return dev_in;  // placeholder: caller ignores it
  // dX[b,k] = sum_o g[b,o] * W[o,k]
  return gemm(g, dev_weights, nullptr, batch, I, O, O, 1, I, 1, Act::Linear);
}

void DenseLayer::materialize_host_caches() {
  if (!host_stale) return;
  input_cache = Tensor({dev_batch, input_features()});
  output_cache = Tensor({dev_batch, output_features()});
  const bool ok = nnw::backend::gpu::download(dev_in, input_cache.data(), input_cache.numel()) &&
                  nnw::backend::gpu::download(dev_out, output_cache.data(), output_cache.numel());
  if (ok) {
    host_stale = false;
  } else { // reading back is not possible right now (e.g. a WebAssembly call that cannot wait)
    input_cache = Tensor();
    output_cache = Tensor();
  }
}

TensorView DenseLayer::input_view() const {
  if (input_cache.numel() == 0) return {};
  return TensorView(input_cache.data(), input_cache.shape(), input_cache.numel());
}

TensorView DenseLayer::output_view() const {
  if (output_cache.numel() == 0) return {};
  return TensorView(output_cache.data(), output_cache.shape(), output_cache.numel());
}

std::string DenseLayer::info() {
  std::ostringstream oss;
  oss << "Dense Layer: ";
  oss << "Output=" << weights.shape()[0] << ", ";
  oss << "Weights=" << weights.numel() << ", ";
  oss << "Biases=" << biases.numel() << ", ";
  oss << "Activation=" << (activation ? activation->name() : "None");
  return oss.str();
}

std::string DenseLayer::detailed_info() {
  std::ostringstream oss;
  oss << "Dense Layer:\n";
  oss << "Input shape: ";
  for (auto s : input_cache.shape()) oss << s << " ";
  oss << "\nWeights (" << weights.shape()[0] << "x" << weights.shape()[1] << "):\n";

  for (size_t i = 0; i < weights.numel(); ++i) {
    oss << std::fixed << std::setprecision(3) << weights.data()[i] << " ";
    if ((i+1) % weights.shape()[1] == 0) oss << "\n";
  }

  oss << "Bias (" << biases.numel() << "): ";
  for (size_t i = 0; i < biases.numel(); ++i) oss << biases.data()[i] << " ";
  oss << "\n";

  oss << "Last input cache (" << input_cache.numel() << "): ";
  for (size_t i = 0; i < input_cache.numel(); ++i) oss << input_cache.data()[i] << " ";
  oss << "\n";

  return oss.str();
}
