#include "nn/model.h"
#include "nn/backend/gpu_backend.h"
#include "nn/shape.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
TensorStats stats_for(const TensorView &view) {
  TensorStats stats;
  stats.count = view.numel();
  if (stats.count == 0) return stats;
  const TensorView &read_view = view;
  const float *values = read_view.data();
  stats.min = stats.max = values[0];
  float sum = 0.0f;
  for (std::size_t i = 0; i < stats.count; ++i) {
    stats.min = std::min(stats.min, values[i]);
    stats.max = std::max(stats.max, values[i]);
    sum += values[i];
  }
  stats.mean = sum / static_cast<float>(stats.count);
  float squared = 0.0f;
  for (std::size_t i = 0; i < stats.count; ++i) {
    const float difference = values[i] - stats.mean;
    squared += difference * difference;
  }
  stats.stddev = std::sqrt(squared / static_cast<float>(stats.count));
  return stats;
}

} // namespace

const TensorView &LayerState::parameter(const std::string &name) const {
  for (std::size_t i = 0; i < parameter_names.size(); ++i)
    if (parameter_names[i] == name && i < parameters.size()) return parameters[i];
  throw std::out_of_range("Unknown layer parameter: " + name);
}

const TensorView &LayerState::gradient(const std::string &name) const {
  for (std::size_t i = 0; i < gradient_names.size(); ++i)
    if (gradient_names[i] == name && i < gradients.size()) return gradients[i];
  throw std::out_of_range("Unknown layer gradient: " + name);
}

void Model::add_layer(std::unique_ptr<Layer> layer) {
  if (!layer) throw std::invalid_argument("Model::add_layer: layer cannot be null");
  m_layers.push_back(std::move(layer));
}

std::vector<size_t> Model::infer_output_shape(const std::vector<size_t> &input_shape) const {
  nnw::feature_count(input_shape);
  auto shape = input_shape;
  for (const auto &layer : m_layers) shape = layer->infer_output_shape(shape);
  return shape;
}

bool Model::gpu_plan(const std::vector<size_t> &sample_shape, size_t batch, double *macs) const {
  namespace gpu = nnw::backend::gpu;
  if (m_layers.empty() || !gpu::enabled()) return false;
  std::vector<size_t> shape = sample_shape;
  double total = 0.0;
  try {
    for (const auto &layer : m_layers) {
      if (!layer->gpu_capable()) return false;
      total += layer->gpu_macs(shape);
      shape = layer->infer_output_shape(shape);
    }
  } catch (const std::exception &) {
    return false; // let the CPU path report the shape error
  }
  if (macs) *macs = total * static_cast<double>(batch);
  return gpu::worth_it(total * static_cast<double>(batch));
}

bool Model::forward_device(nnw::backend::gpu::DeviceArray &x, size_t batch,
                           const std::vector<size_t> &sample_shape, std::vector<size_t> &shape) {
  shape = sample_shape;
  for (const auto &layer : m_layers) {
    x = layer->forward_gpu(x, batch, shape);
    if (!x.valid()) return false;
    shape = layer->infer_output_shape(shape);
  }
  return true;
}

bool Model::try_forward_gpu(const Tensor &input, Tensor &output) {
  namespace gpu = nnw::backend::gpu;
  if (input.shape().size() < 2 || input.numel() == 0) return false;
  const size_t batch = input.shape()[0];
  const std::vector<size_t> sample_shape(input.shape().begin() + 1, input.shape().end());
  if (!gpu_plan(sample_shape, batch, nullptr)) return false;

  const gpu::DeviceArray x = train_forward(input.data(), batch, sample_shape);
  if (!x.valid()) return false;
  const std::vector<size_t> shape = infer_output_shape(sample_shape);
  std::vector<size_t> out_shape{batch};
  out_shape.insert(out_shape.end(), shape.begin(), shape.end());
  Tensor result(out_shape);
  if (!gpu::download(x, result.data(), result.numel())) {
    m_last_forward_gpu = false;
    return false;
  }
  output = std::move(result);
  return true;
}

nnw::backend::gpu::DeviceArray Model::train_forward(const float *input, size_t batch,
                                                    const std::vector<size_t> &sample_shape) {
  namespace gpu = nnw::backend::gpu;
  m_last_forward_gpu = false;
  if (!gpu_plan(sample_shape, batch, nullptr)) return {};
  gpu::DeviceArray x = gpu::upload(input, batch * nnw::feature_count(sample_shape));
  std::vector<size_t> shape;
  if (!x.valid() || !forward_device(x, batch, sample_shape, shape)) return {};
  m_last_forward_gpu = true;
  m_gpu_batch = batch;
  m_gpu_sample_shape = sample_shape;
  return x;
}

void Model::train_backward(const nnw::backend::gpu::DeviceArray &grad_output) {
  if (!m_last_forward_gpu)
    throw std::logic_error("Model::train_backward requires a successful train_forward");
  backward_device(grad_output, false);
}

void Model::sync_from_device() {
  namespace gpu = nnw::backend::gpu;
  bool stale = false;
  for (const auto &layer : m_layers) {
    const auto host = layer->get_parameters();
    const auto device = layer->gpu_parameters();
    for (size_t i = 0; i < device.size(); ++i) {
      stale |= device[i]->value_stale || device[i]->gradient_stale;
      if (device[i]->value_stale)
        gpu::schedule_download(device[i]->value, host[i].first->data(), host[i].first->numel());
      if (device[i]->gradient_stale)
        gpu::schedule_download(device[i]->gradient, host[i].second->data(),
                               host[i].second->numel());
    }
  }
  if (!stale) return;
  if (!gpu::flush_downloads()) throw std::runtime_error("Model: GPU readback failed");
  for (const auto &layer : m_layers) {
    const auto host = layer->get_parameters();
    const auto device = layer->gpu_parameters();
    for (size_t i = 0; i < device.size(); ++i) device[i]->synced(*host[i].first);
  }
}

bool Model::forward_pair(Model &first, Model &second, const Tensor &input, Tensor &first_output,
                         Tensor &second_output) {
  namespace gpu = nnw::backend::gpu;
  first.m_last_forward_gpu = false;
  second.m_last_forward_gpu = false;
  if (input.shape().size() < 2 || input.numel() == 0) return false;
  const size_t batch = input.shape()[0];
  const std::vector<size_t> sample_shape(input.shape().begin() + 1, input.shape().end());
  double a = 0.0, b = 0.0;
  // Plan both without the size threshold individually: the decision is on the combined work.
  if (first.m_layers.empty() || second.m_layers.empty()) return false;
  first.gpu_plan(sample_shape, batch, &a);
  second.gpu_plan(sample_shape, batch, &b);
  auto capable = [&](Model &m) {
    for (const auto &layer : m.m_layers)
      if (!layer->gpu_capable()) return false;
    return true;
  };
  if (!gpu::enabled() || !capable(first) || !capable(second) || !gpu::worth_it(a + b)) return false;

  gpu::DeviceArray x = gpu::upload(input.data(), input.numel());
  if (!x.valid()) return false;
  gpu::DeviceArray xa = x, xb = x;
  std::vector<size_t> shape_a, shape_b;
  if (!first.forward_device(xa, batch, sample_shape, shape_a) ||
      !second.forward_device(xb, batch, sample_shape, shape_b))
    return false;
  std::vector<size_t> out_a{batch}, out_b{batch};
  out_a.insert(out_a.end(), shape_a.begin(), shape_a.end());
  out_b.insert(out_b.end(), shape_b.begin(), shape_b.end());
  Tensor ra(out_a), rb(out_b);
  gpu::schedule_download(xa, ra.data(), ra.numel());
  gpu::schedule_download(xb, rb.data(), rb.numel());
  if (!gpu::flush_downloads()) return false;
  first_output = std::move(ra);
  second_output = std::move(rb);
  for (Model *m : {&first, &second}) {
    m->m_last_forward_gpu = true;
    m->m_gpu_batch = batch;
    m->m_gpu_sample_shape = sample_shape;
  }
  return true;
}

Tensor Model::forward(const Tensor &input) {
  m_last_forward_gpu = false;
  {
    Tensor gpu_output;
    if (try_forward_gpu(input, gpu_output)) return gpu_output;
  }
  sync_from_device();
  Tensor output = input;
  for (const auto &layer : m_layers) output = layer->forward(output);
  return output;
}

nnw::backend::gpu::DeviceArray Model::backward_device(nnw::backend::gpu::DeviceArray grad,
                                                      bool need_input_grad) {
  for (size_t i = m_layers.size(); i-- > 0;) {
    grad = m_layers[i]->backward_gpu(grad, m_gpu_batch, i != 0 || need_input_grad);
    if (!grad.valid()) throw std::runtime_error("Model::backward: GPU backward pass failed");
  }
  return grad;
}

Tensor Model::backward_gpu(const Tensor &grad_output, bool need_input_grad) {
  namespace gpu = nnw::backend::gpu;
  if (grad_output.shape().empty() || grad_output.shape()[0] != m_gpu_batch)
    throw std::invalid_argument("Model::backward: gradient batch does not match the last forward");
  const gpu::DeviceArray grad =
      backward_device(gpu::upload(grad_output.data(), grad_output.numel()), need_input_grad);
  Tensor input_grad;
  if (need_input_grad) {
    std::vector<size_t> shape{m_gpu_batch};
    shape.insert(shape.end(), m_gpu_sample_shape.begin(), m_gpu_sample_shape.end());
    input_grad = Tensor(shape);
    gpu::schedule_download(grad, input_grad.data(), input_grad.numel());
  }
  sync_from_device();
  if (need_input_grad && !gpu::flush_downloads())
    throw std::runtime_error("Model::backward: GPU readback failed");
  return input_grad;
}

Tensor Model::backward(const Tensor &grad_output, bool need_input_grad) {
  if (m_last_forward_gpu) return backward_gpu(grad_output, need_input_grad);
  Tensor grad = grad_output;
  for (size_t i = m_layers.size(); i-- > 0;) {
    grad = m_layers[i]->backward(grad, i != 0 || need_input_grad);
  }
  return grad;
}

void Model::update(float learning_rate) {
  for (const auto &layer : m_layers) layer->update(learning_rate);
}

void Model::clear_state() {
  for (const auto &layer : m_layers) layer->zero_grad();
}

void Model::reset_parameters() {
  m_last_forward_gpu = false;
  for (const auto &layer : m_layers) layer->reset_parameters();
}

void Model::set_training(bool training) {
  for (const auto &layer : m_layers) layer->set_training(training);
}

std::vector<std::unique_ptr<Layer>> &Model::layers() { return m_layers; }

const std::vector<std::unique_ptr<Layer>> &Model::layers() const { return m_layers; }

ModelInfo Model::inspect() const {
  ModelInfo result;
  for (const auto &layer : m_layers) {
    LayerInfo info;
    info.name = layer->info();
    info.description = layer->detailed_info();
    info.parameter_names = layer->parameter_names();
    for (const auto &parameter : const_cast<Layer *>(layer.get())->get_parameters())
      if (parameter.first) info.parameter_count += parameter.first->numel();
    result.total_parameters += info.parameter_count;
    result.layers.push_back(std::move(info));
  }
  return result;
}

ModelState Model::inspect_state() {
  ModelState result;
  for (const auto &layer : m_layers) {
    layer->materialize_host_caches();
    LayerState state;
    state.info.name = layer->info();
    state.info.description = layer->detailed_info();
    state.parameter_names = layer->parameter_names();
    state.info.parameter_names = state.parameter_names;
    state.gradient_names = state.parameter_names;
    state.input = layer->input_view();
    state.output = layer->output_view();
    if (state.input.numel() != 0) state.input_stats = stats_for(state.input);
    if (state.output.numel() != 0) state.output_stats = stats_for(state.output);
    for (const auto &parameter : layer->get_parameters()) {
      if (parameter.first) {
        state.info.parameter_count += parameter.first->numel();
        state.parameters.emplace_back(parameter.first->data(), parameter.first->shape(),
                                      parameter.first->numel());
        state.parameter_stats.push_back(stats_for(state.parameters.back()));
      }
      if (parameter.second)
        state.gradients.emplace_back(parameter.second->data(), parameter.second->shape(),
                                     parameter.second->numel());
      if (parameter.second) state.gradient_stats.push_back(stats_for(state.gradients.back()));
    }
    result.total_parameters += state.info.parameter_count;
    result.layers.push_back(std::move(state));
  }
  return result;
}
