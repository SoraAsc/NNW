#include "nn/model.h"
#include "nn/shape.h"
#include <stdexcept>
#include <algorithm>
#include <cmath>

namespace {
TensorStats stats_for(const TensorView& view) {
  TensorStats stats;
  stats.count = view.numel();
  if (stats.count == 0) return stats;
  const TensorView& read_view = view;
  const float* values = read_view.data();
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

}

const TensorView& LayerState::parameter(const std::string& name) const {
  for (std::size_t i = 0; i < parameter_names.size(); ++i)
    if (parameter_names[i] == name && i < parameters.size()) return parameters[i];
  throw std::out_of_range("Unknown layer parameter: " + name);
}

const TensorView& LayerState::gradient(const std::string& name) const {
  for (std::size_t i = 0; i < gradient_names.size(); ++i)
    if (gradient_names[i] == name && i < gradients.size()) return gradients[i];
  throw std::out_of_range("Unknown layer gradient: " + name);
}

void Model::add_layer(std::unique_ptr<Layer> layer) {
  if (!layer) throw std::invalid_argument("Model::add_layer: layer cannot be null");
  m_layers.push_back(std::move(layer));
}

std::vector<size_t> Model::infer_output_shape(const std::vector<size_t>& input_shape) const {
  nnw::feature_count(input_shape);
  auto shape = input_shape;
  for (const auto& layer : m_layers) shape = layer->infer_output_shape(shape);
  return shape;
}

Tensor Model::forward(const Tensor& input) {
  Tensor output = input;
  for (const auto& layer : m_layers) output = layer->forward(output);
  return output;
}

Tensor Model::backward(const Tensor& grad_output) {
  Tensor grad = grad_output;
  for (size_t i = m_layers.size(); i-- > 0;) {
    grad = m_layers[i]->backward(grad);
  }
  return grad;
}

void Model::update(float learning_rate) {
  for (const auto& layer : m_layers) layer->update(learning_rate);
}

void Model::clear_state() {
  for (const auto& layer : m_layers) layer->zero_grad();
}

void Model::reset_parameters() {
  for (const auto& layer : m_layers) layer->reset_parameters();
}

std::vector<std::unique_ptr<Layer>>& Model::layers() {
  return m_layers;
}

const std::vector<std::unique_ptr<Layer>>& Model::layers() const {
  return m_layers;
}

ModelInfo Model::inspect() const {
  ModelInfo result;
  for (const auto& layer : m_layers) {
    LayerInfo info;
    info.name = layer->info();
    info.description = layer->detailed_info();
    info.parameter_names = layer->parameter_names();
    for (const auto& parameter : const_cast<Layer*>(layer.get())->get_parameters())
      if (parameter.first) info.parameter_count += parameter.first->numel();
    result.total_parameters += info.parameter_count;
    result.layers.push_back(std::move(info));
  }
  return result;
}

ModelState Model::inspect_state() {
  ModelState result;
  for (const auto& layer : m_layers) {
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
    for (const auto& parameter : layer->get_parameters()) {
      if (parameter.first) {
        state.info.parameter_count += parameter.first->numel();
        state.parameters.emplace_back(parameter.first->data(), parameter.first->shape(),
                                      parameter.first->numel());
        state.parameter_stats.push_back(stats_for(state.parameters.back()));
      }
      if (parameter.second)
        state.gradients.emplace_back(parameter.second->data(), parameter.second->shape(),
                                     parameter.second->numel());
      if (parameter.second)
        state.gradient_stats.push_back(stats_for(state.gradients.back()));
    }
    result.total_parameters += state.info.parameter_count;
    result.layers.push_back(std::move(state));
  }
  return result;
}
