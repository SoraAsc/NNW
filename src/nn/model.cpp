#include "nn/model.h"
#include <stdexcept>

void Model::add_layer(std::unique_ptr<Layer> layer) {
  if (!layer) throw std::invalid_argument("Model::add_layer: layer cannot be null");
  m_layers.push_back(std::move(layer));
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
    state.gradient_names = state.parameter_names;
    for (const auto& parameter : layer->get_parameters()) {
      if (parameter.first) {
        state.info.parameter_count += parameter.first->numel();
        state.parameters.emplace_back(parameter.first->data(), parameter.first->shape(),
                                      parameter.first->numel());
      }
      if (parameter.second)
        state.gradients.emplace_back(parameter.second->data(), parameter.second->shape(),
                                     parameter.second->numel());
    }
    result.total_parameters += state.info.parameter_count;
    result.layers.push_back(std::move(state));
  }
  return result;
}
