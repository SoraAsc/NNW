#include "nn/model.h"
#include <stdexcept>

Model::~Model() {
  for (Layer* layer : m_layers) delete layer;
}

void Model::add_layer(Layer* layer) {
  if (!layer) throw std::invalid_argument("Model::add_layer: layer cannot be null");
  m_layers.push_back(layer);
}

Tensor Model::forward(const Tensor& input) {
  Tensor output = input;
  for (Layer* layer : m_layers) output = layer->forward(output);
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
  for (Layer* layer : m_layers) layer->update(learning_rate);
}

void Model::clear_state() {
  for (Layer* layer : m_layers) layer->zero_grad();
}

void Model::reset_parameters() {
  for (Layer* layer : m_layers) layer->reset_parameters();
}

std::vector<Layer*>& Model::layers() {
  return m_layers;
}
