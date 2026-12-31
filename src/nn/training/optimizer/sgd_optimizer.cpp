#include "nn/training/optimizer/sgd_optimizer.h"
#include <stdexcept>

SGD::SGD(Model &model, float learning_rate) : m_model(model), m_learning_rate(learning_rate) {}

void SGD::step() {
  // Update model parameters using SGD
  m_model.update(m_learning_rate);
}

void SGD::zero_grad() {
  // Clear gradients in all layers
  m_model.clear_state();
}

void SGD::step_on_device() {
  std::vector<GpuParameter *> parameters;
  std::vector<nnw::backend::gpu::TrainedArray> arrays;
  for (const auto &layer : m_model.layers())
    for (GpuParameter *parameter : layer->gpu_parameters()) {
      parameters.push_back(parameter);
      arrays.push_back({parameter->value, parameter->gradient, {}, {}});
    }
  if (!nnw::backend::gpu::sgd_step(arrays, m_learning_rate))
    throw std::runtime_error("SGD: GPU step failed");
  for (size_t i = 0; i < parameters.size(); ++i) {
    parameters[i]->value = arrays[i].value;
    parameters[i]->value_stale = true;
  }
}
