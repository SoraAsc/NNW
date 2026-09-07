#include "nn/layers/dense_layer.h"
#include "nn/model.h"
#include "nn/loss/mse_loss.h"
#include "nn/training/optimizer/sgd_optimizer.h"
#include "nn/training/trainer.h"

#include <iostream>
#include <memory>

int main() {
  Model model;
  model.add_layer(std::make_unique<DenseLayer>(4, 8, ActivationType::RELU));
  model.add_layer(std::make_unique<DenseLayer>(8, 2, ActivationType::SOFTMAX));

  Tensor input(std::vector<float>{1.0f, 0.5f, -0.25f, 2.0f}, {1, 4});
  (void)model.forward(input);

  const ModelInfo info = model.inspect();
  std::cout << "Model summary\n";
  for (std::size_t i = 0; i < info.layers.size(); ++i) {
    const auto& layer = info.layers[i];
    std::cout << "Layer " << i << ": " << layer.name
              << " | parameters=" << layer.parameter_count << '\n';
  }
  std::cout << "Total parameters: " << info.total_parameters << "\n\n";

  ModelState state = model.inspect_state();
  std::cout << "Model state\n";
  for (std::size_t i = 0; i < state.layers.size(); ++i) {
    const auto& layer = state.layers[i];
    std::cout << "Layer " << i << "\n";
    for (std::size_t p = 0; p < layer.parameters.size(); ++p) {
      const auto& weights = layer.parameters[p];
      const std::string parameter_name =
          p < layer.parameter_names.size() ? layer.parameter_names[p] : "parameter";
      std::cout << "  " << parameter_name << " shape=[";
      for (std::size_t axis = 0; axis < weights.shape().size(); ++axis) {
        if (axis != 0) std::cout << ", ";
        std::cout << weights.shape()[axis];
      }
      std::cout << "] first=" << weights[0] << '\n';
      const auto& stats = layer.parameter_stats[p];
      std::cout << "    mean=" << stats.mean << " min=" << stats.min
                << " max=" << stats.max << " stddev=" << stats.stddev << '\n';
    }
    std::cout << "  gradients=" << layer.gradients.size() << '\n';
  if (layer.output.numel() != 0) {
      std::cout << "  output elements=" << layer.output.numel()
                << " mean=" << layer.output_stats.mean
                << " min=" << layer.output_stats.min
                << " max=" << layer.output_stats.max << '\n';
    }
  }

  MSELoss loss;
  SGD optimizer(model, 0.01f);
  TrainerConfig config;
  config.epochs = 1;
  config.batch_size = 1;
  config.shuffle = false;
  Trainer trainer(&model, &loss, &optimizer, config);
  trainer.on_update([](const TrainingUpdate& update) {
    std::cout << "Update step=" << update.step
              << " loss=" << update.loss
              << " layers=" << update.state.layers.size() << '\n';
  });
  Tensor target(std::vector<float>{0.0f, 1.0f}, {1, 2});
  trainer.train_batch(input, target);

  return 0;
}
