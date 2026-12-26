// Training on the GPU must give the same model as training on the CPU. Without a GPU (as in CI, or
// in builds without NNW_ENABLE_WEBGPU) there is nothing to compare and the test passes.
#include "nn/backend/gpu_backend.h"
#include "nn/layers/conv2d_layer.h"
#include "nn/layers/dense_layer.h"
#include "nn/layers/flatten_layer.h"
#include "nn/loss/loss.h"
#include "nn/training/trainer.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

namespace gpu = nnw::backend::gpu;

namespace {

Tensor noise(const std::vector<size_t> &shape, float low, float high, unsigned seed) {
  Tensor result(shape);
  std::mt19937 generator(seed);
  std::uniform_real_distribution<float> distribution(low, high);
  for (size_t i = 0; i < result.numel(); ++i)
    result.data()[i] = distribution(generator);
  return result;
}

// Strides, padding and channel counts that do not fill the blocks of the convolution kernels.
Model make_model() {
  Model model;
  model.add_layer(std::make_unique<Conv2DLayer>(3, 37, 5, 3, nnw::Conv2DOptions{2, 3, 2, 1},
                                                ActivationType::RELU));
  model.add_layer(std::make_unique<Conv2DLayer>(37, 9, 3, 3, nnw::Conv2DOptions{1, 1, 1, 1},
                                                ActivationType::TANH));
  model.add_layer(std::make_unique<FlattenLayer>());
  model.add_layer(std::make_unique<DenseLayer>(9 * 16 * 11, 5, ActivationType::SIGMOID));
  unsigned seed = 1;
  for (const auto &layer : model.layers())
    for (const auto &[parameter, gradient] : layer->get_parameters())
      *parameter = noise(parameter->shape(), -0.1f, 0.1f, seed++);
  return model;
}

std::vector<float> values(Model &model, bool gradients) {
  std::vector<float> result;
  for (const auto &layer : model.layers())
    for (const auto &[parameter, gradient] : layer->get_parameters()) {
      const Tensor &source = gradients ? *gradient : *parameter;
      result.insert(result.end(), source.data(), source.data() + source.numel());
    }
  return result;
}

// Largest difference relative to the largest expected value.
float difference(const std::vector<float> &expected, const std::vector<float> &actual) {
  float worst = 0.0f, scale = 1e-12f;
  for (size_t i = 0; i < expected.size(); ++i) {
    worst = std::max(worst, std::abs(expected[i] - actual[i]));
    scale = std::max(scale, std::abs(expected[i]));
  }
  return worst / scale;
}

struct Outcome {
  std::vector<float> parameters, gradients;
  float loss;
  std::vector<float> callback_losses;
};

enum class Mode { Cpu, Gpu, Alternating };

Outcome run(Mode mode, LossType loss_type, OptimizerType optimizer_type, bool with_callback) {
  const Tensor inputs = noise({11, 3, 32, 32}, -1.0f, 1.0f, 100);
  const Tensor targets = noise({11, 5}, 0.0f, 1.0f, 200);
  Model model = make_model();
  auto loss = create_loss(loss_type);
  auto optimizer = create_optimizer(model, optimizer_type, 0.01f);
  TrainerConfig config;
  config.epochs = 2;
  config.batch_size = 4; // the last batch is smaller
  config.shuffle = false;
  Trainer trainer(&model, loss.get(), optimizer.get(), config);
  Outcome outcome;
  if (with_callback)
    trainer.on_update([&](const TrainingUpdate &update) {
      outcome.callback_losses.push_back(update.loss);
    });
  // 18 steps in total. AdamW amplifies rounding: after some 30 steps even two CPU runs whose initial
  // weights differ by 1e-7 drift apart, and a comparison would no longer say anything.
  for (int round = 0; round < 3; ++round) {
    gpu::set_enabled(mode == Mode::Gpu || (mode == Mode::Alternating && round % 2 == 0));
    outcome.loss = trainer.train_epochs(inputs, targets);
  }
  outcome.parameters = values(model, false);
  outcome.gradients = values(model, true);
  return outcome;
}

} // namespace

int main() {
  gpu::set_enabled(true);
  if (!gpu::enabled()) {
    std::cout << "GPU training tests skipped: no GPU\n";
    return 0;
  }
  if (!gpu::worth_it(1.0)) {
    std::cout << "GPU training tests skipped: run with NNW_GPU=force\n";
    return 0;
  }
  int failures = 0;
  auto check = [&](bool ok, const std::string &what) {
    if (!ok) {
      std::cerr << "FAILED: " << what << "\n";
      ++failures;
    }
  };
  for (LossType loss : {LossType::MSE, LossType::BINARY_CROSS_ENTROPY})
    for (OptimizerType optimizer : {OptimizerType::SGD, OptimizerType::ADAMW}) {
      const Outcome cpu = run(Mode::Cpu, loss, optimizer, true);
      for (Mode mode : {Mode::Gpu, Mode::Alternating})
        for (bool callback : {false, true}) {
          const Outcome other = run(mode, loss, optimizer, callback);
          const float parameters = difference(cpu.parameters, other.parameters);
          const float gradients = difference(cpu.gradients, other.gradients);
          const std::string name = std::string("loss ") + std::to_string(int(loss)) +
                                   ", optimizer " + std::to_string(int(optimizer)) +
                                   (mode == Mode::Gpu ? ", GPU" : ", alternating") +
                                   (callback ? ", callback" : "");
          std::cout << name << ": parameters " << parameters << ", gradients " << gradients
                    << ", loss " << std::abs(cpu.loss - other.loss) << "\n";
          check(parameters < 2e-4f, name + ": parameters");
          check(gradients < 2e-3f, name + ": gradients");
          check(std::abs(cpu.loss - other.loss) < 1e-4f, name + ": loss");
          if (callback)
            check(difference(cpu.callback_losses, other.callback_losses) < 1e-3f,
                  name + ": callback losses");
        }
    }
  return failures;
}
