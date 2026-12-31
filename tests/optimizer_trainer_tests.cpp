#include "nn/layers/dense_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/training/optimizer/sgd_optimizer.h"
#include "nn/training/trainer.h"
#include "test_helpers.h"

#include <memory>
#include <vector>

static int train_with_optimizer(bool adamw) {
  Model model;
  model.add_layer(std::make_unique<DenseLayer>(1, 1, ActivationType::LINEAR));
  // Make the starting point deterministic and deliberately imperfect.
  for (const auto &layer : model.layers()) {
    for (auto &[parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      parameter->zero();
    }
  }
  MSELoss loss;
  std::unique_ptr<Optimizer> optimizer;
  if (adamw)
    optimizer = std::make_unique<AdamW>(model, 0.05f);
  else
    optimizer = std::make_unique<SGD>(model, 0.05f);
  TrainerConfig config;
  config.epochs = 100;
  config.batch_size = 2;
  config.shuffle = false;
  Trainer trainer(&model, &loss, optimizer.get(), config);
  size_t callback_count = 0;
  size_t last_step = 0;
  float callback_loss = -1.0f;
  trainer.on_update([&](const TrainingUpdate &update) {
    ++callback_count;
    last_step = update.step;
    callback_loss = update.loss;
    if (update.state.layers.empty()) callback_loss = -2.0f;
    if (!update.state.layers.empty()) {
      try {
        (void)update.state.layers[0].parameter("weights");
        (void)update.state.layers[0].gradient("weights");
      } catch (...) {
        callback_loss = -3.0f;
      }
    }
  });

  const Tensor inputs(std::vector<float>{0.0f, 1.0f}, {2, 1});
  const Tensor targets(std::vector<float>{0.0f, 1.0f}, {2, 1});

  const float before = loss.forward(model.forward(Tensor(std::vector<float>{0.0f, 1.0f}, {2, 1})),
                                    Tensor(std::vector<float>{0.0f, 1.0f}, {2, 1}));
  trainer.train_epochs(inputs, targets);
  if (callback_count != config.epochs || last_step != config.epochs || callback_loss < 0.0f)
    return 1;
  const float after = loss.forward(model.forward(Tensor(std::vector<float>{0.0f, 1.0f}, {2, 1})),
                                   Tensor(std::vector<float>{0.0f, 1.0f}, {2, 1}));
  return after < before ? 0 : 1;
}

static int train_direct_batch() {
  Model model;
  model.add_layer(std::make_unique<DenseLayer>(1, 1, ActivationType::LINEAR));
  for (const auto &layer : model.layers())
    for (auto &[parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      parameter->zero();
    }
  MSELoss loss;
  SGD optimizer(model, 0.05f);
  TrainerConfig config;
  config.shuffle = false;
  Trainer trainer(&model, &loss, &optimizer, config);
  Tensor inputs(std::vector<float>{0.0f, 1.0f}, {2, 1});
  Tensor targets(std::vector<float>{0.0f, 1.0f}, {2, 1});
  const float before = loss.forward(model.forward(inputs), targets);
  trainer.train_batch(inputs, targets);
  const float after = loss.forward(model.forward(inputs), targets);
  return after < before ? 0 : 1;
}

static int reject_invalid_batches() {
  Model model;
  model.add_layer(std::make_unique<DenseLayer>(1, 1, ActivationType::LINEAR));
  MSELoss loss;
  SGD optimizer(model, 0.01f);
  Trainer trainer(&model, &loss, &optimizer);
  bool threw = false;
  try {
    trainer.train_batch(Tensor({2, 1}), Tensor({1, 1}));
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  return threw ? 0 : 1;
}

int main() {
  int failures = 0;
  failures += train_with_optimizer(false);
  failures += train_with_optimizer(true);
  failures += train_direct_batch();
  failures += reject_invalid_batches();
  return finish_tests(failures);
}
