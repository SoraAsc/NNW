#pragma once
#include "nn/model.h"
#include "nn/loss/loss.h"
#include "nn/training/optimizer/optimizer.h"
#include <random>

struct TrainerConfig {
  size_t epochs = 10;
  size_t batch_size = 32;
  bool shuffle = true;
};

class Trainer {
public:
  Trainer(Model* model, Loss* loss, Optimizer* optimizer, const TrainerConfig& config = TrainerConfig());
  ~Trainer();

  void train(const Tensor& inputs, const Tensor& targets);

  // Train for the configured number of epochs and return the final epoch loss.
  float train_epochs(const Tensor& inputs, const Tensor& targets);

  // Train for one epoch and return its average loss.
  float train_epoch(const Tensor& inputs, const Tensor& targets);

  // Train directly from already batched, contiguous tensors.
  float train_batch(const Tensor& batch_inputs, const Tensor& batch_targets);
  // TensorViews in the callback are valid only while it is running.
  void on_update(TrainingUpdateCallback callback);

  Model* get_model() { return m_model; }
private:
  Model* m_model;
  Loss* m_loss;
  Optimizer* m_optimizer;
  TrainerConfig m_config;
  std::mt19937 m_rng;
  std::size_t m_step = 0;
  std::size_t m_epoch = 0;
  TrainingUpdateCallback m_update_callback;

};
