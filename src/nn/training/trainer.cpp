#include "nn/training/trainer.h"
#include <stdexcept>
#include <algorithm>

Trainer::Trainer(Model* model, Loss* loss, Optimizer* optimizer, const TrainerConfig& config)
  : m_model(model), m_loss(loss), m_optimizer(optimizer), m_config(config), m_rng(std::random_device{}()) {}

Trainer::~Trainer() = default;

float Trainer::train_batch(const Tensor& inputs, const Tensor& targets) {
  if (inputs.shape().empty() || targets.shape().empty())
    throw std::invalid_argument("Batched inputs and targets must have a batch dimension");
  if (inputs.numel() == 0 || targets.numel() == 0)
    throw std::invalid_argument("Batched inputs and targets cannot be empty");
  if (inputs.shape()[0] != targets.shape()[0])
    throw std::invalid_argument("Batched inputs and targets must have the same batch size");
  if (inputs.shape()[0] == 0)
    throw std::invalid_argument("Batch size must be greater than zero");

  m_optimizer->zero_grad();
  // Forward pass
  Tensor predictions = m_model->forward(inputs);
  float loss_value = m_loss->forward(predictions, targets);

  // Backward pass
  Tensor loss_grad = m_loss->backward(predictions, targets);
  m_model->backward(loss_grad, false);

  m_optimizer->step(); // Update parameters

  ++m_step;
  if (m_update_callback) {
    TrainingUpdate update;
    update.step = m_step;
    update.epoch = m_epoch;
    update.loss = loss_value;
    update.state = m_model->inspect_state();
    m_update_callback(update);
  }

  return loss_value;
}

void Trainer::on_update(TrainingUpdateCallback callback) {
  m_update_callback = std::move(callback);
}

void Trainer::train(const Tensor& inputs, const Tensor& targets) {
  train_epochs(inputs, targets);
}

float Trainer::train_epochs(const Tensor& inputs, const Tensor& targets) {
  float final_loss = 0.0f;
  for (size_t epoch = 0; epoch < m_config.epochs; ++epoch) {
    m_epoch = epoch;
    final_loss = train_epoch(inputs, targets);
  }
  return final_loss;
}

float Trainer::train_epoch(const Tensor& inputs, const Tensor& targets) {
  if (inputs.shape().empty() || targets.shape().empty() || inputs.shape()[0] == 0)
    throw std::invalid_argument("Training dataset cannot be empty");
  if (inputs.shape()[0] != targets.shape()[0])
    throw std::invalid_argument("Mismatched input and target batch sizes");
  if (inputs.numel() == 0 || targets.numel() == 0)
    throw std::invalid_argument("Training tensors cannot be empty");
  size_t dataset_size = inputs.shape()[0];
  size_t batch_size = std::max<size_t>(1, m_config.batch_size);
  size_t num_batches = (dataset_size + batch_size - 1) / batch_size;

  std::vector<size_t> indices(dataset_size);
  for (size_t i = 0; i < dataset_size; ++i) indices[i] = i;

  if (m_config.shuffle) std::shuffle(indices.begin(), indices.end(), m_rng);

  float epoch_loss = 0.0f;
  for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
    size_t start = batch_idx * batch_size;
    size_t end = std::min(start + batch_size, dataset_size);

    std::vector<size_t> batch_indices(indices.begin() + start, indices.begin() + end);
    epoch_loss += train_batch(inputs.gather(batch_indices), targets.gather(batch_indices));
  }
  return epoch_loss / static_cast<float>(num_batches);
}
