#include "nn/training/trainer.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
// Batches sent to the GPU before waiting for it. Waiting on every batch would leave the GPU idle
// while the CPU prepares the next one; each extra batch in flight keeps its own copy of the inputs
// in memory, and more than two gain almost nothing.
constexpr size_t kMaxQueuedBatches = 2;

void require_samples(const std::vector<size_t> &inputs, const std::vector<size_t> &targets) {
  if (inputs.empty() || targets.empty() || inputs[0] == 0)
    throw std::invalid_argument("Training dataset cannot be empty");
  if (inputs[0] != targets[0])
    throw std::invalid_argument("Mismatched input and target batch sizes");
}

// Copies the selected samples one after the other.
void gather(const float *data, size_t stride, const size_t *indices, size_t count, float *out) {
  for (size_t i = 0; i < count; ++i)
    std::copy_n(data + indices[i] * stride, stride, out + i * stride);
}
} // namespace

size_t Trainer::Samples::stride() const {
  size_t values = 1;
  for (size_t i = 1; i < shape.size(); ++i) values *= shape[i];
  return values;
}

Trainer::Trainer(Model *model, Loss *loss, Optimizer *optimizer, const TrainerConfig &config)
    : m_model(model), m_loss(loss), m_optimizer(optimizer), m_config(config),
      m_rng(std::random_device{}()) {}

Trainer::~Trainer() = default;

float Trainer::train_batch(const Tensor &inputs, const Tensor &targets) {
  if (inputs.shape().empty() || targets.shape().empty())
    throw std::invalid_argument("Batched inputs and targets must have a batch dimension");
  if (inputs.numel() == 0 || targets.numel() == 0)
    throw std::invalid_argument("Batched inputs and targets cannot be empty");
  if (inputs.shape()[0] != targets.shape()[0])
    throw std::invalid_argument("Batched inputs and targets must have the same batch size");
  if (inputs.shape()[0] == 0) throw std::invalid_argument("Batch size must be greater than zero");

  float loss_value;
  if (step_on_device(inputs.data(), inputs.shape(), targets.data(), targets.shape())) {
    finish();
    loss_value = collect_losses();
  } else {
    loss_value = step_on_host(inputs, targets);
  }
  notify(loss_value);
  return loss_value;
}

float Trainer::step_on_host(const Tensor &inputs, const Tensor &targets) {
  m_model->sync_from_device();
  m_optimizer->zero_grad();
  // Forward pass
  Tensor predictions = m_model->forward(inputs);
  float loss_value = m_loss->forward(predictions, targets);

  // Backward pass
  Tensor loss_grad = m_loss->backward(predictions, targets);
  m_model->backward(loss_grad, false);

  m_optimizer->step(); // Update parameters
  return loss_value;
}

bool Trainer::step_on_device(const float *inputs, const std::vector<size_t> &input_shape,
                             const float *targets, const std::vector<size_t> &target_shape) {
  namespace gpu = nnw::backend::gpu;
  if (!gpu::enabled() || !m_loss->runs_on_device() || !m_optimizer->runs_on_device() ||
      input_shape.size() < 2)
    return false;
  const size_t batch = input_shape[0];
  const std::vector<size_t> sample_shape(input_shape.begin() + 1, input_shape.end());
  std::vector<size_t> output_shape;
  try {
    output_shape = m_model->infer_output_shape(sample_shape);
  } catch (const std::exception &) {
    return false; // the CPU path reports the shape error
  }
  output_shape.insert(output_shape.begin(), batch);
  if (output_shape != target_shape) return false; // the same

  const gpu::DeviceArray predictions = m_model->train_forward(inputs, batch, sample_shape);
  if (!predictions.valid()) return false;
  const size_t count = predictions.size();
  const gpu::LossResult loss = m_loss->on_device(predictions, gpu::upload(targets, count), count);
  if (!loss.gradient.valid()) return false;
  m_model->train_backward(loss.gradient);
  m_optimizer->step_on_device();
  m_queued.push_back({loss.partial_sums, count});
  return true;
}

float Trainer::collect_losses() {
  namespace gpu = nnw::backend::gpu;
  if (m_queued.empty()) return 0.0f;
  const std::vector<QueuedLoss> queued = std::move(m_queued);
  m_queued.clear();
  std::vector<std::vector<float>> sums;
  for (const QueuedLoss &loss : queued) sums.emplace_back(loss.partial_sums.size());
  for (size_t i = 0; i < queued.size(); ++i)
    gpu::schedule_download(queued[i].partial_sums, sums[i].data(), sums[i].size());
  if (!gpu::flush_downloads()) throw std::runtime_error("Trainer: GPU readback failed");
  double total = 0.0;
  for (size_t i = 0; i < queued.size(); ++i) {
    double sum = 0.0;
    for (float value : sums[i]) sum += value;
    total += sum / static_cast<double>(queued[i].count);
  }
  return static_cast<float>(total);
}

void Trainer::finish() {
  m_model->sync_from_device();
  m_optimizer->finish_on_device();
}

void Trainer::notify(float loss) {
  ++m_step;
  if (!m_update_callback) return;
  m_model->sync_from_device();
  TrainingUpdate update;
  update.step = m_step;
  update.epoch = m_epoch;
  update.loss = loss;
  update.state = m_model->inspect_state();
  m_update_callback(update);
}

void Trainer::on_update(TrainingUpdateCallback callback) {
  m_update_callback = std::move(callback);
}

void Trainer::train(const Tensor &inputs, const Tensor &targets) { train_epochs(inputs, targets); }

float Trainer::train_epochs(const Tensor &inputs, const Tensor &targets) {
  return train_epochs(inputs.data(), inputs.shape(), targets.data(), targets.shape());
}

float Trainer::train_epochs(const float *inputs, const std::vector<size_t> &input_shape,
                            const float *targets, const std::vector<size_t> &target_shape) {
  return run_epochs({inputs, input_shape}, {targets, target_shape}, m_config.epochs);
}

float Trainer::train_epoch(const Tensor &inputs, const Tensor &targets) {
  return run_epochs({inputs.data(), inputs.shape()}, {targets.data(), targets.shape()}, 1);
}

float Trainer::run_epochs(const Samples &inputs, const Samples &targets, size_t epochs) {
  struct TrainingModeGuard {
    Model *model;
    explicit TrainingModeGuard(Model *m) : model(m) {
      if (model) model->set_training(true);
    }
    ~TrainingModeGuard() {
      if (model) model->set_training(false);
    }
  } training_guard(m_model);

  const float initial_lr = m_optimizer->learning_rate();
  const float min_lr = std::clamp(m_config.min_learning_rate, 0.0f, initial_lr);
  constexpr float kPi = 3.14159265358979323846f;

  float final_loss = 0.0f;
  try {
    for (size_t epoch = 0; epoch < epochs; ++epoch) {
      m_epoch = epoch;
      if (m_config.lr_schedule != LRScheduleType::NONE && epochs > 1) {
        const float progress = static_cast<float>(epoch) / static_cast<float>(epochs - 1);
        float lr = initial_lr;
        if (m_config.lr_schedule == LRScheduleType::LINEAR) {
          lr = min_lr + (initial_lr - min_lr) * (1.0f - progress);
        } else if (m_config.lr_schedule == LRScheduleType::COSINE) {
          lr = min_lr + 0.5f * (initial_lr - min_lr) * (1.0f + std::cos(kPi * progress));
        }
        m_optimizer->set_learning_rate(lr);
      }
      final_loss = run_epoch(inputs, targets);
    }
  } catch (...) {
    // Keep the steps already done. The first error is the one worth reporting.
    m_queued.clear();
    try {
      finish();
    } catch (const std::exception &) {
    }
    throw;
  }
  finish();
  return final_loss;
}

float Trainer::run_epoch(const Samples &inputs, const Samples &targets) {
  require_samples(inputs.shape, targets.shape);
  const size_t input_stride = inputs.stride();
  const size_t target_stride = targets.stride();
  if (input_stride == 0 || target_stride == 0)
    throw std::invalid_argument("Training tensors cannot be empty");
  size_t dataset_size = inputs.shape[0];
  size_t batch_size = std::max<size_t>(1, m_config.batch_size);
  size_t num_batches = (dataset_size + batch_size - 1) / batch_size;

  std::vector<size_t> indices(dataset_size);
  for (size_t i = 0; i < dataset_size; ++i) indices[i] = i;

  if (m_config.shuffle) std::shuffle(indices.begin(), indices.end(), m_rng);

  std::vector<size_t> input_shape = inputs.shape;
  std::vector<size_t> target_shape = targets.shape;
  float epoch_loss = 0.0f;
  for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
    const size_t start = batch_idx * batch_size;
    const size_t count = std::min(batch_size, dataset_size - start);
    input_shape[0] = target_shape[0] = count;

    // The order inside a batch does not matter, so a batch with every sample is used in place.
    const float *batch_inputs = inputs.data;
    const float *batch_targets = targets.data;
    if (num_batches > 1) {
      m_batch_inputs.resize(count * input_stride);
      m_batch_targets.resize(count * target_stride);
      gather(inputs.data, input_stride, &indices[start], count, m_batch_inputs.data());
      gather(targets.data, target_stride, &indices[start], count, m_batch_targets.data());
      batch_inputs = m_batch_inputs.data();
      batch_targets = m_batch_targets.data();
    }

    if (step_on_device(batch_inputs, input_shape, batch_targets, target_shape)) {
      if (m_update_callback) {
        m_model->sync_from_device();
        const float loss_value = collect_losses();
        epoch_loss += loss_value;
        notify(loss_value);
      } else {
        ++m_step;
        if (m_queued.size() >= kMaxQueuedBatches) epoch_loss += collect_losses();
      }
      continue;
    }

    Tensor host_inputs(input_shape), host_targets(target_shape);
    std::copy_n(batch_inputs, host_inputs.numel(), host_inputs.data());
    std::copy_n(batch_targets, host_targets.numel(), host_targets.data());
    const float loss_value = step_on_host(host_inputs, host_targets);
    epoch_loss += loss_value;
    notify(loss_value);
  }
  epoch_loss += collect_losses();
  return epoch_loss / static_cast<float>(num_batches);
}
