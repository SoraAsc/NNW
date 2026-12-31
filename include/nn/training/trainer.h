#pragma once
#include "nn/loss/loss.h"
#include "nn/model.h"
#include "nn/training/optimizer/optimizer.h"
#include <random>
#include <vector>

enum class LRScheduleType { NONE = 0, LINEAR = 1, COSINE = 2 };

struct TrainerConfig {
  size_t epochs = 1;
  size_t batch_size = 32;
  bool shuffle = true;
  LRScheduleType lr_schedule = LRScheduleType::NONE;
  float min_learning_rate = 0.0f;
};

class Trainer {
public:
  Trainer(Model *model, Loss *loss, Optimizer *optimizer,
          const TrainerConfig &config = TrainerConfig());
  ~Trainer();

  void train(const Tensor &inputs, const Tensor &targets);

  // Train for the configured number of epochs and return the final epoch loss.
  float train_epochs(const Tensor &inputs, const Tensor &targets);

  // The same from row-major arrays whose first dimension is the number of samples. Each batch is
  // read straight from them, so the dataset is never copied as a whole.
  float train_epochs(const float *inputs, const std::vector<size_t> &input_shape,
                     const float *targets, const std::vector<size_t> &target_shape);

  // Train for one epoch and return its average loss.
  float train_epoch(const Tensor &inputs, const Tensor &targets);

  // Train directly from already batched, contiguous tensors.
  float train_batch(const Tensor &batch_inputs, const Tensor &batch_targets);
  // TensorViews in the callback are valid only while it is running.
  void on_update(TrainingUpdateCallback callback);
  void set_lr_schedule(LRScheduleType schedule, float min_learning_rate = 0.0f) {
    m_config.lr_schedule = schedule;
    m_config.min_learning_rate = min_learning_rate;
  }

  Model *get_model() { return m_model; }

private:
  // A dataset in host memory.
  struct Samples {
    const float *data;
    const std::vector<size_t> &shape;
    size_t stride() const; // values per sample
  };

  float run_epochs(const Samples &inputs, const Samples &targets, size_t epochs);
  float run_epoch(const Samples &inputs, const Samples &targets);
  // One step on the CPU, or on the GPU for a forward and backward pass at most.
  float step_on_host(const Tensor &inputs, const Tensor &targets);
  // One step that stays on the GPU; returns false, having done nothing, when it cannot run there.
  // The loss is added to m_queued and read later by collect_losses().
  bool step_on_device(const float *inputs, const std::vector<size_t> &input_shape,
                      const float *targets, const std::vector<size_t> &target_shape);
  float collect_losses(); // sum of the queued losses
  void finish();          // brings to the host everything that training left on the GPU
  void notify(float loss);

  Model *m_model;
  Loss *m_loss;
  Optimizer *m_optimizer;
  TrainerConfig m_config;
  std::mt19937 m_rng;
  std::size_t m_step = 0;
  std::size_t m_epoch = 0;
  TrainingUpdateCallback m_update_callback;

  struct QueuedLoss {
    nnw::backend::gpu::DeviceArray partial_sums;
    size_t count; // number of predictions
  };
  std::vector<QueuedLoss> m_queued;
  std::vector<float> m_batch_inputs, m_batch_targets; // reused between batches
};
