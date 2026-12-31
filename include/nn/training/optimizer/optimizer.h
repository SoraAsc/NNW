#pragma once
#include "nn/model.h"
#include <memory>

enum class OptimizerType { SGD = 0, ADAMW = 1 };

class Optimizer {
public:
  virtual void step() = 0;
  virtual void zero_grad() = 0;
  virtual float learning_rate() const = 0;
  virtual void set_learning_rate(float learning_rate) = 0;
  // Training on the GPU: step_on_device() applies the gradients that Model::train_backward left
  // there and keeps the new parameters there too. Optimizers without it run on the CPU.
  virtual bool runs_on_device() const { return false; }
  virtual void step_on_device() {}
  // Called when a training call ends, in case the optimizer's own state must leave the GPU.
  virtual void finish_on_device() {}
  virtual ~Optimizer() = default;
};

std::unique_ptr<Optimizer> create_optimizer(Model &model, OptimizerType type, float learning_rate);
