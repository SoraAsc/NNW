#pragma once
#include "nn/model.h"
#include <memory>

enum class OptimizerType { SGD = 0, ADAMW = 1 };

class Optimizer {
public:
  virtual void step() = 0;
  virtual void zero_grad() = 0;
  virtual ~Optimizer() = default;
};

std::unique_ptr<Optimizer> create_optimizer(Model& model, OptimizerType type, float learning_rate);
