#include "nn/training/optimizer/optimizer.h"
#include "nn/training/optimizer/sgd_optimizer.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include <stdexcept>

std::unique_ptr<Optimizer> create_optimizer(Model& model, OptimizerType type, float learning_rate) {
  switch (type) {
    case OptimizerType::ADAMW:
      return std::make_unique<AdamW>(model, learning_rate);
    case OptimizerType::SGD:
      return std::make_unique<SGD>(model, learning_rate);
    default:
      throw std::invalid_argument("Unknown optimizer type");
  }
}
