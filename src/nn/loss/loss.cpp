#include "nn/loss/loss.h"
#include "nn/loss/mse_loss.h"
#include "nn/loss/binary_cross_entropy_loss.h"
#include <stdexcept>

std::unique_ptr<Loss> create_loss(LossType type) {
  switch (type) {
    case LossType::BINARY_CROSS_ENTROPY:
      return std::make_unique<BinaryCrossEntropyLoss>();
    case LossType::MSE:
      return std::make_unique<MSELoss>();
    default:
      throw std::invalid_argument("Unknown loss type");
  }
}
