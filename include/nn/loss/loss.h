#pragma once
#include "nn/tensor.h"
#include <memory>

enum class LossType { MSE = 0, BINARY_CROSS_ENTROPY = 1 };

class Loss {
public:
  virtual float forward(const Tensor& predicted, const Tensor& target) = 0;
  virtual Tensor backward(const Tensor& predicted, const Tensor& target) = 0;
  virtual const char* name() const = 0;
  virtual ~Loss() = default;
};

std::unique_ptr<Loss> create_loss(LossType type);
