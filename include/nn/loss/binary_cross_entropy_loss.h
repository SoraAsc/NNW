#pragma once
#include "nn/loss/loss.h"

// Binary cross-entropy for predictions represented as probabilities [0, 1].
class BinaryCrossEntropyLoss final : public Loss {
public:
  float forward(const Tensor& predicted, const Tensor& target) override;
  Tensor backward(const Tensor& predicted, const Tensor& target) override;
  const char* name() const override { return "Binary Cross Entropy"; }
};
