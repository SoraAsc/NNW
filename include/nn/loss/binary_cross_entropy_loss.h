#pragma once
#include "nn/loss/loss.h"

// Binary cross-entropy for predictions represented as probabilities [0, 1].
class BinaryCrossEntropyLoss final : public Loss {
public:
  static constexpr float EPSILON = 1e-7f; // keeps the probabilities away from 0 and 1
  float forward(const Tensor &predicted, const Tensor &target) override;
  Tensor backward(const Tensor &predicted, const Tensor &target) override;
  bool runs_on_device() const override { return true; }
  nnw::backend::gpu::LossResult on_device(const nnw::backend::gpu::DeviceArray &predicted,
                                          const nnw::backend::gpu::DeviceArray &target,
                                          size_t count) const override {
    using namespace nnw::backend::gpu;
    return loss(predicted, target, count, LossKind::BinaryCrossEntropy, EPSILON);
  }
  const char *name() const override { return "Binary Cross Entropy"; }
};
