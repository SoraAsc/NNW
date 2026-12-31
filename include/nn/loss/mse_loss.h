#pragma once
#include "nn/loss/loss.h"

class MSELoss : public Loss {
public:
  float forward(const Tensor &predicted, const Tensor &target) override;
  Tensor backward(const Tensor &predicted, const Tensor &target) override;
  bool runs_on_device() const override { return true; }
  nnw::backend::gpu::LossResult on_device(const nnw::backend::gpu::DeviceArray &predicted,
                                          const nnw::backend::gpu::DeviceArray &target,
                                          size_t count) const override {
    using namespace nnw::backend::gpu;
    return loss(predicted, target, count, LossKind::MeanSquaredError, 0.0f);
  }
  const char *name() const override { return "Mean Squared Error"; }
};