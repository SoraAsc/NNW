#pragma once
#include "nn/backend/gpu_backend.h"
#include "nn/tensor.h"
#include <memory>

enum class LossType { MSE = 0, BINARY_CROSS_ENTROPY = 1 };

class Loss {
public:
  virtual float forward(const Tensor& predicted, const Tensor& target) = 0;
  virtual Tensor backward(const Tensor& predicted, const Tensor& target) = 0;
  // The same loss on the GPU, for predictions that are already there. An empty result means the
  // loss has no GPU version or it cannot run now.
  virtual nnw::backend::gpu::LossResult on_device(const nnw::backend::gpu::DeviceArray& /*predicted*/,
                                                  const nnw::backend::gpu::DeviceArray& /*target*/,
                                                  size_t /*count*/) const {
    return {};
  }
  virtual bool runs_on_device() const { return false; }
  virtual const char* name() const = 0;
  virtual ~Loss() = default;
};

std::unique_ptr<Loss> create_loss(LossType type);
