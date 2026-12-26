#pragma once
#include "nn/backend/gpu_backend.h"
#include "nn/tensor.h"

#include <cstring>
#include <vector>

// One parameter of a layer (weights or biases) on the GPU, kept there between passes.
//
// Outside of training the host tensor is the truth. It can be changed from many places (optimizers,
// import, reset), so instead of tracking writes this compares the host copy it uploaded with the
// current values; the comparison stops at the first difference.
//
// While a Trainer runs on the GPU, the truth moves here: optimizer steps replace `value` and leave
// the host tensor stale until Model::sync_from_device().
class GpuParameter {
public:
  nnw::backend::gpu::DeviceArray value;
  nnw::backend::gpu::DeviceArray gradient;
  bool value_stale = false;    // the host value is older than `value`
  bool gradient_stale = false; // the host gradient is older than `gradient`

  // The current value on the GPU, uploading the host tensor only when it changed.
  nnw::backend::gpu::DeviceArray current(const Tensor &host) {
    if (value_stale)
      return value;
    const size_t count = host.numel();
    const bool same = value.valid() && uploaded_.size() == count &&
                      std::memcmp(uploaded_.data(), host.data(), count * sizeof(float)) == 0;
    if (!same) {
      value = nnw::backend::gpu::upload(host.data(), count);
      uploaded_.assign(host.data(), host.data() + count);
    }
    return value;
  }

  // The host tensors now hold what is on the GPU.
  void synced(const Tensor &host) {
    if (value_stale)
      uploaded_.assign(host.data(), host.data() + host.numel());
    value_stale = gradient_stale = false;
  }

private:
  std::vector<float> uploaded_;
};
