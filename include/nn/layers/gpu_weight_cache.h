#pragma once
#include "nn/backend/gpu_backend.h"
#include "nn/tensor.h"

#include <cstring>
#include <vector>

// Keeps a layer's weights and biases on the GPU between forward passes. Parameters can be
// changed from many places (optimizers, import, reset), so instead of tracking writes the cache
// compares the host copy it uploaded with the current values; the comparison stops at the first
// difference, so it is cheap while training and a single linear scan while only collecting.
class GpuParameterCache {
public:
  nnw::backend::gpu::DeviceArray weights(const Tensor &host) {
    return get(host, uploaded_w_, dev_w_);
  }
  nnw::backend::gpu::DeviceArray biases(const Tensor &host) {
    return get(host, uploaded_b_, dev_b_);
  }

private:
  static nnw::backend::gpu::DeviceArray get(const Tensor &host, std::vector<float> &snapshot,
                                            nnw::backend::gpu::DeviceArray &device) {
    const size_t count = host.numel();
    const bool same = device.valid() && snapshot.size() == count &&
                      std::memcmp(snapshot.data(), host.data(), count * sizeof(float)) == 0;
    if (!same) {
      device = nnw::backend::gpu::upload(host.data(), count);
      snapshot.assign(host.data(), host.data() + count);
    }
    return device;
  }

  std::vector<float> uploaded_w_, uploaded_b_;
  nnw::backend::gpu::DeviceArray dev_w_, dev_b_;
};
