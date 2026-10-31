#pragma once
#include "nn/activation/activation.h"
#include "nn/backend/gpu_backend.h"

// Elementwise activations that have GPU kernels. Softmax needs a row reduction and stays on
// the CPU, so layers using it are not GPU capable.
inline bool to_gpu_activation(ActivationType type, nnw::backend::gpu::Act &out) {
  switch (type) {
  case ActivationType::LINEAR:
    out = nnw::backend::gpu::Act::Linear;
    return true;
  case ActivationType::RELU:
    out = nnw::backend::gpu::Act::ReLU;
    return true;
  case ActivationType::SIGMOID:
    out = nnw::backend::gpu::Act::Sigmoid;
    return true;
  case ActivationType::TANH:
    out = nnw::backend::gpu::Act::Tanh;
    return true;
  default:
    return false;
  }
}
