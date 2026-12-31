#pragma once
#include "nn/backend/gpu_backend.h"
#include "nn/layers/gpu_weight_cache.h"
#include "nn/tensor.h"
#include <stdexcept>
#include <string>

class Layer {
public:
  // Shapes describe one sample, excluding the batch axis.
  virtual std::vector<size_t> infer_output_shape(const std::vector<size_t> &) const {
    throw std::logic_error("Shape inference is not implemented for this layer");
  }
  virtual Tensor forward(const Tensor &input) = 0;
  virtual Tensor backward(const Tensor &grad_output) = 0;
  // Training the first layer never needs the gradient w.r.t. the network input, which is
  // often the most expensive part of its backward pass. Layers that can skip it return an
  // empty tensor when `need_input_grad` is false; others just compute it.
  virtual Tensor backward(const Tensor &grad_output, bool need_input_grad) {
    (void)need_input_grad;
    return backward(grad_output);
  }
  // Whole-network GPU execution (see Model::forward). A layer that returns true keeps its
  // activations on the device between forward_gpu and backward_gpu; an empty result from either
  // call means "not possible", and Model then redoes the pass on the CPU.
  virtual bool gpu_capable() const { return false; }
  virtual double gpu_macs(const std::vector<size_t> & /*sample_shape*/) const { return 0.0; }
  virtual nnw::backend::gpu::DeviceArray forward_gpu(const nnw::backend::gpu::DeviceArray &,
                                                     size_t /*batch*/,
                                                     const std::vector<size_t> & /*sample_shape*/) {
    return {};
  }
  virtual nnw::backend::gpu::DeviceArray backward_gpu(const nnw::backend::gpu::DeviceArray &,
                                                      size_t /*batch*/, bool /*need_input_grad*/) {
    return {};
  }
  // The parameters on the GPU, in the order of get_parameters(). backward_gpu leaves the gradients
  // here; Model::sync_from_device() copies what changed to the host tensors.
  virtual std::vector<GpuParameter *> gpu_parameters() { return {}; }
  // Copy device-side caches back so input_view()/output_view()/detailed_info() are accurate.
  virtual void materialize_host_caches() {}
  virtual void update(float learning_rate) = 0;
  virtual void zero_grad() = 0;
  virtual void reset_parameters() = 0;
  virtual void set_training(bool /*training*/) {}
  virtual std::vector<std::pair<Tensor *, Tensor *>> get_parameters() = 0;
  virtual std::vector<std::string> parameter_names() const { return {}; }
  virtual TensorView input_view() const { return {}; }
  virtual TensorView output_view() const { return {}; }
  virtual std::string info() = 0;
  virtual std::string detailed_info() = 0;
  virtual ~Layer() = default;
};
