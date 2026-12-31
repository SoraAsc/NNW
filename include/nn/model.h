#pragma once
#include "layers/layer.h"
#include "nn/model_inspector.h"
#include <memory>

class Model {
public:
  Model() = default;
  ~Model() = default;
  Model(Model &&) noexcept = default;
  Model &operator=(Model &&) noexcept = default;
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  void add_layer(std::unique_ptr<Layer> layer);
  std::vector<size_t> infer_output_shape(const std::vector<size_t> &input_shape) const;
  Tensor forward(const Tensor &input); // Forward through all layers (each layer sequentially)
  // With need_input_grad=false the first layer skips the gradient w.r.t. the model input
  // and the returned tensor is empty.
  Tensor backward(const Tensor &grad_output,
                  bool need_input_grad = true); // Backprop through all layers in reverse order
  void update(float learning_rate);             // Apply update to all layers
  void clear_state();
  void reset_parameters();
  void set_training(bool training);

  std::vector<std::unique_ptr<Layer>> &layers();
  const std::vector<std::unique_ptr<Layer>> &layers() const;
  // Runs two models on the same input with a single upload and a single readback when both can
  // execute on the GPU (the PPO actor and critic). Returns false, leaving the outputs untouched,
  // when they cannot; the caller then runs each model's forward() on the CPU.
  static bool forward_pair(Model &first, Model &second, const Tensor &input, Tensor &first_output,
                           Tensor &second_output);
  // Training on the GPU (see Trainer). train_forward runs the model and leaves the output there; it
  // returns an empty array when the GPU cannot run it. train_backward takes the gradient of that
  // output and leaves the parameter gradients on the GPU for the optimizer.
  nnw::backend::gpu::DeviceArray train_forward(const float *input, size_t batch,
                                               const std::vector<size_t> &sample_shape);
  void train_backward(const nnw::backend::gpu::DeviceArray &grad_output);
  // Copies parameters and gradients that only exist on the GPU to the host, together with any
  // download already scheduled.
  void sync_from_device();
  ModelInfo inspect() const;
  ModelState inspect_state();

private:
  std::vector<std::unique_ptr<Layer>> m_layers;

  // Whole-network GPU execution: the input is uploaded once, every layer runs on the device,
  // and only the final output (and parameter gradients) come back.
  bool try_forward_gpu(const Tensor &input, Tensor &output);
  // Plans a GPU run: false if any layer is not GPU capable or the work is too small.
  bool gpu_plan(const std::vector<size_t> &sample_shape, size_t batch, double *macs) const;
  // Runs the layers on `x` (already on the device); fills `shape` with the output sample shape.
  bool forward_device(nnw::backend::gpu::DeviceArray &x, size_t batch,
                      const std::vector<size_t> &sample_shape, std::vector<size_t> &shape);
  nnw::backend::gpu::DeviceArray backward_device(nnw::backend::gpu::DeviceArray grad,
                                                 bool need_input_grad);
  Tensor backward_gpu(const Tensor &grad_output, bool need_input_grad);
  bool m_last_forward_gpu = false;
  size_t m_gpu_batch = 0;
  std::vector<size_t> m_gpu_sample_shape;
};
