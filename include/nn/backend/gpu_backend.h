#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

// Optional GPU acceleration through WebGPU (wgpu-native on desktop, the browser's WebGPU in
// WebAssembly). It exists only in builds configured with NNW_ENABLE_WEBGPU; otherwise every
// function here reports that no GPU is available and the CPU code runs instead.
//
// The GPU is OFF by default. Turn it on with set_enabled(true) or by starting the process with
// NNW_GPU=1. While it is off no GPU resources are created at all.
//
// Operations return an empty result (or false) whenever the GPU cannot be used right now:
// unavailable, disabled, or too little work to pay for the transfers. Callers then fall back
// to the CPU implementation.
namespace nnw::backend::gpu {

// ---- Status ---------------------------------------------------------------------------------

// A usable GPU exists (the backend is compiled in and a real adapter was found).
bool available();

// Name of that GPU, or an empty string when none is available.
std::string device_name();

// The GPU is switched on and available, so eligible work runs on it.
bool enabled();
void set_enabled(bool on);

// WebAssembly only. Waiting for the GPU suspends the module (JSPI), which is legal only inside an
// export that JavaScript awaits. JavaScript allows it around such calls; while it is not allowed
// the GPU is neither initialised nor used and everything runs on the CPU. Always allowed on
// desktop.
void set_blocking_allowed(bool allowed);

// True when running a whole network on the GPU is worth it for `macs` multiply-adds.
bool worth_it(double macs);

// ---- Buffers that live on the GPU --------------------------------------------------------------

// A float buffer on the GPU. Copies share the buffer, which goes back to a pool when the last
// copy is destroyed. Buffers are never modified after they are produced, so sharing is safe. An
// empty array means the operation that should have produced it was not possible.
class DeviceArray {
public:
  bool valid() const { return impl_ != nullptr; }
  explicit operator bool() const { return valid(); }
  std::size_t size() const; // number of floats

  struct Impl;
  std::shared_ptr<Impl> impl_;
};

DeviceArray upload(const float *data, std::size_t count);

// Reading back is asynchronous: schedule_download queues a copy and flush_downloads performs all
// queued copies with one submission and one wait. `destination` must stay valid until then.
void schedule_download(const DeviceArray &array, float *destination, std::size_t count);
bool flush_downloads();
bool download(const DeviceArray &array, float *destination, std::size_t count);

// ---- Operations on GPU buffers ------------------------------------------------------------------

enum class Act : int { Linear = 0, ReLU = 1, Sigmoid = 2, Tanh = 3 };

struct Conv2DShape {
  std::size_t batch, channels, height, width;
  std::size_t filters, kernel_height, kernel_width;
  std::size_t output_height, output_width;
  std::size_t stride_height, stride_width, padding_height, padding_width;
};

// c[i, j] = act(sum_k a[i * sam + k * sak] * b[k * sbk + j * sbn] + bias[j]), c is m x n.
// `bias` may be null.
DeviceArray gemm(const DeviceArray &a, const DeviceArray &b, const DeviceArray *bias, std::size_t m,
                 std::size_t n, std::size_t k, std::size_t sam, std::size_t sak, std::size_t sbk,
                 std::size_t sbn, Act act);

// Sum of every column of a rows x cols matrix.
DeviceArray column_sums(const DeviceArray &values, std::size_t rows, std::size_t cols);

// grad * f'(output) elementwise, where `output` holds the post-activation values.
DeviceArray activation_backward(const DeviceArray &grad, const DeviceArray &output,
                                std::size_t count, Act act);

DeviceArray conv2d_forward(const DeviceArray &input, const DeviceArray &weights,
                           const DeviceArray &bias, const Conv2DShape &shape, Act act);

// Always computes grad_weights and grad_bias; computes grad_input only when it is not null.
bool conv2d_backward(const DeviceArray &input, const DeviceArray &weights,
                     const DeviceArray &grad_output, const Conv2DShape &shape,
                     DeviceArray *grad_input, DeviceArray &grad_weights, DeviceArray &grad_bias);

struct MaxPool2DShape {
  std::size_t batch, channels, height, width;
  std::size_t kernel_height, kernel_width, output_height, output_width;
  std::size_t stride_height, stride_width;
};

struct MaxPool2DResult {
  DeviceArray output;
  DeviceArray winners;
};

MaxPool2DResult max_pool2d_forward(const DeviceArray &input, const MaxPool2DShape &shape);
DeviceArray max_pool2d_backward(const DeviceArray &grad_output, const DeviceArray &winners,
                                const MaxPool2DShape &shape);

struct LayerNormResult {
  DeviceArray output;
  DeviceArray normalized;
  DeviceArray inv_std;
};

LayerNormResult layer_norm_forward(const DeviceArray &input, const DeviceArray &gamma,
                                   const DeviceArray &beta, std::size_t batch, std::size_t features,
                                   float epsilon);
bool layer_norm_backward(const DeviceArray &grad_output, const DeviceArray &normalized,
                         const DeviceArray &gamma, const DeviceArray &inv_std, std::size_t batch,
                         std::size_t features, DeviceArray *grad_input, DeviceArray &grad_gamma,
                         DeviceArray &grad_beta);

// ---- Training on GPU buffers --------------------------------------------------------------------

enum class LossKind : int { MeanSquaredError = 0, BinaryCrossEntropy = 1 };

struct LossResult {
  DeviceArray gradient;     // with respect to the predictions
  DeviceArray partial_sums; // the loss is their sum divided by the number of predictions
};

// `epsilon` keeps the probabilities of the cross-entropy away from 0 and 1.
LossResult loss(const DeviceArray &predicted, const DeviceArray &expected, std::size_t count,
                LossKind kind, float epsilon);

// A parameter with its gradient and, for AdamW, its moments. An optimizer step replaces the arrays
// it changes with new ones.
struct TrainedArray {
  DeviceArray value, gradient, first_moment, second_moment;
};

struct AdamWSettings {
  float learning_rate, beta1, beta2, bias_correction1, bias_correction2, epsilon, weight_decay;
};

bool sgd_step(std::vector<TrainedArray> &parameters, float learning_rate);
bool adamw_step(std::vector<TrainedArray> &parameters, const AdamWSettings &settings);

// ---- Single operations on host memory -----------------------------------------------------------
//
// Upload, run and download one operation. Used for layers that are not part of a network that
// runs entirely on the GPU. They return false when the GPU is not used for that call.

// out[m, n] = a[m, k] @ b[k, n]
bool matmul(const float *a, const float *b, float *out, std::size_t m, std::size_t k,
            std::size_t n);

bool conv2d_forward(const float *input, const float *weights, const float *bias, float *output,
                    const Conv2DShape &shape);

// `grad_input` may be null when the input gradient is not needed.
bool conv2d_backward(const float *input, const float *weights, const float *grad_output,
                     float *grad_input, float *grad_weights, float *grad_bias,
                     const Conv2DShape &shape);

} // namespace nnw::backend::gpu
