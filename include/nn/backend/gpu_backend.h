#pragma once

#include <cstddef>
#include <memory>
#include <string>

// Optional GPU acceleration through WebGPU (wgpu-native on desktop).
// Every entry point returns false when the GPU path is unavailable, disabled, or the work is
// too small to be worth a transfer; callers then run the regular CPU implementation.
namespace nnw::backend::gpu {

struct Conv2DShape {
  std::size_t batch, channels, height, width;
  std::size_t filters, kernel_height, kernel_width;
  std::size_t output_height, output_width;
  std::size_t stride_height, stride_width, padding_height, padding_width;
};

bool available();             // compiled in and a device was found
bool enabled();               // available and not disabled by NNW_GPU=0 / set_enabled(false)
void set_enabled(bool on);
std::string device_name();    // empty when unavailable

// A float buffer that lives on the GPU. Copies share the buffer, which is returned to a pool
// when the last copy goes away. An empty array signals that the operation was not possible.
class DeviceArray {
public:
  DeviceArray() = default;
  bool valid() const { return impl_ != nullptr; }
  explicit operator bool() const { return valid(); }
  std::size_t size() const;  // number of floats

  struct Impl;
  std::shared_ptr<Impl> impl_;
};

enum class Act : int { Linear = 0, ReLU = 1, Sigmoid = 2, Tanh = 3 };

// True when whole-network GPU execution is worth it for `macs` multiply-adds.
bool worth_it(double macs);

DeviceArray upload(const float *data, std::size_t count);
// Queue a copy of `array` into host memory; all queued copies complete in flush_downloads()
// (one submission, one wait). `destination` must stay valid until then.
void schedule_download(const DeviceArray &array, float *destination, std::size_t count);
bool flush_downloads();
bool download(const DeviceArray &array, float *destination, std::size_t count);

// c[m,n] = act(sum_k a[i*sam + k*sak] * b[k*sbk + j*sbn] + bias[j]); bias may be null.
DeviceArray gemm(const DeviceArray &a, const DeviceArray &b, const DeviceArray *bias,
                 std::size_t m, std::size_t n, std::size_t k, std::size_t sam, std::size_t sak,
                 std::size_t sbk, std::size_t sbn, Act act);
DeviceArray column_sums(const DeviceArray &values, std::size_t rows, std::size_t cols);
DeviceArray activation_backward(const DeviceArray &grad, const DeviceArray &output,
                                std::size_t count, Act act);
DeviceArray conv2d_forward(const DeviceArray &input, const DeviceArray &weights,
                           const DeviceArray &bias, const Conv2DShape &shape, Act act);
// Computes grad_weights/grad_bias (always) and grad_input (when `grad_input` is not null).
bool conv2d_backward(const DeviceArray &input, const DeviceArray &weights,
                     const DeviceArray &grad_output, const Conv2DShape &shape,
                     DeviceArray *grad_input, DeviceArray &grad_weights, DeviceArray &grad_bias);

// out[m,n] = a[m,k] @ b[k,n]
bool matmul(const float *a, const float *b, float *out, std::size_t m, std::size_t k,
            std::size_t n);

bool conv2d_forward(const float *input, const float *weights, const float *bias, float *output,
                    const Conv2DShape &shape);

bool conv2d_backward(const float *input, const float *weights, const float *grad_output,
                     float *grad_input, float *grad_weights, float *grad_bias,
                     const Conv2DShape &shape);

} // namespace nnw::backend::gpu
