#include "nn/conv2d.h"
#include "backend/simd_utils.h"
#include "backend/thread_pool.h"
#include "nn/backend/gpu_backend.h"
#include "nn/backend/tensor_backend.h"
#include "nn/shape.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace {

size_t output_extent(size_t input, size_t kernel, size_t padding, size_t stride) {
  if (stride == 0) throw std::invalid_argument("Conv2D stride must be positive");
  if (padding > (std::numeric_limits<size_t>::max() - input) / 2)
    throw std::length_error("Conv2D padded dimension overflows size_t");

  const size_t padded = input + 2 * padding;
  if (kernel > padded) throw std::invalid_argument("Conv2D kernel exceeds the padded input");
  return (padded - kernel) / stride + 1;
}

size_t divide_round_up(size_t value, size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

struct Conv2DGeometry {
  size_t batch, channels, height, width;
  size_t filters, kernel_height, kernel_width;
  size_t output_height, output_width;

  bool uses_input_directly(const nnw::Conv2DOptions &options) const {
    return kernel_height == 1 && kernel_width == 1 && options.stride_height == 1 &&
           options.stride_width == 1 && options.padding_height == 0 && options.padding_width == 0;
  }
};

Conv2DGeometry geometry_for(const Tensor &input, const Tensor &weights,
                            const nnw::Conv2DOptions &options) {
  if (input.shape().size() != 4 || weights.shape().size() != 4)
    throw std::invalid_argument("Conv2D expects rank-4 input and weights");
  for (size_t dimension : input.shape())
    if (dimension == 0) throw std::invalid_argument("Conv2D input dimensions must be positive");
  for (size_t dimension : weights.shape())
    if (dimension == 0) throw std::invalid_argument("Conv2D weight dimensions must be positive");

  const auto &shape = input.shape();
  const size_t batch = shape[0], channels = shape[1], height = shape[2], width = shape[3];
  const size_t filters = weights.shape()[0];
  const size_t kernel_height = weights.shape()[2], kernel_width = weights.shape()[3];
  if (weights.shape()[1] != channels)
    throw std::invalid_argument("Conv2D input channels do not match weights");

  const size_t output_height =
      output_extent(height, kernel_height, options.padding_height, options.stride_height);
  const size_t output_width =
      output_extent(width, kernel_width, options.padding_width, options.stride_width);
  return {batch,         channels,     height,        width,       filters,
          kernel_height, kernel_width, output_height, output_width};
}

struct ColumnRange {
  size_t first, end;
};

ColumnRange valid_columns(size_t kernel_x, size_t width, size_t output_width,
                          const nnw::Conv2DOptions &options) {
  const size_t input_end_x = options.padding_width + width;
  const size_t left_padding =
      options.padding_width > kernel_x ? options.padding_width - kernel_x : 0;
  const size_t first = std::min(output_width, divide_round_up(left_padding, options.stride_width));
  // Valid positions satisfy: padding <= x * stride + kernel_x < input_end_x.
  const size_t end =
      kernel_x >= input_end_x
          ? 0
          : std::min(output_width, divide_round_up(input_end_x - kernel_x, options.stride_width));
  return {first, end};
}

// Each column is one spatial patch; rows follow the flattened filter's order.
// Only one sample is expanded at a time to keep workspace independent of batch size.
void extract_patch_columns(const float *sample, float *columns, size_t channels, size_t height,
                           size_t width, size_t kernel_height, size_t kernel_width,
                           size_t output_height, size_t output_width,
                           const nnw::Conv2DOptions &options) {
  const size_t positions = output_height * output_width;
  const size_t input_end_y = options.padding_height + height;
  for (size_t channel = 0; channel < channels; ++channel) {
    for (size_t kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
      for (size_t kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
        const size_t filter_offset = (channel * kernel_height + kernel_y) * kernel_width + kernel_x;
        float *row = columns + filter_offset * positions;

        const auto [first, end] = valid_columns(kernel_x, width, output_width, options);
        const size_t count = end > first ? end - first : 0;

        for (size_t y = 0; y < output_height; ++y) {
          const size_t padded_y = y * options.stride_height + kernel_y;
          float *destination = row + y * output_width;
          if (count == 0 || padded_y < options.padding_height || padded_y >= input_end_y) {
            std::fill_n(destination, output_width, 0.0f);
            continue;
          }

          const size_t input_y = padded_y - options.padding_height;
          const size_t input_x = first * options.stride_width + kernel_x - options.padding_width;
          const float *source = sample + (channel * height + input_y) * width + input_x;
          if (first != 0) std::fill_n(destination, first, 0.0f);
          if (end != output_width) std::fill(destination + end, destination + output_width, 0.0f);
          destination += first;

          if (options.stride_width == 1) {
            // Contiguous rows use the standard library's optimized bulk copy.
            std::copy_n(source, count, destination);
          } else {
            for (size_t x = 0; x < count; ++x) destination[x] = source[x * options.stride_width];
          }
        }
      }
    }
  }
}

// Overlapping patches contribute to the same input position, so folding adds rather than copies.
void accumulate_patch_gradients(const float *columns, float *grad_input,
                                const Conv2DGeometry &geometry, const nnw::Conv2DOptions &options) {
  const auto [batch, channels, height, width, filters, kernel_height, kernel_width, output_height,
              output_width] = geometry;
  const size_t positions = output_height * output_width;
  const size_t input_end_y = options.padding_height + height;
  for (size_t channel = 0; channel < channels; ++channel) {
    for (size_t kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
      for (size_t kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
        const auto [first, end] = valid_columns(kernel_x, width, output_width, options);
        if (end <= first) continue;
        const size_t count = end - first;
        const size_t filter_offset = (channel * kernel_height + kernel_y) * kernel_width + kernel_x;
        const float *row = columns + filter_offset * positions;
        const size_t input_x = first * options.stride_width + kernel_x - options.padding_width;
        for (size_t y = 0; y < output_height; ++y) {
          const size_t padded_y = y * options.stride_height + kernel_y;
          if (padded_y < options.padding_height || padded_y >= input_end_y) continue;
          const size_t input_y = padded_y - options.padding_height;
          float *destination = grad_input + (channel * height + input_y) * width + input_x;
          const float *source = row + y * output_width + first;
          if (options.stride_width == 1) {
            nnw::backend::cpu::add(destination, source, destination, count);
          } else {
            for (size_t x = 0; x < count; ++x) destination[x * options.stride_width] += source[x];
          }
        }
      }
    }
  }
}

} // namespace

namespace {
#if NNW_HAS_AVX_DISPATCH
bool conv_avx_fma_available() {
  static const bool available = __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
  return available;
}

// Direct 3x3 stride=1 pad=0 convolution for one sample, avoiding the 9x im2col expansion.
NNW_AVX_TARGET void conv3x3_direct_sample_avx_fma(const float *sample_in, const float *weights,
                                                  const float *bias, float *sample_out,
                                                  size_t channels, size_t height, size_t width,
                                                  size_t filters) {
  const size_t oh = height - 2, ow = width - 2;
  const size_t out_plane = oh * ow;
  const size_t in_plane = height * width;

  for (size_t f = 0; f < filters; ++f) {
    float *out_f = sample_out + f * out_plane;
    std::fill_n(out_f, out_plane, bias[f]);
    for (size_t c = 0; c < channels; ++c) {
      const float *in_c = sample_in + c * in_plane;
      const float *wf = weights + (f * channels + c) * 9;
      const __m256 w00 = _mm256_set1_ps(wf[0]), w01 = _mm256_set1_ps(wf[1]),
                   w02 = _mm256_set1_ps(wf[2]);
      const __m256 w10 = _mm256_set1_ps(wf[3]), w11 = _mm256_set1_ps(wf[4]),
                   w12 = _mm256_set1_ps(wf[5]);
      const __m256 w20 = _mm256_set1_ps(wf[6]), w21 = _mm256_set1_ps(wf[7]),
                   w22 = _mm256_set1_ps(wf[8]);

      for (size_t oy = 0; oy < oh; ++oy) {
        float *dst = out_f + oy * ow;
        const float *r0 = in_c + (oy + 0) * width;
        const float *r1 = in_c + (oy + 1) * width;
        const float *r2 = in_c + (oy + 2) * width;
        size_t ox = 0;
        for (; ox + 8 <= ow; ox += 8) {
          __m256 acc = _mm256_loadu_ps(dst + ox);
          acc = _mm256_fmadd_ps(w00, _mm256_loadu_ps(r0 + ox + 0), acc);
          acc = _mm256_fmadd_ps(w01, _mm256_loadu_ps(r0 + ox + 1), acc);
          acc = _mm256_fmadd_ps(w02, _mm256_loadu_ps(r0 + ox + 2), acc);
          acc = _mm256_fmadd_ps(w10, _mm256_loadu_ps(r1 + ox + 0), acc);
          acc = _mm256_fmadd_ps(w11, _mm256_loadu_ps(r1 + ox + 1), acc);
          acc = _mm256_fmadd_ps(w12, _mm256_loadu_ps(r1 + ox + 2), acc);
          acc = _mm256_fmadd_ps(w20, _mm256_loadu_ps(r2 + ox + 0), acc);
          acc = _mm256_fmadd_ps(w21, _mm256_loadu_ps(r2 + ox + 1), acc);
          acc = _mm256_fmadd_ps(w22, _mm256_loadu_ps(r2 + ox + 2), acc);
          _mm256_storeu_ps(dst + ox, acc);
        }
        for (; ox < ow; ++ox) {
          dst[ox] += wf[0] * r0[ox] + wf[1] * r0[ox + 1] + wf[2] * r0[ox + 2] + wf[3] * r1[ox] +
                     wf[4] * r1[ox + 1] + wf[5] * r1[ox + 2] + wf[6] * r2[ox] + wf[7] * r2[ox + 1] +
                     wf[8] * r2[ox + 2];
        }
      }
    }
  }
}
#endif

nnw::backend::gpu::Conv2DShape gpu_shape(const Conv2DGeometry &g, const nnw::Conv2DOptions &o) {
  return {g.batch,         g.channels,       g.height,        g.width,        g.filters,
          g.kernel_height, g.kernel_width,   g.output_height, g.output_width, o.stride_height,
          o.stride_width,  o.padding_height, o.padding_width};
}
} // namespace

std::vector<size_t> nnw::conv2d_output_shape(const std::vector<size_t> &input_shape,
                                             size_t output_channels, size_t kernel_height,
                                             size_t kernel_width, const Conv2DOptions &options) {
  if (input_shape.size() != 3 || output_channels == 0 || kernel_height == 0 || kernel_width == 0)
    throw std::invalid_argument(
        "Conv2D requires [channels, height, width] and positive filter dimensions");
  feature_count(input_shape);
  std::vector<size_t> output{
      output_channels,
      output_extent(input_shape[1], kernel_height, options.padding_height, options.stride_height),
      output_extent(input_shape[2], kernel_width, options.padding_width, options.stride_width)};
  feature_count(output);
  return output;
}

Tensor nnw::conv2d(const Tensor &input, const Tensor &weights, const Tensor &bias,
                   const Conv2DOptions &options) {
  const auto geometry = geometry_for(input, weights, options);
  const auto [batch, channels, height, width, filters, kernel_height, kernel_width, output_height,
              output_width] = geometry;
  if (bias.shape() != std::vector<size_t>{filters})
    throw std::invalid_argument("Conv2D bias size does not match weights");

  Tensor output({batch, filters, output_height, output_width});
  if (backend::gpu::conv2d_forward(input.data(), weights.data(), bias.data(), output.data(),
                                   gpu_shape(geometry, options)))
    return output;
  const size_t positions = output_height * output_width;
  const size_t filter_size = weights.numel() / filters;
  const bool use_input_directly = geometry.uses_input_directly(options);
  const size_t sample_stride = channels * height * width;
  const size_t out_stride = filters * positions;

#if NNW_HAS_AVX_DISPATCH
  const bool use_direct_3x3 = kernel_height == 3 && kernel_width == 3 &&
                              options.stride_height == 1 && options.stride_width == 1 &&
                              options.padding_height == 0 && options.padding_width == 0 &&
                              conv_avx_fma_available();
  if (use_direct_3x3) {
    auto run_direct = [&](size_t sample) {
      conv3x3_direct_sample_avx_fma(input.data() + sample * sample_stride, weights.data(),
                                    bias.data(), output.data() + sample * out_stride,
                                    geometry.channels, geometry.height, geometry.width,
                                    geometry.filters);
    };
    constexpr size_t kConvParallelThreshold = 262144;
    if (batch >= 2 && batch * filters * filter_size * positions >= kConvParallelThreshold)
      backend::cpu::parallel_for(batch, run_direct);
    else
      for (size_t sample = 0; sample < batch; ++sample) run_direct(sample);
    return output;
  }
#endif

  auto run_sample = [&](size_t sample, float *workspace) {
    const float *sample_data = input.data() + sample * sample_stride;
    float *result = output.data() + sample * out_stride;
    const float *patches = sample_data;
    if (!use_input_directly) {
      extract_patch_columns(sample_data, workspace, geometry.channels, geometry.height,
                            geometry.width, geometry.kernel_height, geometry.kernel_width,
                            geometry.output_height, geometry.output_width, options);
      patches = workspace;
    }
    backend::cpu::matmul_with_row_bias(weights.data(), patches, bias.data(), result,
                                       geometry.filters, filter_size, positions);
  };

  constexpr size_t kConvParallelThreshold = 262144;
  if (batch >= 2 && batch * filters * filter_size * positions >= kConvParallelThreshold) {
    backend::cpu::parallel_for(batch, [&](size_t sample) {
      thread_local std::vector<float> local_columns;
      if (!use_input_directly) local_columns.resize(filter_size * positions);
      run_sample(sample, local_columns.data());
    });
  } else {
    Tensor columns({use_input_directly ? 0 : filter_size, positions});
    for (size_t sample = 0; sample < batch; ++sample) run_sample(sample, columns.data());
  }
  return output;
}

Tensor nnw::conv2d_backward(const Tensor &input, const Tensor &weights, const Tensor &grad_output,
                            Tensor &grad_weights, Tensor &grad_bias, const Conv2DOptions &options,
                            bool need_input_grad) {
  const auto geometry = geometry_for(input, weights, options);
  const auto [batch, channels, height, width, filters, kernel_height, kernel_width, output_height,
              output_width] = geometry;
  if (grad_output.shape() != std::vector<size_t>{batch, filters, output_height, output_width})
    throw std::invalid_argument("Conv2D output gradient has an incompatible shape");
  if (grad_weights.shape() != weights.shape() || grad_bias.shape() != std::vector<size_t>{filters})
    throw std::invalid_argument("Conv2D parameter gradients have incompatible shapes");

  Tensor grad_input = need_input_grad ? Tensor(input.shape()) : Tensor();
  if (backend::gpu::conv2d_backward(input.data(), weights.data(), grad_output.data(),
                                    need_input_grad ? grad_input.data() : nullptr,
                                    grad_weights.data(), grad_bias.data(),
                                    gpu_shape(geometry, options)))
    return grad_input;
  const size_t positions = output_height * output_width;
  const size_t filter_size = weights.numel() / filters;
  const bool use_input_directly = geometry.uses_input_directly(options);
  const size_t sample_stride = channels * height * width;
  const size_t out_stride = filters * positions;

  Tensor transposed_weights;
  if (need_input_grad) {
    transposed_weights = Tensor({filter_size, filters});
    backend::cpu::transpose(weights.data(), transposed_weights.data(), filters, filter_size);
  }
  grad_weights.zero();
  grad_bias.zero();

  std::mutex accum_mutex;
  auto run_sample = [&](size_t sample, float *columns_buf, float *transposed_patches_buf,
                        float *sample_grad_w_buf, bool lock_accum) {
    const float *sample_input = input.data() + sample * sample_stride;
    const float *sample_grad = grad_output.data() + sample * out_stride;
    float *sample_grad_input =
        need_input_grad ? grad_input.data() + sample * sample_stride : nullptr;
    const float *patches = sample_input;
    if (!use_input_directly) {
      extract_patch_columns(sample_input, columns_buf, geometry.channels, geometry.height,
                            geometry.width, geometry.kernel_height, geometry.kernel_width,
                            geometry.output_height, geometry.output_width, options);
      patches = columns_buf;
    }

    // dW = dY @ patches^T.
    backend::cpu::transpose(patches, transposed_patches_buf, filter_size, positions);
    backend::cpu::matmul(sample_grad, transposed_patches_buf, sample_grad_w_buf, geometry.filters,
                         positions, filter_size);

    if (lock_accum) {
      std::lock_guard<std::mutex> lock(accum_mutex);
      backend::cpu::add(grad_weights.data(), sample_grad_w_buf, grad_weights.data(),
                        weights.numel());
      for (size_t f = 0; f < geometry.filters; ++f)
        grad_bias.data()[f] += backend::cpu::sum(sample_grad + f * positions, positions);
    } else {
      backend::cpu::add(grad_weights.data(), sample_grad_w_buf, grad_weights.data(),
                        weights.numel());
      for (size_t f = 0; f < geometry.filters; ++f)
        grad_bias.data()[f] += backend::cpu::sum(sample_grad + f * positions, positions);
    }

    if (!need_input_grad) return;

    // dPatches = W^T @ dY. Reuse the patch buffer now that dW no longer needs its values.
    float *grad_patches = use_input_directly ? sample_grad_input : columns_buf;
    backend::cpu::matmul(transposed_weights.data(), sample_grad, grad_patches, filter_size,
                         geometry.filters, positions);
    if (!use_input_directly)
      accumulate_patch_gradients(grad_patches, sample_grad_input, geometry, options);
  };

  constexpr size_t kConvParallelThreshold = 262144;
  if (batch >= 2 && batch * filters * filter_size * positions >= kConvParallelThreshold) {
    backend::cpu::parallel_for(batch, [&](size_t sample) {
      thread_local std::vector<float> local_columns;
      thread_local std::vector<float> local_transposed_patches;
      thread_local std::vector<float> local_grad_weights;
      if (!use_input_directly) local_columns.resize(filter_size * positions);
      local_transposed_patches.resize(positions * filter_size);
      local_grad_weights.resize(weights.numel());
      run_sample(sample, local_columns.data(), local_transposed_patches.data(),
                 local_grad_weights.data(), true);
    });
  } else {
    Tensor columns({use_input_directly ? 0 : filter_size, positions});
    Tensor transposed_patches({positions, filter_size});
    Tensor sample_grad_weights({filters, filter_size});
    for (size_t sample = 0; sample < batch; ++sample)
      run_sample(sample, columns.data(), transposed_patches.data(), sample_grad_weights.data(),
                 false);
  }
  return grad_input;
}
