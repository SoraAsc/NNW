#include "nn/backend/activation_backend.h"
#include <cmath>

#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
#include <emmintrin.h>
#endif

#if defined(NNW_ENABLE_SIMD) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define NNW_HAS_AVX_DISPATCH 1
#define NNW_AVX_TARGET __attribute__((target("avx,fma")))
#else
#define NNW_HAS_AVX_DISPATCH 0
#define NNW_AVX_TARGET
#endif


namespace nnw::backend::cpu {

  void relu_forward(float* values, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 zero = _mm_setzero_ps();
    for (; i + 4 <= count; i += 4) {
      _mm_storeu_ps(values + i, _mm_max_ps(_mm_loadu_ps(values + i), zero));
    }
  #endif
    for (; i < count; ++i) values[i] = std::max(values[i], 0.0f);
  }

  void relu_backward(float* gradient, const float* output, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 zero = _mm_setzero_ps();
    for (; i + 4 <= count; i += 4) {
      __m128 out_vec = _mm_loadu_ps(output + i);
      __m128 grad_vec = _mm_loadu_ps(gradient + i);
      // Create a mask: 0xFFFFFFFF where out > 0, and 0x00000000 where out <= 0
      __m128 mask = _mm_cmpgt_ps(out_vec, zero);
      // Apply the mask directly to the gradient using a bitwise AND
      _mm_storeu_ps(gradient + i, _mm_and_ps(grad_vec, mask));
    }
  #endif
    for (; i < count; ++i) gradient[i] *= output[i] > 0.0f ? 1.0f : 0.0f;
  }

  void sigmoid_forward(float* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) values[i] = 1.0f / (1.0f + std::exp(-values[i]));
  }
  void sigmoid_backward(float* gradient, const float* output, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 ones = _mm_set1_ps(1.0f);
    for (; i + 4 <= count; i += 4) {
      __m128 out_vec = _mm_loadu_ps(output + i);
      __m128 grad_vec = _mm_loadu_ps(gradient + i);
      // derivative = out * (1.0 - out)
      __m128 derivative = _mm_mul_ps(out_vec, _mm_sub_ps(ones, out_vec));
      _mm_storeu_ps(gradient + i, _mm_mul_ps(grad_vec, derivative));
    }
  #endif
    for (; i < count; ++i) gradient[i] *= output[i] * (1.0f - output[i]);
  }

  void tanh_forward(float* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) values[i] = std::tanh(values[i]);
  }
  void tanh_backward(float* gradient, const float* output, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 ones = _mm_set1_ps(1.0f);
    for (; i + 4 <= count; i += 4) {
      __m128 out_vec = _mm_loadu_ps(output + i);
      __m128 grad_vec = _mm_loadu_ps(gradient + i);
      // 1.0 - (out * out)
      __m128 derivative = _mm_sub_ps(ones, _mm_mul_ps(out_vec, out_vec));
      _mm_storeu_ps(gradient + i, _mm_mul_ps(grad_vec, derivative));
    }
  #endif
    for (; i < count; ++i) gradient[i] *= 1.0f - output[i] * output[i];
  }

  void softmax_backward(float* gradient, const float* output,
                        std::size_t batch, std::size_t classes) {
    for (std::size_t b = 0; b < batch; ++b) {
      const std::size_t offset = b * classes;
      float dot = 0.0f;
      std::size_t c = 0;

  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
      __m128 dot_vec = _mm_setzero_ps();
      for (; c + 4 <= classes; c += 4) {
        __m128 grad_v = _mm_loadu_ps(gradient + offset + c);
        __m128 out_v = _mm_loadu_ps(output + offset + c);
        dot_vec = _mm_add_ps(dot_vec, _mm_mul_ps(grad_v, out_v));
      }
      alignas(16) float dot_lanes[4];
      _mm_store_ps(dot_lanes, dot_vec);
      dot = dot_lanes[0] + dot_lanes[1] + dot_lanes[2] + dot_lanes[3];
  #endif
      for (; c < classes; ++c) dot += gradient[offset + c] * output[offset + c];

      c = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
      __m128 dot_all = _mm_set1_ps(dot);
      for (; c + 4 <= classes; c += 4) {
        __m128 grad_v = _mm_loadu_ps(gradient + offset + c);
        __m128 out_v = _mm_loadu_ps(output + offset + c);
        // output * (gradient - dot)
        __m128 res = _mm_mul_ps(out_v, _mm_sub_ps(grad_v, dot_all));
        _mm_storeu_ps(gradient + offset + c, res);
      }
  #endif
      for (; c < classes; ++c) {
        gradient[offset + c] = output[offset + c] * (gradient[offset + c] - dot);
      }
    }
  }
}
