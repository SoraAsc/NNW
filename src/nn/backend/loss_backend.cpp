#include "nn/backend/loss_backend.h"
#include <algorithm>
#include <cmath>

#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
#include <immintrin.h>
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
  float binary_cross_entropy(const float* predicted, const float* target,
                            std::size_t count, float epsilon) {
    float total = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
      const float p = std::clamp(predicted[i], epsilon, 1.0f - epsilon);
      total += -target[i] * std::log(p) - (1.0f - target[i]) * std::log(1.0f - p);
    }
    return total / static_cast<float>(count);
  }

  void binary_cross_entropy_backward(const float* predicted, const float* target,
                                    float* gradient, std::size_t count, float epsilon) {
    const float scale = 1.0f / static_cast<float>(count);
    std::size_t i = 0;

  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 min_vec = _mm_set1_ps(epsilon);
    const __m128 max_vec = _mm_set1_ps(1.0f - epsilon);
    const __m128 ones = _mm_set1_ps(1.0f);
    const __m128 scale_vec = _mm_set1_ps(scale);

    for (; i + 4 <= count; i += 4) {
      __m128 p = _mm_loadu_ps(predicted + i);
      __m128 t = _mm_loadu_ps(target + i);

      // p = clamp(p, epsilon, 1.0 - epsilon)
      p = _mm_max_ps(p, min_vec);
      p = _mm_min_ps(p, max_vec);

      // Numerator: (p - target)
      __m128 num = _mm_sub_ps(p, t);
      
      // Denominator: p * (1.0 - p)
      __m128 den = _mm_mul_ps(p, _mm_sub_ps(ones, p));
      
      // (num / den) * scale
      __m128 result = _mm_mul_ps(_mm_div_ps(num, den), scale_vec);
      _mm_storeu_ps(gradient + i, result);
    }
  #endif

    for (; i < count; ++i) {
      const float p = std::clamp(predicted[i], epsilon, 1.0f - epsilon);
      gradient[i] = ((p - target[i]) / (p * (1.0f - p))) * scale;
    }
  }
}
