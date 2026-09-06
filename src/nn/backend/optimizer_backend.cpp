#include "nn/backend/optimizer_backend.h"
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

  void sgd_update(float* parameters, const float* gradients,
                  float learning_rate, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 lr_vec = _mm_set1_ps(learning_rate);
    for (; i + 4 <= count; i += 4) {
      __m128 p = _mm_loadu_ps(parameters + i);
      __m128 g = _mm_loadu_ps(gradients + i);
      _mm_storeu_ps(parameters + i, _mm_sub_ps(p, _mm_mul_ps(lr_vec, g)));
    }
  #endif
    for (; i < count; ++i) parameters[i] -= learning_rate * gradients[i];
  }

  void adamw_update(float* parameters, const float* gradients, float* first_moment,
                    float* second_moment, std::size_t count, float beta1,
                    float beta2, float one_minus_beta1, float one_minus_beta2,
                    float bias_correction1, float bias_correction2, float epsilon,
                    float learning_rate, float weight_decay) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 b1 = _mm_set1_ps(beta1), b2 = _mm_set1_ps(beta2);
    const __m128 omb1 = _mm_set1_ps(one_minus_beta1), omb2 = _mm_set1_ps(one_minus_beta2);
    const __m128 inv_bias1 = _mm_set1_ps(1.0f / bias_correction1);
    const __m128 inv_bias2 = _mm_set1_ps(1.0f / bias_correction2);
    const __m128 eps = _mm_set1_ps(epsilon);
    const __m128 lr = _mm_set1_ps(learning_rate);
    const __m128 wd = _mm_set1_ps(weight_decay);

    for (; i + 4 <= count; i += 4) {
      __m128 g = _mm_loadu_ps(gradients + i);
      __m128 m = _mm_loadu_ps(first_moment + i);
      __m128 v = _mm_loadu_ps(second_moment + i);
      __m128 p = _mm_loadu_ps(parameters + i);

      // m = beta1 * m + (1-beta1) * g
      m = _mm_add_ps(_mm_mul_ps(b1, m), _mm_mul_ps(omb1, g));
      _mm_storeu_ps(first_moment + i, m);

      // v = beta2 * v + (1-beta2) * g * g
      v = _mm_add_ps(_mm_mul_ps(b2, v), _mm_mul_ps(omb2, _mm_mul_ps(g, g)));
      _mm_storeu_ps(second_moment + i, v);

      // corrected
      __m128 m_hat = _mm_mul_ps(m, inv_bias1);
      __m128 v_hat = _mm_mul_ps(v, inv_bias2);

      // update = m_hat / (sqrt(v_hat) + eps) + weight_decay * p
      __m128 denom = _mm_add_ps(_mm_sqrt_ps(v_hat), eps);
      __m128 update = _mm_add_ps(_mm_div_ps(m_hat, denom), _mm_mul_ps(wd, p));

      // p = p - lr * update
      _mm_storeu_ps(parameters + i, _mm_sub_ps(p, _mm_mul_ps(lr, update)));
    }
  #endif
    // Fallback
    for (; i < count; ++i) {
      const float gradient = gradients[i];
      first_moment[i] = beta1 * first_moment[i] + one_minus_beta1 * gradient;
      second_moment[i] = beta2 * second_moment[i] + one_minus_beta2 * gradient * gradient;
      const float corrected_first = first_moment[i] / bias_correction1;
      const float corrected_second = second_moment[i] / bias_correction2;
      const float update = corrected_first / (std::sqrt(corrected_second) + epsilon) +
                          weight_decay * parameters[i];
      parameters[i] -= learning_rate * update;
    }
  }

} // namespace nnw::backend::cpu
