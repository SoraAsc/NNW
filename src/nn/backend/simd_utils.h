#pragma once

#if defined(NNW_ENABLE_SIMD)
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))

#include <immintrin.h>

#define NNW_HAS_AVX_DISPATCH 1
#define NNW_AVX_TARGET __attribute__((target("avx,fma")))

#elif defined(__SSE2__)
#include <emmintrin.h>

#define NNW_HAS_AVX_DISPATCH 0
#define NNW_AVX_TARGET

#else
#define NNW_HAS_AVX_DISPATCH 0
#define NNW_AVX_TARGET
#endif

#else
#define NNW_HAS_AVX_DISPATCH 0
#define NNW_AVX_TARGET
#endif

#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
namespace nnw::backend::cpu::simd {

inline __m128 exp_ps(__m128 x) {
  const __m128 max_x = _mm_set1_ps(88.3762626647949f);
  const __m128 min_x = _mm_set1_ps(-87.33654475f);
  const __m128 underflow_mask = _mm_cmpge_ps(x, min_x);
  x = _mm_max_ps(_mm_min_ps(x, max_x), min_x);

  const __m128 log2e = _mm_set1_ps(1.44269504088896341f);
  const __m128 half = _mm_set1_ps(0.5f);
  const __m128 fx = _mm_add_ps(_mm_mul_ps(x, log2e), half);
  __m128i ki = _mm_cvttps_epi32(fx);
  __m128 kf = _mm_cvtepi32_ps(ki);
  // Adjust floor for negative values since cvttps truncates toward zero.
  const __m128 neg_adjust = _mm_and_ps(_mm_cmpgt_ps(kf, fx), _mm_set1_ps(1.0f));
  kf = _mm_sub_ps(kf, neg_adjust);
  ki = _mm_cvttps_epi32(kf);

  const __m128 ln2_hi = _mm_set1_ps(0.693359375f);
  const __m128 ln2_lo = _mm_set1_ps(-2.12194440e-4f);
  const __m128 r = _mm_sub_ps(_mm_sub_ps(x, _mm_mul_ps(kf, ln2_hi)), _mm_mul_ps(kf, ln2_lo));
  const __m128 r2 = _mm_mul_ps(r, r);

  __m128 p = _mm_set1_ps(1.9875691500e-4f);
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.3981999507e-3f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(8.3334519073e-3f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(4.1665795894e-2f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.6666665459e-1f));
  p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(5.0000001201e-1f));
  p = _mm_add_ps(_mm_mul_ps(p, r2), _mm_add_ps(r, _mm_set1_ps(1.0f)));

  const __m128 pow2k = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ki, _mm_set1_epi32(127)), 23));
  return _mm_and_ps(_mm_mul_ps(p, pow2k), underflow_mask);
}

inline float horizontal_sum_ps(__m128 v) {
  const __m128 t1 = _mm_add_ps(v, _mm_movehl_ps(v, v));
  const __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1, t1, 1));
  return _mm_cvtss_f32(t2);
}

inline __m128 log_ps(__m128 x) {
  const __m128i inv_mant_mask = _mm_set1_epi32(~0x7f800000);
  const __m128i half_bits = _mm_set1_epi32(0x3f000000); // 0.5f

  // Extract unbiased exponent e and mantissa m in [0.5, 1.0).
  __m128i emm0 = _mm_srli_epi32(_mm_castps_si128(x), 23);
  emm0 = _mm_sub_epi32(emm0, _mm_set1_epi32(127));
  __m128 e = _mm_add_ps(_mm_cvtepi32_ps(emm0), _mm_set1_ps(1.0f));
  __m128 m =
      _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(_mm_castps_si128(x), inv_mant_mask), half_bits));

  // Shift m into [sqrt(0.5), sqrt(2)) for better polynomial convergence.
  const __m128 mask = _mm_cmplt_ps(m, _mm_set1_ps(0.707106781186547524f));
  const __m128 tmp = _mm_and_ps(m, mask);
  m = _mm_sub_ps(m, _mm_set1_ps(1.0f));
  e = _mm_sub_ps(e, _mm_and_ps(_mm_set1_ps(1.0f), mask));
  m = _mm_add_ps(m, tmp);

  const __m128 m2 = _mm_mul_ps(m, m);
  __m128 y = _mm_set1_ps(7.0376836292e-2f);
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(-1.1514610310e-1f));
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(1.1676998740e-1f));
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(-1.2420140846e-1f));
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(1.4249322787e-1f));
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(-1.6668057665e-1f));
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(2.0000714765e-1f));
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(-2.4999993993e-1f));
  y = _mm_add_ps(_mm_mul_ps(y, m), _mm_set1_ps(3.3333331174e-1f));
  y = _mm_mul_ps(y, _mm_mul_ps(m, m2));

  y = _mm_add_ps(y, _mm_mul_ps(e, _mm_set1_ps(-2.12194440e-4f)));
  y = _mm_sub_ps(y, _mm_mul_ps(m2, _mm_set1_ps(0.5f)));
  return _mm_add_ps(_mm_add_ps(m, y), _mm_mul_ps(e, _mm_set1_ps(0.693359375f)));
}

} // namespace nnw::backend::cpu::simd
#endif
