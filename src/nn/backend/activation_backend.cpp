#include "nn/backend/activation_backend.h"
#include <algorithm>
#include <cmath>

#include "simd_utils.h"

namespace nnw::backend::cpu {

void relu_forward(float *values, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  const __m128 zero = _mm_setzero_ps();
  for (; i + 4 <= count; i += 4) {
    _mm_storeu_ps(values + i, _mm_max_ps(_mm_loadu_ps(values + i), zero));
  }
#endif
  for (; i < count; ++i) values[i] = std::max(values[i], 0.0f);
}

void relu_backward(float *gradient, const float *output, std::size_t count) {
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

void sigmoid_forward(float *values, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  const __m128 ones = _mm_set1_ps(1.0f);
  const __m128 zero = _mm_setzero_ps();
  for (; i + 4 <= count; i += 4) {
    const __m128 neg_x = _mm_sub_ps(zero, _mm_loadu_ps(values + i));
    const __m128 denom = _mm_add_ps(ones, simd::exp_ps(neg_x));
    _mm_storeu_ps(values + i, _mm_div_ps(ones, denom));
  }
#endif
  for (; i < count; ++i) values[i] = 1.0f / (1.0f + std::exp(-values[i]));
}
void sigmoid_backward(float *gradient, const float *output, std::size_t count) {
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

#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
namespace {
// Rational minimax approximation (13th / 6th degree), accurate to a few ulp.
__m128 tanh_ps(__m128 x) {
  const __m128 limit = _mm_set1_ps(7.90531110763549805f);
  // This operand order keeps NaN inputs as NaN.
  x = _mm_max_ps(_mm_sub_ps(_mm_setzero_ps(), limit), _mm_min_ps(limit, x));
  const __m128 x2 = _mm_mul_ps(x, x);
  auto horner = [&](__m128 acc, float c) {
    return _mm_add_ps(_mm_mul_ps(acc, x2), _mm_set1_ps(c));
  };
  __m128 p = _mm_set1_ps(-2.76076847742355e-16f);
  p = horner(p, 2.00018790482477e-13f);
  p = horner(p, -8.60467152213735e-11f);
  p = horner(p, 5.12229709037114e-08f);
  p = horner(p, 1.48572235717979e-05f);
  p = horner(p, 6.37261928875436e-04f);
  p = horner(p, 4.89352455891786e-03f);
  __m128 q = _mm_set1_ps(1.19825839466702e-06f);
  q = horner(q, 1.18534705686654e-04f);
  q = horner(q, 2.26843463243900e-03f);
  q = horner(q, 4.89352518554385e-03f);
  return _mm_div_ps(_mm_mul_ps(x, p), q);
}
} // namespace
#endif

void tanh_forward(float *values, std::size_t count) {
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  std::size_t i = 0;
  for (; i + 4 <= count; i += 4) _mm_storeu_ps(values + i, tanh_ps(_mm_loadu_ps(values + i)));
  if (i < count) {
    // Same kernel for the tail, so a value never depends on its position in the batch.
    alignas(16) float lanes[4] = {};
    std::copy(values + i, values + count, lanes);
    _mm_store_ps(lanes, tanh_ps(_mm_load_ps(lanes)));
    std::copy(lanes, lanes + (count - i), values + i);
  }
#else
  for (std::size_t i = 0; i < count; ++i) values[i] = std::tanh(values[i]);
#endif
}
void tanh_backward(float *gradient, const float *output, std::size_t count) {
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

void softmax_backward(float *gradient, const float *output, std::size_t batch,
                      std::size_t classes) {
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
} // namespace nnw::backend::cpu
