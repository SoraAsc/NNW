#include "nn/backend/tensor_backend.h"
#include "nn/backend/optimizer_backend.h"

#include <algorithm>
#include <cmath>

#include "nn/backend/gpu_backend.h"
#include "simd_utils.h"

namespace nnw::backend::cpu {

#if NNW_HAS_AVX_DISPATCH
static bool avx_fma_available() {
  static const bool available = __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
  return available;
}

// Computes C[m, n] = A[m, k] @ B[k, n] (+ optional per-row bias).
// Accumulates a 4x16 tile of C in YMM registers across the full k dimension so C is written
// once and each loaded B vector is reused across 4 rows of A.
NNW_AVX_TARGET static void matmul_avx_fma(const float *a, const float *b, float *out, std::size_t m,
                                          std::size_t k, std::size_t n, const float *row_bias) {
  std::size_t i = 0;

  // 4 rows of A at a time (4x16 tile = 8 accumulators + 2 B vectors + 1 A broadcast = 11 YMMs).
  for (; i + 4 <= m; i += 4) {
    const float *a0 = a + (i + 0) * k;
    const float *a1 = a + (i + 1) * k;
    const float *a2 = a + (i + 2) * k;
    const float *a3 = a + (i + 3) * k;
    float *c0 = out + (i + 0) * n;
    float *c1 = out + (i + 1) * n;
    float *c2 = out + (i + 2) * n;
    float *c3 = out + (i + 3) * n;

    const __m256 init0 = _mm256_set1_ps(row_bias ? row_bias[i + 0] : 0.0f);
    const __m256 init1 = _mm256_set1_ps(row_bias ? row_bias[i + 1] : 0.0f);
    const __m256 init2 = _mm256_set1_ps(row_bias ? row_bias[i + 2] : 0.0f);
    const __m256 init3 = _mm256_set1_ps(row_bias ? row_bias[i + 3] : 0.0f);

    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) {
      __m256 acc0_lo = init0, acc0_hi = init0;
      __m256 acc1_lo = init1, acc1_hi = init1;
      __m256 acc2_lo = init2, acc2_hi = init2;
      __m256 acc3_lo = init3, acc3_hi = init3;

      for (std::size_t p = 0; p < k; ++p) {
        const float *b_row = b + p * n + j;
        const __m256 b_lo = _mm256_loadu_ps(b_row);
        const __m256 b_hi = _mm256_loadu_ps(b_row + 8);

        const __m256 v0 = _mm256_set1_ps(a0[p]);
        acc0_lo = _mm256_fmadd_ps(v0, b_lo, acc0_lo);
        acc0_hi = _mm256_fmadd_ps(v0, b_hi, acc0_hi);

        const __m256 v1 = _mm256_set1_ps(a1[p]);
        acc1_lo = _mm256_fmadd_ps(v1, b_lo, acc1_lo);
        acc1_hi = _mm256_fmadd_ps(v1, b_hi, acc1_hi);

        const __m256 v2 = _mm256_set1_ps(a2[p]);
        acc2_lo = _mm256_fmadd_ps(v2, b_lo, acc2_lo);
        acc2_hi = _mm256_fmadd_ps(v2, b_hi, acc2_hi);

        const __m256 v3 = _mm256_set1_ps(a3[p]);
        acc3_lo = _mm256_fmadd_ps(v3, b_lo, acc3_lo);
        acc3_hi = _mm256_fmadd_ps(v3, b_hi, acc3_hi);
      }

      _mm256_storeu_ps(c0 + j, acc0_lo);
      _mm256_storeu_ps(c0 + j + 8, acc0_hi);
      _mm256_storeu_ps(c1 + j, acc1_lo);
      _mm256_storeu_ps(c1 + j + 8, acc1_hi);
      _mm256_storeu_ps(c2 + j, acc2_lo);
      _mm256_storeu_ps(c2 + j + 8, acc2_hi);
      _mm256_storeu_ps(c3 + j, acc3_lo);
      _mm256_storeu_ps(c3 + j + 8, acc3_hi);
    }

    for (; j + 8 <= n; j += 8) {
      __m256 acc0 = init0, acc1 = init1, acc2 = init2, acc3 = init3;
      for (std::size_t p = 0; p < k; ++p) {
        const __m256 b_vec = _mm256_loadu_ps(b + p * n + j);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[p]), b_vec, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[p]), b_vec, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[p]), b_vec, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[p]), b_vec, acc3);
      }
      _mm256_storeu_ps(c0 + j, acc0);
      _mm256_storeu_ps(c1 + j, acc1);
      _mm256_storeu_ps(c2 + j, acc2);
      _mm256_storeu_ps(c3 + j, acc3);
    }

    for (; j < n; ++j) {
      float s0 = row_bias ? row_bias[i + 0] : 0.0f;
      float s1 = row_bias ? row_bias[i + 1] : 0.0f;
      float s2 = row_bias ? row_bias[i + 2] : 0.0f;
      float s3 = row_bias ? row_bias[i + 3] : 0.0f;
      for (std::size_t p = 0; p < k; ++p) {
        const float bv = b[p * n + j];
        s0 += a0[p] * bv;
        s1 += a1[p] * bv;
        s2 += a2[p] * bv;
        s3 += a3[p] * bv;
      }
      c0[j] = s0;
      c1[j] = s1;
      c2[j] = s2;
      c3[j] = s3;
    }
  }

  // Remaining rows (0..3).
  for (; i < m; ++i) {
    const float *a_row = a + i * k;
    float *out_row = out + i * n;
    const float bias = row_bias ? row_bias[i] : 0.0f;
    const __m256 init = _mm256_set1_ps(bias);

    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
      __m256 acc = init;
      for (std::size_t p = 0; p < k; ++p)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(a_row[p]), _mm256_loadu_ps(b + p * n + j), acc);
      _mm256_storeu_ps(out_row + j, acc);
    }
    for (; j < n; ++j) {
      float sum = bias;
      for (std::size_t p = 0; p < k; ++p) sum += a_row[p] * b[p * n + j];
      out_row[j] = sum;
    }
  }
}
#endif

void add(const float *a, const float *b, float *out, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  for (; i + 4 <= count; i += 4)
    _mm_storeu_ps(out + i, _mm_add_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
#endif
  for (; i < count; ++i) out[i] = a[i] + b[i];
}

void sub(const float *a, const float *b, float *out, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  for (; i + 4 <= count; i += 4)
    _mm_storeu_ps(out + i, _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
#endif
  for (; i < count; ++i) out[i] = a[i] - b[i];
}

void mul(const float *a, const float *b, float *out, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  for (; i + 4 <= count; i += 4)
    _mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
#endif
  for (; i < count; ++i) out[i] = a[i] * b[i];
}

void square(const float *input, float *out, std::size_t count) { mul(input, input, out, count); }

void mul_scalar(const float *input, float scalar, float *out, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  const __m128 scalar_vec = _mm_set1_ps(scalar);
  for (; i + 4 <= count; i += 4)
    _mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(input + i), scalar_vec));
#endif
  for (; i < count; ++i) out[i] = input[i] * scalar;
}

float mean(const float *input, std::size_t count) {
  if (count == 0) return 0.0f;
  return sum(input, count) / static_cast<float>(count);
}

float sum(const float *input, std::size_t count) {
  float result = 0.0f;
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  __m128 sums = _mm_setzero_ps();
  for (; i + 4 <= count; i += 4) sums = _mm_add_ps(sums, _mm_loadu_ps(input + i));

  __m128 t1 = _mm_add_ps(sums, _mm_movehl_ps(sums, sums));
  __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1, t1, 1));
  result = _mm_cvtss_f32(t2);
#endif
  for (; i < count; ++i) result += input[i];
  return result;
}

void exp(const float *input, float *out, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) out[i] = std::exp(input[i]);
}

void log(const float *input, float *out, std::size_t count, float epsilon) {
  for (std::size_t i = 0; i < count; ++i) out[i] = std::log(std::max(input[i], epsilon));
}

void clamp(const float *input, float *out, std::size_t count, float min_value, float max_value) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  const __m128 min_vec = _mm_set1_ps(min_value);
  const __m128 max_vec = _mm_set1_ps(max_value);
  for (; i + 4 <= count; i += 4) {
    __m128 val = _mm_loadu_ps(input + i);
    val = _mm_max_ps(val, min_vec); // Apply min
    val = _mm_min_ps(val, max_vec); // Apply max
    _mm_storeu_ps(out + i, val);
  }
#endif
  for (; i < count; ++i) out[i] = std::min(std::max(input[i], min_value), max_value);
}

void minimum(const float *a, const float *b, float *out, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  for (; i + 4 <= count; i += 4)
    _mm_storeu_ps(out + i, _mm_min_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
#endif
  for (; i < count; ++i) out[i] = std::min(a[i], b[i]);
}

void maximum(const float *a, const float *b, float *out, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  for (; i + 4 <= count; i += 4)
    _mm_storeu_ps(out + i, _mm_max_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
#endif
  for (; i < count; ++i) out[i] = std::max(a[i], b[i]);
}

void add_rowwise(const float *matrix, const float *row, float *out, std::size_t rows,
                 std::size_t cols) {
  for (std::size_t i = 0; i < rows; ++i) add(matrix + i * cols, row, out + i * cols, cols);
}

void reduce_sum_rows(const float *matrix, float *out, std::size_t rows, std::size_t cols) {
  std::fill(out, out + cols, 0.0f);
  for (std::size_t i = 0; i < rows; ++i) add(out, matrix + i * cols, out, cols);
}

static void matmul_impl(const float *a, const float *b, float *out, std::size_t m, std::size_t k,
                        std::size_t n, const float *row_bias) {
#if NNW_HAS_AVX_DISPATCH
  if (avx_fma_available()) {
    matmul_avx_fma(a, b, out, m, k, n, row_bias);
    return;
  }
#endif
  for (std::size_t i = 0; i < m; ++i) {
    float *out_row = out + i * n;
    // Bias replaces zero initialization, avoiding a separate pass after multiplication.
    std::fill_n(out_row, n, row_bias ? row_bias[i] : 0.0f);
    for (std::size_t k_idx = 0; k_idx < k; ++k_idx) {
      const float value = a[i * k + k_idx];
      const float *b_row = b + k_idx * n;
      std::size_t j = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
      const __m128 value_vec = _mm_set1_ps(value);
      for (; j + 4 <= n; j += 4) {
        const __m128 current = _mm_loadu_ps(out_row + j);
        const __m128 values = _mm_loadu_ps(b_row + j);
        _mm_storeu_ps(out_row + j, _mm_add_ps(current, _mm_mul_ps(value_vec, values)));
      }
#endif
      for (; j < n; ++j) out_row[j] += value * b_row[j];
    }
  }
}

void matmul(const float *a, const float *b, float *out, std::size_t m, std::size_t k,
            std::size_t n) {
  if (nnw::backend::gpu::matmul(a, b, out, m, k, n)) return;
  matmul_impl(a, b, out, m, k, n, nullptr);
}

void matmul_with_row_bias(const float *a, const float *b, const float *bias, float *out,
                          std::size_t rows, std::size_t inner, std::size_t columns) {
  matmul_impl(a, b, out, rows, inner, columns, bias);
}

void sum_last_dim(const float *input, float *out, std::size_t rows, std::size_t columns) {
  for (std::size_t row = 0; row < rows; ++row) out[row] = sum(input + row * columns, columns);
}

void softmax(const float *input, float *out, std::size_t rows, std::size_t columns) {
  for (std::size_t row_index = 0; row_index < rows; ++row_index) {
    const float *row = input + row_index * columns;
    float *result = out + row_index * columns;
    if (columns == 0) continue;

    float row_max = row[0];
    for (std::size_t column = 1; column < columns; ++column)
      row_max = std::max(row_max, row[column]);

    float sum_exp = 0.0f;
    for (std::size_t column = 0; column < columns; ++column) {
      result[column] = std::exp(row[column] - row_max);
      sum_exp += result[column];
    }

    float inv_sum = 1.0f / sum_exp;
    for (std::size_t column = 0; column < columns; ++column) result[column] *= inv_sum;
  }
}

void add_scalar_inplace(float *values, float scalar, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  const __m128 scalar_vec = _mm_set1_ps(scalar);
  for (; i + 4 <= count; i += 4) {
    _mm_storeu_ps(values + i, _mm_add_ps(_mm_loadu_ps(values + i), scalar_vec));
  }
#endif
  for (; i < count; ++i) values[i] += scalar;
}

void sub_scalar_inplace(float *values, float scalar, std::size_t count) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  const __m128 scalar_vec = _mm_set1_ps(scalar);
  for (; i + 4 <= count; i += 4) {
    _mm_storeu_ps(values + i, _mm_sub_ps(_mm_loadu_ps(values + i), scalar_vec));
  }
#endif
  for (; i < count; ++i) values[i] -= scalar;
}

void transpose(const float *input, float *out, std::size_t rows, std::size_t columns) {
  const std::size_t BLOCK_SIZE = 16;

  for (std::size_t r = 0; r < rows; r += BLOCK_SIZE) {
    for (std::size_t c = 0; c < columns; c += BLOCK_SIZE) {
      std::size_t max_r = std::min(r + BLOCK_SIZE, rows);
      std::size_t max_c = std::min(c + BLOCK_SIZE, columns);

      for (std::size_t i = r; i < max_r; ++i) {
        for (std::size_t j = c; j < max_c; ++j) {
          out[j * rows + i] = input[i * columns + j];
        }
      }
    }
  }
}

float std_val(const float *input, std::size_t count) {
  if (count == 0) return 0.0f;

  float mean_value = mean(input, count);

  float sum_squared = 0.0f;
  std::size_t i = 0;

#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  __m128 mean_vec = _mm_set1_ps(mean_value);
  __m128 sum_sq_vec = _mm_setzero_ps();

  for (; i + 4 <= count; i += 4) {
    __m128 val = _mm_loadu_ps(input + i);
    __m128 diff = _mm_sub_ps(val, mean_vec);
    sum_sq_vec = _mm_add_ps(sum_sq_vec, _mm_mul_ps(diff, diff));
  }

  alignas(16) float lanes[4];
  _mm_store_ps(lanes, sum_sq_vec);
  sum_squared = lanes[0] + lanes[1] + lanes[2] + lanes[3];
#endif

  for (; i < count; ++i) {
    const float difference = input[i] - mean_value;
    sum_squared += difference * difference;
  }

  return std::sqrt(sum_squared / static_cast<float>(count));
}

} // namespace nnw::backend::cpu
