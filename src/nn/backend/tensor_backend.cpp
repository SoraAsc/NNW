#include "nn/backend/tensor_backend.h"
#include "nn/backend/optimizer_backend.h"

#include <algorithm>
#include <cmath>

#include "nn/backend/gpu_backend.h"
#include "simd_utils.h"
#include "thread_pool.h"

namespace nnw::backend::cpu {

#if NNW_HAS_AVX_DISPATCH
static bool avx_fma_available() {
  static const bool available = __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
  return available;
}

NNW_AVX_TARGET static void matmul_4rows_avx_fma(const float *a, const float *b, float *out,
                                                std::size_t k, std::size_t n,
                                                const float *row_bias) {
  const float *a0 = a + 0 * k, *a1 = a + 1 * k, *a2 = a + 2 * k, *a3 = a + 3 * k;
  float *c0 = out + 0 * n, *c1 = out + 1 * n, *c2 = out + 2 * n, *c3 = out + 3 * n;

  const float b0 = row_bias ? row_bias[0] : 0.0f;
  const float b1 = row_bias ? row_bias[1] : 0.0f;
  const float b2 = row_bias ? row_bias[2] : 0.0f;
  const float b3 = row_bias ? row_bias[3] : 0.0f;
  const __m256 init0 = _mm256_set1_ps(b0), init1 = _mm256_set1_ps(b1);
  const __m256 init2 = _mm256_set1_ps(b2), init3 = _mm256_set1_ps(b3);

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
    float s0 = b0, s1 = b1, s2 = b2, s3 = b3;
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

NNW_AVX_TARGET static void matmul_1row_avx_fma(const float *a_row, const float *b, float *out_row,
                                               std::size_t k, std::size_t n, float bias) {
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

NNW_AVX_TARGET static void matmul_avx_fma(const float *a, const float *b, float *out, std::size_t m,
                                          std::size_t k, std::size_t n, const float *row_bias) {
  constexpr std::size_t kParallelThreshold = 1048576; // 1M MACs
  const std::size_t full_blocks = m / 4;
  if (full_blocks >= 4 && m * k * n >= kParallelThreshold) {
    parallel_for(full_blocks, [&](std::size_t block) {
      const std::size_t i = block * 4;
      matmul_4rows_avx_fma(a + i * k, b, out + i * n, k, n, row_bias ? row_bias + i : nullptr);
    });
    for (std::size_t i = full_blocks * 4; i < m; ++i)
      matmul_1row_avx_fma(a + i * k, b, out + i * n, k, n, row_bias ? row_bias[i] : 0.0f);
    return;
  }

  std::size_t i = 0;
  for (; i + 4 <= m; i += 4)
    matmul_4rows_avx_fma(a + i * k, b, out + i * n, k, n, row_bias ? row_bias + i : nullptr);
  for (; i < m; ++i)
    matmul_1row_avx_fma(a + i * k, b, out + i * n, k, n, row_bias ? row_bias[i] : 0.0f);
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
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  for (; i + 4 <= count; i += 4) _mm_storeu_ps(out + i, simd::exp_ps(_mm_loadu_ps(input + i)));
#endif
  for (; i < count; ++i) out[i] = std::exp(input[i]);
}

void log(const float *input, float *out, std::size_t count, float epsilon) {
  std::size_t i = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  const __m128 eps_vec = _mm_set1_ps(epsilon);
  for (; i + 4 <= count; i += 4)
    _mm_storeu_ps(out + i, simd::log_ps(_mm_max_ps(_mm_loadu_ps(input + i), eps_vec)));
#endif
  for (; i < count; ++i) out[i] = std::log(std::max(input[i], epsilon));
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
  if (columns == 0) return;
  for (std::size_t row_index = 0; row_index < rows; ++row_index) {
    const float *row = input + row_index * columns;
    float *result = out + row_index * columns;

    float row_max = row[0];
    std::size_t col = 1;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    if (columns >= 4) {
      __m128 max_vec = _mm_loadu_ps(row);
      for (col = 4; col + 4 <= columns; col += 4)
        max_vec = _mm_max_ps(max_vec, _mm_loadu_ps(row + col));
      alignas(16) float lanes[4];
      _mm_store_ps(lanes, max_vec);
      row_max = std::max(std::max(lanes[0], lanes[1]), std::max(lanes[2], lanes[3]));
    }
#endif
    for (; col < columns; ++col) row_max = std::max(row_max, row[col]);

    float sum_exp = 0.0f;
    col = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 max_broadcast = _mm_set1_ps(row_max);
    __m128 sum_vec = _mm_setzero_ps();
    for (; col + 4 <= columns; col += 4) {
      const __m128 e = simd::exp_ps(_mm_sub_ps(_mm_loadu_ps(row + col), max_broadcast));
      _mm_storeu_ps(result + col, e);
      sum_vec = _mm_add_ps(sum_vec, e);
    }
    sum_exp = simd::horizontal_sum_ps(sum_vec);
#endif
    for (; col < columns; ++col) {
      result[col] = std::exp(row[col] - row_max);
      sum_exp += result[col];
    }

    const float inv_sum = 1.0f / sum_exp;
    mul_scalar(result, inv_sum, result, columns);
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
  constexpr std::size_t kBlock = 16;
  for (std::size_t r = 0; r < rows; r += kBlock) {
    for (std::size_t c = 0; c < columns; c += kBlock) {
      const std::size_t max_r = std::min(r + kBlock, rows);
      const std::size_t max_c = std::min(c + kBlock, columns);
      std::size_t i = r;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
      for (; i + 4 <= max_r; i += 4) {
        std::size_t j = c;
        for (; j + 4 <= max_c; j += 4) {
          __m128 r0 = _mm_loadu_ps(input + (i + 0) * columns + j);
          __m128 r1 = _mm_loadu_ps(input + (i + 1) * columns + j);
          __m128 r2 = _mm_loadu_ps(input + (i + 2) * columns + j);
          __m128 r3 = _mm_loadu_ps(input + (i + 3) * columns + j);
          _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
          _mm_storeu_ps(out + (j + 0) * rows + i, r0);
          _mm_storeu_ps(out + (j + 1) * rows + i, r1);
          _mm_storeu_ps(out + (j + 2) * rows + i, r2);
          _mm_storeu_ps(out + (j + 3) * rows + i, r3);
        }
        for (; j < max_c; ++j) {
          for (std::size_t ii = i; ii < i + 4; ++ii) out[j * rows + ii] = input[ii * columns + j];
        }
      }
#endif
      for (; i < max_r; ++i) {
        for (std::size_t j = c; j < max_c; ++j) out[j * rows + i] = input[i * columns + j];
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
