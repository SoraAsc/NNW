#include "nn/backend/tensor_backend.h"
#include "nn/backend/optimizer_backend.h"

#include <algorithm>
#include <cmath>

#include "nn/backend/gpu_backend.h"
#include "simd_utils.h"

namespace nnw::backend::cpu {

#if NNW_HAS_AVX_DISPATCH
  static bool avx_fma_available() {
    static const bool available =
        __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
    return available;
  }

  NNW_AVX_TARGET static void matmul_avx_fma(const float* a, const float* b,
                                            float* out, std::size_t m,
                                            std::size_t k, std::size_t n,
                                            const float* row_bias) {
    for (std::size_t i = 0; i < m; ++i) {
      float* out_row = out + i * n;
      std::fill_n(out_row, n, row_bias ? row_bias[i] : 0.0f);
      std::size_t k_idx = 0;
      // Eight rows of b per pass keep the running sums in registers instead of loading and
      // storing out_row for every row. The order of the additions is unchanged.
      for (; k_idx + 8 <= k; k_idx += 8) {
        const float* a_values = a + i * k + k_idx;
        const float* b_rows = b + k_idx * n;
        __m256 values[8];
        for (std::size_t r = 0; r < 8; ++r) values[r] = _mm256_set1_ps(a_values[r]);
        std::size_t j = 0;
        for (; j + 16 <= n; j += 16) {
          __m256 low = _mm256_loadu_ps(out_row + j);
          __m256 high = _mm256_loadu_ps(out_row + j + 8);
          for (std::size_t r = 0; r < 8; ++r) {
            low = _mm256_fmadd_ps(values[r], _mm256_loadu_ps(b_rows + r * n + j), low);
            high = _mm256_fmadd_ps(values[r], _mm256_loadu_ps(b_rows + r * n + j + 8), high);
          }
          _mm256_storeu_ps(out_row + j, low);
          _mm256_storeu_ps(out_row + j + 8, high);
        }
        for (; j < n; ++j)
          for (std::size_t r = 0; r < 8; ++r) out_row[j] += a_values[r] * b_rows[r * n + j];
      }
      for (; k_idx < k; ++k_idx) {
        const __m256 value_vec = _mm256_set1_ps(a[i * k + k_idx]);
        const float* b_row = b + k_idx * n;
        std::size_t j = 0;
        for (; j + 8 <= n; j += 8) {
          const __m256 current = _mm256_loadu_ps(out_row + j);
          const __m256 values = _mm256_loadu_ps(b_row + j);
          _mm256_storeu_ps(out_row + j,
                          _mm256_fmadd_ps(value_vec, values, current));
        }
        for (; j < n; ++j) out_row[j] += a[i * k + k_idx] * b_row[j];
      }
    }
  }
#endif

  void add(const float* a, const float* b, float* out, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    for (; i + 4 <= count; i += 4)
      _mm_storeu_ps(out + i, _mm_add_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
  #endif
    for (; i < count; ++i) out[i] = a[i] + b[i];
  }

  void sub(const float* a, const float* b, float* out, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    for (; i + 4 <= count; i += 4)
      _mm_storeu_ps(out + i, _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
  #endif
    for (; i < count; ++i) out[i] = a[i] - b[i];
  }

  void mul(const float* a, const float* b, float* out, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    for (; i + 4 <= count; i += 4)
      _mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
  #endif
    for (; i < count; ++i) out[i] = a[i] * b[i];
  }

  void square(const float* input, float* out, std::size_t count) {
    mul(input, input, out, count);
  }

  void mul_scalar(const float* input, float scalar, float* out, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 scalar_vec = _mm_set1_ps(scalar);
    for (; i + 4 <= count; i += 4)
      _mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(input + i), scalar_vec));
  #endif
    for (; i < count; ++i) out[i] = input[i] * scalar;
  }

  float mean(const float* input, std::size_t count) {
    if (count == 0) return 0.0f;
    return sum(input, count) / static_cast<float>(count);
  }

  float sum(const float* input, std::size_t count) {
    float result = 0.0f;
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    __m128 sums = _mm_setzero_ps();
    for (; i + 4 <= count; i += 4)
      sums = _mm_add_ps(sums, _mm_loadu_ps(input + i));
    
  __m128 t1 = _mm_add_ps(sums, _mm_movehl_ps(sums, sums)); 
  __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1, t1, 1));
  result = _mm_cvtss_f32(t2);
  #endif
    for (; i < count; ++i) result += input[i];
    return result;
  }

  void exp(const float* input, float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) out[i] = std::exp(input[i]);
  }

  void log(const float* input, float* out, std::size_t count, float epsilon) {
    for (std::size_t i = 0; i < count; ++i) out[i] = std::log(std::max(input[i], epsilon));
  }

  void clamp(const float* input, float* out, std::size_t count,
            float min_value, float max_value) {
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
    for (; i < count; ++i)
      out[i] = std::min(std::max(input[i], min_value), max_value);
  }

  void minimum(const float* a, const float* b, float* out, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    for (; i + 4 <= count; i += 4)
      _mm_storeu_ps(out + i, _mm_min_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
  #endif
    for (; i < count; ++i) out[i] = std::min(a[i], b[i]);
  }

  void maximum(const float* a, const float* b, float* out, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    for (; i + 4 <= count; i += 4)
      _mm_storeu_ps(out + i, _mm_max_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
  #endif
    for (; i < count; ++i) out[i] = std::max(a[i], b[i]);
  }

  void add_rowwise(const float* matrix, const float* row, float* out,
                  std::size_t rows, std::size_t cols) {
    for (std::size_t i = 0; i < rows; ++i)
      add(matrix + i * cols, row, out + i * cols, cols);
  }

  void reduce_sum_rows(const float* matrix, float* out,
                      std::size_t rows, std::size_t cols) {
    std::fill(out, out + cols, 0.0f);
    for (std::size_t i = 0; i < rows; ++i)
      add(out, matrix + i * cols, out, cols);
  }

  static void matmul_impl(const float* a, const float* b, float* out,
                          std::size_t m, std::size_t k, std::size_t n,
                          const float* row_bias) {
  #if NNW_HAS_AVX_DISPATCH
    if (avx_fma_available()) {
      matmul_avx_fma(a, b, out, m, k, n, row_bias);
      return;
    }
  #endif
    for (std::size_t i = 0; i < m; ++i) {
      float* out_row = out + i * n;
      // Bias replaces zero initialization, avoiding a separate pass after multiplication.
      std::fill_n(out_row, n, row_bias ? row_bias[i] : 0.0f);
      for (std::size_t k_idx = 0; k_idx < k; ++k_idx) {
        const float value = a[i * k + k_idx];
        const float* b_row = b + k_idx * n;
        std::size_t j = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
        const __m128 value_vec = _mm_set1_ps(value);
        for (; j + 4 <= n; j += 4) {
          const __m128 current = _mm_loadu_ps(out_row + j);
          const __m128 values = _mm_loadu_ps(b_row + j);
          _mm_storeu_ps(out_row + j,
                        _mm_add_ps(current, _mm_mul_ps(value_vec, values)));
        }
  #endif
        for (; j < n; ++j) out_row[j] += value * b_row[j];
      }
    }
  }

  void matmul(const float* a, const float* b, float* out,
              std::size_t m, std::size_t k, std::size_t n) {
    if (nnw::backend::gpu::matmul(a, b, out, m, k, n)) return;
    matmul_impl(a, b, out, m, k, n, nullptr);
  }

  void matmul_with_row_bias(const float* a, const float* b, const float* bias, float* out,
                            std::size_t rows, std::size_t inner, std::size_t columns) {
    matmul_impl(a, b, out, rows, inner, columns, bias);
  }

  void sum_last_dim(const float* input, float* out,
                    std::size_t rows, std::size_t columns) {
    for (std::size_t row = 0; row < rows; ++row)
      out[row] = sum(input + row * columns, columns);
  }

  void softmax(const float* input, float* out,
              std::size_t rows, std::size_t columns) {
    for (std::size_t row_index = 0; row_index < rows; ++row_index) {
      const float* row = input + row_index * columns;
      float* result = out + row_index * columns;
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
    for (std::size_t column = 0; column < columns; ++column)
      result[column] *= inv_sum;
    }
  }

  void add_scalar_inplace(float* values, float scalar, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 scalar_vec = _mm_set1_ps(scalar);
    for (; i + 4 <= count; i += 4) {
      _mm_storeu_ps(values + i, _mm_add_ps(_mm_loadu_ps(values + i), scalar_vec));
    }
  #endif
    for (; i < count; ++i) values[i] += scalar;
  }

  void sub_scalar_inplace(float* values, float scalar, std::size_t count) {
    std::size_t i = 0;
  #if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
    const __m128 scalar_vec = _mm_set1_ps(scalar);
    for (; i + 4 <= count; i += 4) {
      _mm_storeu_ps(values + i, _mm_sub_ps(_mm_loadu_ps(values + i), scalar_vec));
    }
  #endif
    for (; i < count; ++i) values[i] -= scalar;
  }

  void transpose(const float* input, float* out, std::size_t rows, std::size_t columns) {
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

  float std_val(const float* input, std::size_t count) {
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
