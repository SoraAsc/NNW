#pragma once

#include <cstddef>

namespace nnw::backend::cpu {

void add(const float* a, const float* b, float* out, std::size_t count);
void sub(const float* a, const float* b, float* out, std::size_t count);
void mul(const float* a, const float* b, float* out, std::size_t count);
void square(const float* input, float* out, std::size_t count);
void mul_scalar(const float* input, float scalar, float* out, std::size_t count);
float mean(const float* input, std::size_t count);
float sum(const float* input, std::size_t count);
void exp(const float* input, float* out, std::size_t count);
void log(const float* input, float* out, std::size_t count, float epsilon);
void clamp(const float* input, float* out, std::size_t count,
           float min_value, float max_value);
void minimum(const float* a, const float* b, float* out, std::size_t count);
void maximum(const float* a, const float* b, float* out, std::size_t count);

void add_rowwise(const float* matrix, const float* row, float* out,
                 std::size_t rows, std::size_t cols);
void reduce_sum_rows(const float* matrix, float* out,
                     std::size_t rows, std::size_t cols);
void matmul(const float* a, const float* b, float* out,
            std::size_t m, std::size_t k, std::size_t n);
void sum_last_dim(const float* input, float* out,
                  std::size_t rows, std::size_t columns);
void softmax(const float* input, float* out,
             std::size_t rows, std::size_t columns);

} // namespace nnw::backend::cpu
