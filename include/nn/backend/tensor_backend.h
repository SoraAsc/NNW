#pragma once
#include <cstddef>

namespace nnw::backend::cpu {
  void add(const float*, const float*, float*, std::size_t);
  void sub(const float*, const float*, float*, std::size_t);
  void mul(const float*, const float*, float*, std::size_t);
  void square(const float*, float*, std::size_t);
  void mul_scalar(const float*, float, float*, std::size_t);
  float mean(const float*, std::size_t);
  float sum(const float*, std::size_t);
  void exp(const float*, float*, std::size_t);
  void log(const float*, float*, std::size_t, float);
  void clamp(const float*, float*, std::size_t, float, float);
  void minimum(const float*, const float*, float*, std::size_t);
  void maximum(const float*, const float*, float*, std::size_t);
  void add_rowwise(const float*, const float*, float*, std::size_t, std::size_t);
  void reduce_sum_rows(const float*, float*, std::size_t, std::size_t);
  void matmul(const float*, const float*, float*, std::size_t, std::size_t, std::size_t);
  void sum_last_dim(const float*, float*, std::size_t, std::size_t);
  void softmax(const float*, float*, std::size_t, std::size_t);
  void add_scalar_inplace(float*, float, std::size_t);
  void sub_scalar_inplace(float*, float, std::size_t);
  void transpose(const float*, float*, std::size_t, std::size_t);
  float std_val(const float*, std::size_t);
}
