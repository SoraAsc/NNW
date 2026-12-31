#pragma once
#include <cstddef>

namespace nnw::backend::cpu {
void relu_forward(float *, std::size_t);
void relu_backward(float *, const float *, std::size_t);
void sigmoid_forward(float *, std::size_t);
void sigmoid_backward(float *, const float *, std::size_t);
void tanh_forward(float *, std::size_t);
void tanh_backward(float *, const float *, std::size_t);
void softmax_backward(float *, const float *, std::size_t, std::size_t);
} // namespace nnw::backend::cpu
