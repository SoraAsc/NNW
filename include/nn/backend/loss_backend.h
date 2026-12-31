#pragma once
#include <cstddef>

namespace nnw::backend::cpu {
float binary_cross_entropy(const float *, const float *, std::size_t, float);
void binary_cross_entropy_backward(const float *, const float *, float *, std::size_t, float);
} // namespace nnw::backend::cpu
