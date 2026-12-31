#pragma once

#include <cstddef>

namespace nnw::backend::cpu {
void sgd_update(float *, const float *, float, std::size_t);
void adamw_update(float *, const float *, float *, float *, std::size_t, float, float, float, float,
                  float, float, float, float, float);
} // namespace nnw::backend::cpu
