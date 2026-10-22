#pragma once

#include <cstddef>

namespace nnw::backend::cpu {

// Processes contiguous channel planes. Each winner is an offset in the full input buffer.
void max_pool2d(const float *input, float *output, size_t *winners, size_t planes, size_t height,
                size_t width, size_t kernel_height, size_t kernel_width, size_t stride_height,
                size_t stride_width);

} // namespace nnw::backend::cpu
