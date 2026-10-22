#include "nn/backend/pooling_backend.h"
#include "simd_utils.h"

#include <cmath>

namespace nnw::backend::cpu {
namespace {

#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
// Strict comparison keeps the first winner on ties. The first NaN also wins, matching the scalar
// path.
void select_max(__m128 candidate, float position, __m128 &maximum, __m128 &winner) {
  const __m128 first_nan =
      _mm_andnot_ps(_mm_cmpunord_ps(maximum, maximum), _mm_cmpunord_ps(candidate, candidate));
  const __m128 replace = _mm_or_ps(_mm_cmpgt_ps(candidate, maximum), first_nan);
  maximum = _mm_or_ps(_mm_and_ps(replace, candidate), _mm_andnot_ps(replace, maximum));
  winner = _mm_or_ps(_mm_and_ps(replace, _mm_set1_ps(position)), _mm_andnot_ps(replace, winner));
}

// Evaluate four independent 2x2 windows using eight adjacent values from each input row.
void max_pool2x2_block(const float *top, size_t width, size_t input_offset, float *output,
                       size_t *winners) {
  const __m128 top_left = _mm_loadu_ps(top), top_right = _mm_loadu_ps(top + 4);
  const __m128 bottom_left = _mm_loadu_ps(top + width);
  const __m128 bottom_right = _mm_loadu_ps(top + width + 4);
  __m128 maximum = _mm_shuffle_ps(top_left, top_right, _MM_SHUFFLE(2, 0, 2, 0));
  __m128 winner = _mm_setzero_ps();
  select_max(_mm_shuffle_ps(top_left, top_right, _MM_SHUFFLE(3, 1, 3, 1)), 1, maximum, winner);
  select_max(_mm_shuffle_ps(bottom_left, bottom_right, _MM_SHUFFLE(2, 0, 2, 0)), 2, maximum,
             winner);
  select_max(_mm_shuffle_ps(bottom_left, bottom_right, _MM_SHUFFLE(3, 1, 3, 1)), 3, maximum,
             winner);
  _mm_storeu_ps(output, maximum);
  float positions[4];
  _mm_storeu_ps(positions, winner);
  for (size_t lane = 0; lane < 4; ++lane) {
    const size_t position = static_cast<size_t>(positions[lane]);
    winners[lane] = input_offset + 2 * lane + (position / 2) * width + position % 2;
  }
}
#endif

} // namespace

void max_pool2d(const float *input, float *output, size_t *winners, size_t planes, size_t height,
                size_t width, size_t kernel_height, size_t kernel_width, size_t stride_height,
                size_t stride_width) {
  const size_t output_height = (height - kernel_height) / stride_height + 1;
  const size_t output_width = (width - kernel_width) / stride_width + 1;
  for (size_t plane = 0; plane < planes; ++plane) {
    const size_t plane_offset = plane * height * width;
    for (size_t y = 0; y < output_height; ++y) {
      const size_t row_offset = (plane * output_height + y) * output_width;
      const size_t input_row = plane_offset + y * stride_height * width;
      size_t x = 0;
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
      if (kernel_height == 2 && kernel_width == 2 && stride_height == 2 && stride_width == 2) {
        for (; x + 4 <= output_width; x += 4) {
          const size_t offset = input_row + 2 * x;
          max_pool2x2_block(input + offset, width, offset, output + row_offset + x,
                            winners + row_offset + x);
        }
      }
#endif
      for (; x < output_width; ++x) {
        const size_t window = input_row + x * stride_width;
        size_t winner = window;
        float maximum = input[window];
        for (size_t ky = 0; ky < kernel_height; ++ky) {
          for (size_t kx = 0; kx < kernel_width; ++kx) {
            const size_t offset = window + ky * width + kx;
            const float candidate = input[offset];
            if (candidate > maximum || (std::isnan(candidate) && !std::isnan(maximum))) {
              maximum = candidate;
              winner = offset;
            }
          }
        }
        output[row_offset + x] = maximum;
        winners[row_offset + x] = winner;
      }
    }
  }
}

} // namespace nnw::backend::cpu
