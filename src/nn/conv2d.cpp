#include "nn/conv2d.h"
#include "nn/backend/tensor_backend.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace {

size_t output_extent(size_t input, size_t kernel, size_t padding, size_t stride) {
  if (stride == 0)
    throw std::invalid_argument("Conv2D stride must be positive");
  if (padding > (std::numeric_limits<size_t>::max() - input) / 2)
    throw std::length_error("Conv2D padded dimension overflows size_t");

  const size_t padded = input + 2 * padding;
  if (kernel > padded)
    throw std::invalid_argument("Conv2D kernel exceeds the padded input");
  return (padded - kernel) / stride + 1;
}

size_t divide_round_up(size_t value, size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

// Each column is one spatial patch; rows follow the flattened filter's order.
// Only one sample is expanded at a time to keep workspace independent of batch size.
void extract_patch_columns(const float *sample, float *columns, size_t channels, size_t height,
                           size_t width, size_t kernel_height, size_t kernel_width,
                           size_t output_height, size_t output_width,
                           const nnw::Conv2DOptions &options) {
  const size_t positions = output_height * output_width;
  const size_t input_end_y = options.padding_height + height;
  const size_t input_end_x = options.padding_width + width;
  for (size_t channel = 0; channel < channels; ++channel) {
    for (size_t kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
      for (size_t kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
        const size_t filter_offset = (channel * kernel_height + kernel_y) * kernel_width + kernel_x;
        float *row = columns + filter_offset * positions;

        // The valid horizontal interval is the same for every output row.
        const size_t left_padding =
            options.padding_width > kernel_x ? options.padding_width - kernel_x : 0;
        const size_t first =
            std::min(output_width, divide_round_up(left_padding, options.stride_width));
        // Valid positions satisfy: padding <= x * stride + kernel_x < input_end_x.
        // Ceil division converts the exclusive input boundary into an exclusive output boundary.
        const size_t end = kernel_x >= input_end_x
                               ? 0
                               : std::min(output_width, divide_round_up(input_end_x - kernel_x,
                                                                        options.stride_width));
        const size_t count = end > first ? end - first : 0;

        for (size_t y = 0; y < output_height; ++y) {
          const size_t padded_y = y * options.stride_height + kernel_y;
          float *destination = row + y * output_width;
          if (count == 0 || padded_y < options.padding_height || padded_y >= input_end_y) {
            std::fill_n(destination, output_width, 0.0f);
            continue;
          }

          const size_t input_y = padded_y - options.padding_height;
          const size_t input_x = first * options.stride_width + kernel_x - options.padding_width;
          const float *source = sample + (channel * height + input_y) * width + input_x;
          if (first != 0)
            std::fill_n(destination, first, 0.0f);
          if (end != output_width)
            std::fill(destination + end, destination + output_width, 0.0f);
          destination += first;

          if (options.stride_width == 1) {
            // Contiguous rows use the standard library's optimized bulk copy.
            std::copy_n(source, count, destination);
          } else {
            for (size_t x = 0; x < count; ++x)
              destination[x] = source[x * options.stride_width];
          }
        }
      }
    }
  }
}

} // namespace

Tensor nnw::conv2d(const Tensor &input, const Tensor &weights, const Tensor &bias,
                   const Conv2DOptions &options) {
  if (input.shape().size() != 4 || weights.shape().size() != 4 || bias.shape().size() != 1)
    throw std::invalid_argument("Conv2D expects rank-4 input/weights and rank-1 bias");
  for (size_t dimension : input.shape())
    if (dimension == 0)
      throw std::invalid_argument("Conv2D input dimensions must be positive");
  for (size_t dimension : weights.shape())
    if (dimension == 0)
      throw std::invalid_argument("Conv2D weight dimensions must be positive");

  const auto &shape = input.shape();
  const size_t batch = shape[0], channels = shape[1], height = shape[2], width = shape[3];
  const size_t filters = weights.shape()[0];
  const size_t kernel_height = weights.shape()[2], kernel_width = weights.shape()[3];
  if (weights.shape()[1] != channels || bias.shape()[0] != filters)
    throw std::invalid_argument("Conv2D input channels or bias size do not match weights");

  const size_t output_height =
      output_extent(height, kernel_height, options.padding_height, options.stride_height);
  const size_t output_width =
      output_extent(width, kernel_width, options.padding_width, options.stride_width);
  Tensor output({batch, filters, output_height, output_width});
  const size_t positions = output_height * output_width;
  const size_t filter_size = weights.numel() / filters;
  // A 1x1 filter at stride 1 already sees [channels, positions] in the input layout.
  const bool use_input_directly = kernel_height == 1 && kernel_width == 1 &&
                                  options.stride_height == 1 && options.stride_width == 1 &&
                                  options.padding_height == 0 && options.padding_width == 0;
  // Tensor supports zero-sized dimensions; this path allocates no patch elements.
  Tensor columns({use_input_directly ? 0 : filter_size, positions});

  for (size_t sample = 0; sample < batch; ++sample) {
    const float *sample_data = input.data() + sample * channels * height * width;
    float *result = output.data() + sample * filters * positions;
    const float *patches = sample_data;
    if (!use_input_directly) {
      extract_patch_columns(sample_data, columns.data(), channels, height, width, kernel_height,
                            kernel_width, output_height, output_width, options);
      patches = columns.data();
    }

    // [filters, filter_size] @ [filter_size, positions] -> [filters, positions].
    backend::cpu::matmul_with_row_bias(weights.data(), patches, bias.data(), result, filters,
                                       filter_size, positions);
  }
  return output;
}
