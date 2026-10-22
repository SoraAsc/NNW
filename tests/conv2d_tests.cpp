#include "nn/conv2d.h"
#include "test_helpers.h"

#include <limits>
#include <stdexcept>

namespace {

template <typename Exception, typename Function> int expect_throw(Function function) {
  try {
    function();
  } catch (const Exception &) {
    return 0;
  }
  std::cerr << "FAIL: Conv2D accepted invalid input\n";
  return 1;
}

int check_known_example() {
  const Tensor input(std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3});
  const Tensor weights(std::vector<float>{1, 2, 3, 4}, {1, 1, 2, 2});
  const Tensor bias(std::vector<float>{0.5f}, {1});
  const Tensor output = nnw::conv2d(input, weights, bias);
  const float expected[] = {37.5f, 47.5f, 67.5f, 77.5f};
  int failures = output.shape() != std::vector<size_t>{1, 1, 2, 2};
  for (size_t i = 0; i < 4; ++i)
    failures += !check_close(output.data()[i], expected[i], 1e-5f, "Conv2D known output");
  return failures;
}

// Independent direct convolution checks the matrix implementation, including layout.
int check_against_direct_convolution(const nnw::Conv2DOptions &options, size_t height = 5,
                                     size_t width = 7, size_t kernel_height = 2,
                                     size_t kernel_width = 3) {
  Tensor input({2, 2, height, width});
  Tensor weights({3, 2, kernel_height, kernel_width});
  const Tensor bias(std::vector<float>{0.2f, -0.3f, 0.7f}, {3});
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.1f;
  for (size_t i = 0; i < weights.numel(); ++i)
    weights.data()[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.2f;

  const size_t output_height =
      (height + 2 * options.padding_height - kernel_height) / options.stride_height + 1;
  const size_t output_width =
      (width + 2 * options.padding_width - kernel_width) / options.stride_width + 1;
  const Tensor output = nnw::conv2d(input, weights, bias, options);
  int failures = output.shape() != std::vector<size_t>{2, 3, output_height, output_width};
  for (size_t image = 0; image < 2; ++image) {
    for (size_t filter = 0; filter < 3; ++filter) {
      for (size_t y = 0; y < output_height; ++y) {
        for (size_t x = 0; x < output_width; ++x) {
          float expected = bias.data()[filter];
          for (size_t channel = 0; channel < 2; ++channel) {
            for (size_t ky = 0; ky < kernel_height; ++ky) {
              for (size_t kx = 0; kx < kernel_width; ++kx) {
                const int input_y = static_cast<int>(y * options.stride_height + ky) -
                                    static_cast<int>(options.padding_height);
                const int input_x = static_cast<int>(x * options.stride_width + kx) -
                                    static_cast<int>(options.padding_width);
                if (input_y < 0 || input_y >= static_cast<int>(height) || input_x < 0 ||
                    input_x >= static_cast<int>(width))
                  continue;
                const size_t input_offset =
                    ((image * 2 + channel) * height + input_y) * width + input_x;
                const size_t weight_offset =
                    ((filter * 2 + channel) * kernel_height + ky) * kernel_width + kx;
                expected += input.data()[input_offset] * weights.data()[weight_offset];
              }
            }
          }
          const size_t offset = ((image * 3 + filter) * output_height + y) * output_width + x;
          failures += !check_close(output.data()[offset], expected, 1e-5f, "Conv2D reference");
        }
      }
    }
  }
  return failures;
}

int check_invalid_inputs() {
  const Tensor input({1, 1, 3, 3}), weights({1, 1, 2, 2}), bias({1});
  int failures = 0;
  failures +=
      expect_throw<std::invalid_argument>([&] { nnw::conv2d(Tensor({3, 3}), weights, bias); });
  failures +=
      expect_throw<std::invalid_argument>([&] { nnw::conv2d(input, Tensor({1, 2, 2, 2}), bias); });
  failures +=
      expect_throw<std::invalid_argument>([&] { nnw::conv2d(input, weights, Tensor({2})); });
  failures +=
      expect_throw<std::invalid_argument>([&] { nnw::conv2d(input, Tensor({1, 1, 4, 4}), bias); });
  failures += expect_throw<std::invalid_argument>(
      [&] { nnw::conv2d(Tensor({0, 1, 3, 3}), weights, bias); });
  failures +=
      expect_throw<std::invalid_argument>([&] { nnw::conv2d(input, Tensor({1, 1, 0, 2}), bias); });
  nnw::Conv2DOptions options;
  options.stride_height = 0;
  failures +=
      expect_throw<std::invalid_argument>([&] { nnw::conv2d(input, weights, bias, options); });
  options.stride_height = 1;
  options.padding_width = std::numeric_limits<size_t>::max();
  failures += expect_throw<std::length_error>([&] { nnw::conv2d(input, weights, bias, options); });
  return failures;
}

} // namespace

int main() {
  int failures = check_known_example();
  const Tensor empty_workspace({0, 35});
  if (empty_workspace.numel() != 0 || empty_workspace.shape() != std::vector<size_t>{0, 35}) {
    std::cerr << "FAIL: zero-sized Conv2D workspace\n";
    ++failures;
  }
  failures += check_against_direct_convolution({});
  failures += check_against_direct_convolution({2, 3, 1, 2});
  failures += check_against_direct_convolution({1, 1, 3, 4});
  // Includes the 1x1 shortcut, stride gaps, all-padding patches, and SIMD tails.
  failures += check_against_direct_convolution({}, 5, 7, 1, 1);
  failures += check_against_direct_convolution({2, 2, 0, 0}, 5, 7, 1, 1);
  failures += check_against_direct_convolution({1, 1, 1, 1}, 5, 7, 1, 1);
  for (size_t width : {1u, 2u, 7u, 17u}) {
    for (size_t stride : {1u, 2u, 4u}) {
      for (size_t padding : {0u, 1u, 4u}) {
        failures +=
            check_against_direct_convolution({stride, stride, padding, padding}, 3, width, 1, 1);
        if (width + 2 * padding >= 3)
          failures +=
              check_against_direct_convolution({stride, stride, padding, padding}, 3, width, 2, 3);
      }
    }
  }
  failures += check_invalid_inputs();
  return finish_tests(failures);
}
