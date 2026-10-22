#include "nn/layers/max_pool2d_layer.h"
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
  std::cerr << "FAIL: MaxPool2D accepted an invalid operation\n";
  return 1;
}

int check_overlap_and_ties() {
  MaxPool2DLayer pool(2, 2, 1, 1);
  const Tensor input(std::vector<float>{-9, -8, -7, -6, -1, -5, -4, -3, -2}, {1, 1, 3, 3});
  const Tensor output = pool.forward(input);
  Tensor upstream(output.shape());
  upstream.fill(1.0f);
  const Tensor gradient = pool.backward(upstream);
  int failures = output.shape() != std::vector<size_t>{1, 1, 2, 2};
  for (size_t i = 0; i < output.numel(); ++i)
    failures += !check_close(output.data()[i], -1, 0, "Negative pooling maximum");
  for (size_t i = 0; i < input.numel(); ++i)
    failures +=
        !check_close(gradient.data()[i], i == 4 ? 4.0f : 0.0f, 0, "Overlapping pooling gradients");

  Tensor tied({1, 1, 3, 3});
  tied.fill(2.0f);
  pool.forward(tied);
  const Tensor tie_gradient = pool.backward(upstream);
  for (size_t i = 0; i < tied.numel(); ++i) {
    const bool first_in_window = i == 0 || i == 1 || i == 3 || i == 4;
    failures += !check_close(tie_gradient.data()[i], first_in_window ? 1.0f : 0.0f, 0,
                             "First maximum wins ties");
  }
  return failures;
}

int check_against_reference(size_t height, size_t width, size_t kh, size_t kw, size_t sh,
                            size_t sw) {
  Tensor input({2, 3, height, width});
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = 0.1f * (static_cast<int>((i * 7) % 23) - 15);
  MaxPool2DLayer pool(kh, kw, sh, sw);
  const Tensor output = pool.forward(input);
  Tensor upstream(output.shape());
  for (size_t i = 0; i < upstream.numel(); ++i)
    upstream.data()[i] = 0.2f * (static_cast<int>(i % 7) - 3);
  const Tensor gradient = pool.backward(upstream);
  Tensor expected_gradient(input.shape());
  const size_t oh = (height - kh) / sh + 1, ow = (width - kw) / sw + 1;
  int failures = output.shape() != std::vector<size_t>{2, 3, oh, ow};
  // Reference enumerates windows independently; it also checks winners, not just maximum values.
  for (size_t plane = 0; plane < 6; ++plane) {
    for (size_t y = 0; y < oh; ++y) {
      for (size_t x = 0; x < ow; ++x) {
        size_t winner = plane * height * width + y * sh * width + x * sw;
        for (size_t ky = 0; ky < kh; ++ky)
          for (size_t kx = 0; kx < kw; ++kx) {
            const size_t candidate = plane * height * width + (y * sh + ky) * width + x * sw + kx;
            if (input.data()[candidate] > input.data()[winner])
              winner = candidate;
          }
        const size_t offset = (plane * oh + y) * ow + x;
        failures += !check_close(output.data()[offset], input.data()[winner], 0,
                                 "Pooling reference output");
        expected_gradient.data()[winner] += upstream.data()[offset];
      }
    }
  }
  for (size_t i = 0; i < input.numel(); ++i)
    failures += !check_close(gradient.data()[i], expected_gradient.data()[i], 1e-6f,
                             "Pooling reference gradient");
  return failures;
}

int check_nonfinite_and_simd_ties() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float negative_infinity = -std::numeric_limits<float>::infinity();
  Tensor input({1, 1, 2, 10}); // Four SIMD windows plus a scalar tail.
  input.fill(negative_infinity);
  input.data()[2] = 3;
  input.data()[3] = 3;
  input.data()[4] = nan;
  input.data()[5] = nan;
  input.data()[16] = nan;
  input.data()[18] = nan;
  MaxPool2DLayer pool;
  const Tensor output = pool.forward(input);
  Tensor upstream(output.shape());
  upstream.fill(1);
  const Tensor gradient = pool.backward(upstream);
  int failures = output.data()[0] != negative_infinity;
  failures += !check_close(output.data()[1], 3, 0, "SIMD tie maximum");
  for (size_t i : {2u, 3u, 4u})
    failures += !std::isnan(output.data()[i]);
  for (size_t i = 0; i < input.numel(); ++i) {
    const bool selected = i == 0 || i == 2 || i == 4 || i == 16 || i == 18;
    failures += !check_close(gradient.data()[i], selected ? 1.0f : 0.0f, 0, "Nonfinite/tie winner");
  }
  return failures;
}

double objective(MaxPool2DLayer &pool, const Tensor &input, const Tensor &upstream) {
  const Tensor output = pool.forward(input);
  double value = 0;
  for (size_t i = 0; i < output.numel(); ++i)
    value += static_cast<double>(output.data()[i]) * upstream.data()[i];
  return value;
}

int check_numerical_gradient() {
  // Distinct values keep finite differences away from nondifferentiable ties.
  Tensor input({1, 1, 3, 4});
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = static_cast<float>((i * 7) % 13) * 0.3f;
  MaxPool2DLayer pool(2, 3, 1, 1);
  const Tensor output = pool.forward(input);
  Tensor upstream(output.shape());
  upstream.fill(0.25f);
  const Tensor analytical = pool.backward(upstream);
  int failures = 0;
  constexpr float epsilon = 1e-3f;
  for (size_t i = 0; i < input.numel(); ++i) {
    const float original = input.data()[i];
    input.data()[i] = original + epsilon;
    const double plus = objective(pool, input, upstream);
    input.data()[i] = original - epsilon;
    const double minus = objective(pool, input, upstream);
    input.data()[i] = original;
    failures +=
        !check_close(analytical.data()[i], static_cast<float>((plus - minus) / (2 * epsilon)),
                     2e-4f, "Pooling numerical gradient");
  }
  return failures;
}

int check_validation_and_state() {
  MaxPool2DLayer pool;
  MaxPool2DLayer square(3);
  int failures = expect_throw<std::logic_error>([&] { pool.backward(Tensor({1, 1, 1, 1})); });
  failures += square.infer_output_shape({2, 7, 8}) != std::vector<size_t>{2, 2, 2};
  failures += expect_throw<std::invalid_argument>([] { MaxPool2DLayer invalid(0, 2); });
  failures += expect_throw<std::invalid_argument>([] { MaxPool2DLayer invalid(2, 2, 1, 0); });
  failures += expect_throw<std::invalid_argument>([&] { pool.forward(Tensor({1, 4})); });
  failures += expect_throw<std::invalid_argument>([&] { pool.forward(Tensor({0, 1, 4, 4})); });
  failures += expect_throw<std::invalid_argument>([&] { pool.forward(Tensor({1, 1, 1, 4})); });
  pool.forward(Tensor({1, 1, 4, 4}));
  failures += expect_throw<std::invalid_argument>([&] { pool.backward(Tensor({1, 4})); });
  failures += pool.input_view().shape() != std::vector<size_t>{1, 1, 4, 4};
  failures += pool.output_view().shape() != std::vector<size_t>{1, 1, 2, 2};
  failures += !pool.get_parameters().empty() || !pool.parameter_names().empty();
  pool.reset_parameters();
  failures += pool.input_view().numel() != 0 || pool.output_view().numel() != 0;
  failures += expect_throw<std::logic_error>([&] { pool.backward(Tensor({1, 1, 2, 2})); });
  return failures;
}

} // namespace

int main() {
  int failures = check_overlap_and_ties();
  for (size_t width : {2u, 7u, 8u, 10u, 17u, 32u})
    failures += check_against_reference(5, width, 2, 2, 2, 2);
  failures += check_against_reference(5, 11, 2, 3, 1, 2);
  failures += check_against_reference(5, 11, 3, 2, 3, 4);
  failures += check_against_reference(5, 11, 1, 1, 1, 1);
  failures += check_nonfinite_and_simd_ties();
  failures += check_numerical_gradient();
  failures += check_validation_and_state();
  return finish_tests(failures);
}
