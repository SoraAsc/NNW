#include "nn/tensor.h"
#include "test_helpers.h"
#include <stdexcept>
#include <vector>
int main() {
  int failures = 0;

  Tensor a({2, 2});
  a.data()[0] = 1;
  a.data()[1] = 2;
  a.data()[2] = 3;
  a.data()[3] = 4;
  Tensor b({2, 2});
  b.fill(2);
  Tensor sum = Tensor::add(a, b);

  failures += !check_close(sum.data()[0], 3, 1e-6f, "Tensor add");
  failures += !check_close(sum.data()[3], 6, 1e-6f, "Tensor add last element");

  Tensor product = Tensor::matmul(a, b);
  failures += !check_close(product.data()[0], 6, 1e-6f, "Tensor matmul");
  failures += !check_close(product.data()[3], 14, 1e-6f, "Tensor matmul last element");

  Tensor reshaped = a.reshape({4});
  failures += !(reshaped.shape() == std::vector<size_t>({4}));
  failures += !(a.shape() == std::vector<size_t>({2, 2}));

  bool threw = false;
  try {
    (void)a.reshape({3});
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  failures += !threw;

  TensorView row_view = a.row_view(1);
  failures += !(row_view.shape() == std::vector<size_t>({2}));
  failures += !check_close(row_view[0], 3.0f, 1e-6f, "Tensor row_view");

  TensorView nested_view = a.view({2, 2}).subview(2, {2});
  failures += !check_close(nested_view[0], 3.0f, 1e-6f, "TensorView subview");

  TensorView reshaped_view = a.view({4}).reshape({2, 2});
  failures += !(reshaped_view.shape() == std::vector<size_t>({2, 2}));
  failures += !check_close(reshaped_view.row_view(1)[0], 3.0f, 1e-6f, "TensorView reshape row");
  failures +=
      !check_close(a.view({2, 2}).at({1, 0}), 3.0f, 1e-6f, "TensorView multidimensional access");

  threw = false;
  try {
    (void)a.view({2, 2}).at({2, 0});
  } catch (const std::out_of_range &) {
    threw = true;
  }
  failures += !threw;

  TensorView mutable_view = a.view(1, {3});
  mutable_view[0] = 20.0f;

  failures += !check_close(a.data()[1], 20.0f, 1e-6f, "TensorView writes to source");

  const Tensor &const_a = a;
  const TensorView read_view = const_a.view({2, 2});

  failures += !check_close(read_view[2], 3.0f, 1e-6f, "TensorView reads source");
  threw = false;
  try {
    (void)a.view(3, {2});
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  failures += !threw;

  Tensor p = Tensor::softmax(Tensor(std::vector<float>{1, 2, 3, 2, 1, 0}, {2, 3}));

  for (size_t row = 0; row < 2; ++row) {
    float row_sum = 0.0f;
    for (size_t col = 0; col < 3; ++col) row_sum += p.data()[row * 3 + col];
    failures += !check_close(row_sum, 1, 1e-6f, "Softmax row sum");
  }

  // Verify matmul across all SIMD tile/tail combinations (4-row blocks, 16/8-col vectors, tails).
  const size_t ms[] = {1, 3, 4, 7};
  const size_t ks[] = {1, 5, 9};
  const size_t ns[] = {1, 7, 8, 15, 16, 17, 33};
  for (size_t m : ms) {
    for (size_t k : ks) {
      for (size_t n : ns) {
        std::vector<float> lhs_data(m * k);
        std::vector<float> rhs_data(k * n);
        for (size_t i = 0; i < lhs_data.size(); ++i)
          lhs_data[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
        for (size_t i = 0; i < rhs_data.size(); ++i)
          rhs_data[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f;

        Tensor out = Tensor::matmul(Tensor(lhs_data, {m, k}), Tensor(rhs_data, {k, n}));
        for (size_t r = 0; r < m; ++r) {
          for (size_t c = 0; c < n; ++c) {
            float ref = 0.0f;
            for (size_t p_idx = 0; p_idx < k; ++p_idx)
              ref += lhs_data[r * k + p_idx] * rhs_data[p_idx * n + c];
            failures += !check_close(out.data()[r * n + c], ref, 1e-4f, "Matmul matches reference");
          }
        }
      }
    }
  }

  // Verify SIMD log accuracy across several orders of magnitude + epsilon clamping.
  std::vector<float> log_in = {0.0f, 1e-6f, 0.01f, 0.25f, 0.5f, 1.0f, 2.7182818f, 10.0f, 1000.0f};
  Tensor log_out = Tensor::log(Tensor(log_in, {1, log_in.size()}));
  for (size_t i = 0; i < log_in.size(); ++i) {
    const float ref = std::log(std::max(log_in[i], 1e-8f));
    failures += !check_close(log_out.data()[i], ref, 1e-5f, "Tensor::log SIMD accuracy");
  }

  // Verify SIMD 4x4 transpose + tail paths on non-multiple-of-4 dimensions.
  for (size_t rows : {1, 3, 4, 7, 19}) {
    for (size_t cols : {1, 3, 4, 7, 19}) {
      std::vector<float> src(rows * cols);
      for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i);
      Tensor t = Tensor::transpose(Tensor(src, {rows, cols}));
      for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
          failures += !check_close(t.data()[c * rows + r], src[r * cols + c], 0.0f,
                                   "Tensor::transpose matches reference");
        }
      }
    }
  }

  return finish_tests(failures);
}
