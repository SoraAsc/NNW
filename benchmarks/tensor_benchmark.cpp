#include "nn/tensor.h"

#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>

using BenchmarkOperation = std::function<Tensor(const Tensor&, const Tensor&)>;

static double benchmark(const Tensor& a, const Tensor& b, int iterations,
                        const BenchmarkOperation& operation, float& checksum) {
  volatile float measured_checksum = 0.0f;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    Tensor result = operation(a, b);
    measured_checksum += result.data()[i % result.numel()];
  }
  const auto end = std::chrono::steady_clock::now();
  checksum = measured_checksum;
  return std::chrono::duration<double, std::milli>(end - start).count();
}

static void print_elementwise(const char* name, const Tensor& a, const Tensor& b,
                              int iterations, const BenchmarkOperation& operation) {
  float checksum = 0.0f;
  const double elapsed_ms = benchmark(a, b, iterations, operation, checksum);
  const double operations = static_cast<double>(a.numel()) * iterations;
  const double gops = operations / (elapsed_ms * 1.0e6);
  std::cout << "backend=cpu operation=" << name << " elements=" << a.numel()
            << " iterations=" << iterations << " time_ms=" << elapsed_ms
            << " gops=" << gops << " checksum=" << checksum << '\n';
}

static void print_reduction(const char* name, const Tensor& a, int iterations,
                            const std::function<float(const Tensor&)>& operation) {
  volatile float checksum = 0.0f;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) checksum += operation(a);
  const auto end = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
  const double operations = static_cast<double>(a.numel()) * iterations;
  const double gops = operations / (elapsed_ms * 1.0e6);
  std::cout << "backend=cpu operation=" << name << " elements=" << a.numel()
            << " iterations=" << iterations << " time_ms=" << elapsed_ms
            << " gops=" << gops << " checksum=" << checksum << '\n';
}

static void print_matmul(size_t size, int iterations) {
  Tensor a({size, size});
  Tensor b({size, size});
  a.fill(0.25f);
  b.fill(0.5f);
  float checksum = 0.0f;
  const double elapsed_ms = benchmark(
      a, b, iterations, [](const Tensor& left, const Tensor& right) {
        return Tensor::matmul(left, right);
      }, checksum);
  const double operations = 2.0 * size * size * size * iterations;
  const double gflops = operations / (elapsed_ms * 1.0e6);
  std::cout << "backend=cpu operation=matmul size=" << size
            << " iterations=" << iterations << " time_ms=" << elapsed_ms
            << " gflops=" << gflops << " checksum=" << checksum << '\n';
}

static void print_view_comparison(const Tensor& tensor, int iterations) {
  volatile float copied_checksum = 0.0f;
  auto copy_start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i)
    copied_checksum += tensor.get_row(static_cast<size_t>(i) % tensor.shape()[0]).data()[0];
  auto copy_end = std::chrono::steady_clock::now();

  volatile float view_checksum = 0.0f;
  auto view_start = std::chrono::steady_clock::now();
  const Tensor& const_tensor = tensor;
  for (int i = 0; i < iterations; ++i) {
    const TensorView view = const_tensor.row_view(static_cast<size_t>(i) % tensor.shape()[0]);
    view_checksum += view[0];
  }
  auto view_end = std::chrono::steady_clock::now();

  const double copy_ms = std::chrono::duration<double, std::milli>(copy_end - copy_start).count();
  const double view_ms = std::chrono::duration<double, std::milli>(view_end - view_start).count();
  std::cout << "backend=cpu operation=row_access_copy_vs_view rows=" << tensor.shape()[0]
            << " columns=" << tensor.shape()[1] << " iterations=" << iterations
            << " copy_ms=" << copy_ms << " view_ms=" << view_ms
            << " copy_checksum=" << copied_checksum << " view_checksum=" << view_checksum << '\n';
}

int main(int argc, char** argv) {
  int iterations = 100;
  if (argc > 2) {
    std::cerr << "Usage: nn_tensor_benchmark [iterations]\n";
    return 1;
  }
  if (argc == 2) {
    char* end = nullptr;
    const long parsed = std::strtol(argv[1], &end, 10);
    if (*argv[1] == '\0' || *end != '\0' || parsed <= 0 || parsed > 10000000L) {
      std::cerr << "Iterations must be an integer between 1 and 10000000\n";
      return 1;
    }
    iterations = static_cast<int>(parsed);
  }

  std::cout << "NNW tensor benchmark (" << iterations << " iterations, SIMD=";
#if defined(NNW_ENABLE_SIMD) && defined(__SSE2__)
  std::cout << "ON";
#else
  std::cout << "OFF";
#endif
  std::cout << ")\n";

  Tensor a({256, 256});
  Tensor b({256, 256});
  a.fill(0.25f);
  b.fill(0.5f);
  print_elementwise("add", a, b, iterations,
                   [](const Tensor& left, const Tensor& right) {
                     return Tensor::add(left, right);
                   });
  print_elementwise("sub", a, b, iterations,
                   [](const Tensor& left, const Tensor& right) {
                     return Tensor::sub(left, right);
                   });
  print_elementwise("mul", a, b, iterations,
                   [](const Tensor& left, const Tensor& right) {
                     return Tensor::mul(left, right);
                   });
  print_elementwise("mul_scalar", a, b, iterations,
                   [](const Tensor& left, const Tensor&) {
                     return Tensor::mul_scalar(left, 0.75f);
                   });
  print_elementwise("square", a, b, iterations,
                   [](const Tensor& left, const Tensor&) {
                     return Tensor::square(left);
                   });
  print_elementwise("softmax", a, b, iterations,
                   [](const Tensor& left, const Tensor&) {
                     return Tensor::softmax(left);
                   });
  print_elementwise("transpose", a, b, iterations,
                   [](const Tensor& left, const Tensor&) {
                     return Tensor::transpose(left);
                   });
  print_elementwise("exp", a, b, iterations,
                   [](const Tensor& left, const Tensor&) {
                     return Tensor::exp(left);
                   });
  print_elementwise("log", b, a, iterations,
                   [](const Tensor& left, const Tensor&) {
                     return Tensor::log(left);
                   });
  print_elementwise("clamp", a, b, iterations,
                   [](const Tensor& left, const Tensor&) {
                     return Tensor::clamp(left, -0.1f, 0.1f);
                   });
  print_elementwise("minimum", a, b, iterations,
                   [](const Tensor& left, const Tensor& right) {
                     return Tensor::minimum(left, right);
                   });
  print_elementwise("maximum", a, b, iterations,
                   [](const Tensor& left, const Tensor& right) {
                     return Tensor::maximum(left, right);
                   });
  print_elementwise("add_rowwise", a, Tensor(std::vector<float>(256, 0.5f), {256}),
                   iterations, [](const Tensor& matrix, const Tensor& row) {
                     return Tensor::add_rowwise(matrix, row);
                   });
  print_elementwise("reduce_sum_rows", a, b, iterations,
                   [](const Tensor& matrix, const Tensor&) {
                     return Tensor::reduce_sum_rows(matrix);
                   });
  print_elementwise("sum_last_dim", a, b, iterations,
                   [](const Tensor& matrix, const Tensor&) {
                     return Tensor::sum_last_dim(matrix);
                   });
  print_reduction("sum", a, iterations,
                  [](const Tensor& input) { return Tensor::sum(input); });
  print_reduction("mean", a, iterations,
                  [](const Tensor& input) { return Tensor::mean(input); });

  for (size_t size : {32u, 64u, 128u}) {
    print_matmul(size, iterations);
  }
  print_view_comparison(a, iterations * 100);
  return 0;
}
