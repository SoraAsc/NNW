#include "nn/tensor.h"
#include "test_helpers.h"
#include <stdexcept>
#include <vector>
int main() {
  int failures = 0;
  Tensor a({2, 2}); a.data()[0]=1; a.data()[1]=2; a.data()[2]=3; a.data()[3]=4;
  Tensor b({2, 2}); b.fill(2);
  Tensor sum = Tensor::add(a, b);
  failures += !check_close(sum.data()[0], 3, 1e-6f, "Tensor add");
  failures += !check_close(sum.data()[3], 6, 1e-6f, "Tensor add last element");
  Tensor product = Tensor::matmul(a, b);
  failures += !check_close(product.data()[0], 6, 1e-6f, "Tensor matmul");
  failures += !check_close(product.data()[3], 14, 1e-6f, "Tensor matmul last element");
  failures += !(a.reshape({4}).shape() == std::vector<size_t>({4}));
  bool threw = false; try { (void)a.reshape({3}); } catch (const std::invalid_argument&) { threw = true; }
  failures += !threw;
  Tensor p = Tensor::softmax(Tensor(std::vector<float>{1,2,3,2,1,0}, {2,3}));
  for (size_t row=0; row<2; ++row) failures += !check_close(Tensor::sum(p.get_row(row)), 1, 1e-6f, "Softmax row sum");
  return finish_tests(failures);
}
