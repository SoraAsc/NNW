#include "nn/tensor.h"
#include "test_helpers.h"
#include <stdexcept>
#include <vector>
int main() {
  int failures = 0;

  Tensor a({2, 2});
  a.data()[0]=1;
  a.data()[1]=2;
  a.data()[2]=3;
  a.data()[3]=4;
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
  } catch (const std::invalid_argument&) { 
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
  failures += !check_close(reshaped_view.row_view(1)[0], 3.0f, 1e-6f,
                           "TensorView reshape row");
  failures += !check_close(a.view({2, 2}).at({1, 0}), 3.0f, 1e-6f,
                           "TensorView multidimensional access");

  threw = false;
  try { 
    (void)a.view({2, 2}).at({2, 0}); 
  } catch (const std::out_of_range&) { 
    threw = true; 
  }
  failures += !threw;

  TensorView mutable_view = a.view(1, {3});
  mutable_view[0] = 20.0f;

  failures += !check_close(a.data()[1], 20.0f, 1e-6f, "TensorView writes to source");

  const Tensor& const_a = a;
  const TensorView read_view = const_a.view({2, 2});

  failures += !check_close(read_view[2], 3.0f, 1e-6f, "TensorView reads source");
  threw = false;
  try { 
    (void)a.view(3, {2}); 
  } catch (const std::invalid_argument&) { 
    threw = true; 
  }
  failures += !threw;

  Tensor p = Tensor::softmax(Tensor(std::vector<float>{1,2,3,2,1,0}, {2,3}));
  
  for (size_t row=0; row<2; ++row) {
    float row_sum = 0.0f;
    for (size_t col=0; col<3; ++col) row_sum += p.data()[row * 3 + col];
    failures += !check_close(row_sum, 1, 1e-6f, "Softmax row sum");
  }
  return finish_tests(failures);
}
