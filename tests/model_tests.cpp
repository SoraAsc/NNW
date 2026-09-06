#include "nn/model.h"
#include "test_helpers.h"
int main() {
  Model model; Tensor gradient({1,1}); Tensor result=model.backward(gradient);
  return finish_tests(result.shape()==gradient.shape() ? 0 : 1);
}
