#include "nn/loss/mse_loss.h"
#include "nn/loss/binary_cross_entropy_loss.h"
#include "test_helpers.h"
#include <cmath>
int main() {
  int failures = 0;
  MSELoss mse;
  Tensor prediction(std::vector<float>{0,1}, {1,2});
  Tensor target(std::vector<float>{1,1}, {1,2});
  failures += !check_close(mse.forward(prediction,target), .5f, 1e-6f, "MSE value");
  BinaryCrossEntropyLoss bce;
  Tensor probabilities(std::vector<float>{.5f,.5f}, {1,2});
  Tensor labels(std::vector<float>{1,0}, {1,2});
  failures += !check_close(bce.forward(probabilities,labels), -std::log(.5f), 1e-6f, "BCE value");
  Tensor gradient = bce.backward(probabilities,labels);
  failures += !check_close(gradient.data()[0], -1, 1e-6f, "BCE positive gradient");
  failures += !check_close(gradient.data()[1], 1, 1e-6f, "BCE negative gradient");
  return finish_tests(failures);
}
