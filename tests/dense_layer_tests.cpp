#include "nn/layers/dense_layer.h"
#include "nn/loss/mse_loss.h"
#include "test_helpers.h"
int main() {
  int failures = 0;
  DenseLayer layer(2,2,ActivationType::LINEAR); MSELoss loss;
  Tensor input(std::vector<float>{.2f,-.4f,.7f,.3f},{2,2});
  Tensor target(std::vector<float>{.1f,.8f,-.2f,.4f},{2,2});
  Tensor prediction=layer.forward(input); Tensor analytical=loss.backward(prediction,target); layer.backward(analytical);
  constexpr float eps=1e-3f, tolerance=2e-2f;
  for (auto& [parameter,gradient] : layer.get_parameters()) for (size_t i=0;i<parameter->numel();++i) {
    float original=parameter->data()[i]; parameter->data()[i]=original+eps;
    float plus=loss.forward(layer.forward(input),target); parameter->data()[i]=original-eps;
    float minus=loss.forward(layer.forward(input),target); parameter->data()[i]=original;
    failures += !check_close(gradient->data()[i],(plus-minus)/(2*eps),tolerance,"Dense gradient");
  }
  return finish_tests(failures);
}
