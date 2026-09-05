#include "nn/activation/activation.h"
#include "nn/activation/relu_activation.h"
#include "nn/activation/sigmoid_activation.h"
#include "nn/activation/tanh_activation.h"
#include "nn/activation/softmax_activation.h"
#include <stdexcept>

std::unique_ptr<Activation> create_activation(ActivationType t) {
  switch(t) {
    case ActivationType::RELU:
      return std::make_unique<ReLUActivation>();
    case ActivationType::SIGMOID:
      return std::make_unique<SigmoidActivation>();
    case ActivationType::TANH:
      return std::make_unique<TanhActivation>();
    case ActivationType::SOFTMAX:
      return std::make_unique<SoftmaxActivation>();
    case ActivationType::LINEAR:
      return nullptr;
    default:
      throw std::invalid_argument("Unknown activation type");
  }
}

ActivationType activation_type_from_code(int code) {
  if (code < static_cast<int>(ActivationType::LINEAR) ||
      code > static_cast<int>(ActivationType::SOFTMAX))
    throw std::invalid_argument("Unknown activation type");
  return static_cast<ActivationType>(code);
}
