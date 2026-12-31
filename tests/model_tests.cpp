#include "nn/layers/dense_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/model_serialization.h"
#include "test_helpers.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

int test_empty_model_backward() {
  Model model;
  Tensor gradient({1, 1});
  Tensor result = model.backward(gradient);
  return check_shape(result.shape(), gradient.shape(), "Empty model backward preserves shape") ? 0
                                                                                               : 1;
}

int test_multilayer_forward_backward_and_shapes() {
  int failures = 0;

  Model model;
  model.add_layer(std::make_unique<DenseLayer>(3, 5, ActivationType::RELU));
  model.add_layer(std::make_unique<DenseLayer>(5, 2, ActivationType::LINEAR));

  failures += !check_shape(model.infer_output_shape({3}), {2}, "Model infer_output_shape");
  failures +=
      !check_throws<std::invalid_argument>([&]() { (void)model.infer_output_shape({4}); },
                                           "Model infer_output_shape rejects mismatched input");

  failures += !check_true(model.layers().size() == 2, "Model exposes all added layers");

  Tensor input(std::vector<float>{0.5f, -0.25f, 0.75f, -0.1f, 0.4f, 0.2f}, {2, 3});
  Tensor target(std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f}, {2, 2});

  Tensor prediction = model.forward(input);
  failures += !check_shape(prediction.shape(), {2, 2}, "Model forward output shape");

  MSELoss loss;
  Tensor grad_out = loss.backward(prediction, target);
  Tensor grad_in = model.backward(grad_out, true);
  failures += !check_shape(grad_in.shape(), input.shape(), "Model backward input gradient shape");

  Tensor skipped_grad_in = model.backward(grad_out, false);
  failures +=
      !check_true(skipped_grad_in.numel() == 0, "Model backward skips input gradient when false");

  return failures;
}

int test_model_save_and_load_roundtrip() {
  int failures = 0;

  Model original;
  original.add_layer(std::make_unique<DenseLayer>(4, 6, ActivationType::TANH));
  original.add_layer(std::make_unique<DenseLayer>(6, 3, ActivationType::SIGMOID));

  Tensor input(std::vector<float>{0.1f, -0.2f, 0.3f, -0.4f, 0.5f, 0.6f, -0.7f, 0.8f}, {2, 4});
  Tensor expected = original.forward(input);

  const std::string path = "nnw_model_tests_roundtrip.nnw";
  nnw::serialization::save(original, std::vector<size_t>{4}, path);

  std::vector<size_t> loaded_input_shape;
  std::unique_ptr<Model> loaded = nnw::serialization::load(path, loaded_input_shape);
  std::remove(path.c_str());

  failures += !check_shape(loaded_input_shape, {4}, "Loaded model input shape");
  Tensor actual = loaded->forward(input);
  failures += !check_shape(actual.shape(), expected.shape(), "Loaded model output shape");
  for (size_t i = 0; i < expected.numel(); ++i) {
    failures += !check_close(actual.data()[i], expected.data()[i], 1e-6f,
                             "Loaded model predictions match original");
  }

  return failures;
}

} // namespace

int main() {
  int failures = 0;
  failures += test_empty_model_backward();
  failures += test_multilayer_forward_backward_and_shapes();
  failures += test_model_save_and_load_roundtrip();
  return finish_tests(failures);
}
