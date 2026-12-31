#include "nnw/nnw.h"
#include "test_helpers.h"

#include <cmath>
#include <filesystem>
#include <stdexcept>

int main() {
  int failures = 0;

  auto model = nnw::sequential()
                   .input(2)
                   .dense(3, nnw::ActivationType::RELU)
                   .dense(1, nnw::ActivationType::SIGMOID)
                   .build();

  failures += !(model.input_dim() == 2);
  failures += !(model.output_dim() == 1);

  nnw::Tensor inputs({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
  nnw::Tensor targets({0, 1, 1, 0}, {4, 1});

  bool fit_before_compile_threw = false;
  try {
    model.fit(inputs, targets);
  } catch (const std::logic_error &) {
    fit_before_compile_threw = true;
  }
  failures += !fit_before_compile_threw;

  model.compile(nnw::OptimizerType::SGD, nnw::LossType::BINARY_CROSS_ENTROPY, 0.05f,
                nnw::FitOptions{10, 2, false});
  const float loss = model.fit(inputs, targets);
  failures += !(std::isfinite(loss) && loss >= 0.0f);

  const nnw::Tensor output = model.predict(inputs);
  failures += !(output.shape() == std::vector<size_t>({4, 1}));
  for (size_t i = 0; i < output.numel(); ++i)
    failures +=
        !(std::isfinite(output.data()[i]) && output.data()[i] >= 0.0f && output.data()[i] <= 1.0f);

  const nnw::ModelInfo info = model.inspect();
  failures += !(info.layers.size() == 2 && info.total_parameters > 0);

  const std::filesystem::path checkpoint =
      std::filesystem::temp_directory_path() / "nnw_cpp_api_model_test.nnw";
  try {
    const nnw::Tensor before_save = model.predict(inputs);
    model.save(checkpoint.string());
    nnw::Model restored = nnw::Model::load(checkpoint.string());
    const nnw::Tensor after_load = restored.predict(inputs);
    failures += !(after_load.shape() == before_save.shape());
    for (size_t i = 0; i < before_save.numel(); ++i)
      failures += !(std::abs(before_save.data()[i] - after_load.data()[i]) < 1e-6f);
  } catch (...) {
    ++failures;
  }
  std::error_code remove_error;
  std::filesystem::remove(checkpoint, remove_error);

  bool bad_shape_threw = false;
  try {
    model.predict(nnw::Tensor({1.0f, 2.0f}, {1, 1}));
  } catch (const std::invalid_argument &) {
    bad_shape_threw = true;
  }
  failures += !bad_shape_threw;

  nnw::Model advanced(2);
  advanced.add_dense(2, nnw::ActivationType::LINEAR).add_dense(1, nnw::ActivationType::LINEAR);
  failures += !(advanced.output_dim() == 1);

  bool invalid_input_threw = false;
  try {
    nnw::sequential().build();
  } catch (const std::logic_error &) {
    invalid_input_threw = true;
  }
  failures += !invalid_input_threw;

  nnw::Model moved = nnw::sequential().input(1).dense(1).build();
  nnw::Model moved_again(std::move(moved));
  failures += !(moved_again.output_dim() == 1);

  return finish_tests(failures);
}
