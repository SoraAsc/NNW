#include "nn/loss/mse_loss.h"
#include "nnw/nnw.h"
#include "test_helpers.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>

namespace {

struct TemporaryDirectory {
  std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("nnw-cnn-model-" +
       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  TemporaryDirectory() { std::filesystem::create_directories(path); }
  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

template <typename Function> int expect_failure(Function function) {
  try {
    function();
  } catch (const std::exception &) {
    return 0;
  }
  std::cerr << "FAIL: invalid CNN model was accepted\n";
  return 1;
}

void initialize(nnw::Model &model) {
  for (const auto &layer : model.native().layers())
    for (const auto &[parameter, gradient] : layer->get_parameters())
      for (size_t i = 0; i < parameter->numel(); ++i)
        parameter->data()[i] = 0.03f * (static_cast<int>(i % 9) - 4);
}

std::vector<char> read_bytes(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const std::filesystem::path &path, const std::vector<char> &bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), bytes.size());
}

int check_round_trip(const std::filesystem::path &path, bool dense_output, bool pooling = false) {
  auto builder = nnw::sequential().input({1, 4, 5}).conv2d(3, 2, 3, nnw::Conv2DOptions{2, 2, 1, 1},
                                                           nnw::Activation::TANH);
  if (pooling)
    builder.max_pool2d(2, 2, 1, 1);
  builder.conv2d(2, 1, 1);
  if (dense_output)
    builder.flatten().dense(3, nnw::Activation::SIGMOID);
  auto model = builder.build();
  initialize(model);
  Tensor input({2, 1, 4, 5});
  for (size_t i = 0; i < input.numel(); ++i)
    input.data()[i] = 0.1f * (static_cast<int>(i % 13) - 6);
  const Tensor before = model.predict(input);
  model.save(path.string());
  auto restored = nnw::Model::load(path.string());
  const Tensor after = restored.predict(input);
  int failures = restored.input_shape() != model.input_shape() ||
                 restored.output_shape() != model.output_shape() || restored.input_dim() != 20 ||
                 restored.output_dim() != model.output_dim() || before.shape() != after.shape();
  for (size_t i = 0; i < before.numel(); ++i)
    failures += !check_close(after.data()[i], before.data()[i], 1e-7f, "CNN prediction after load");
  const auto *conv = dynamic_cast<const Conv2DLayer *>(restored.native().layers()[0].get());
  if (!conv || conv->kernel_height() != 2 || conv->kernel_width() != 3 ||
      conv->options().stride_height != 2 || conv->options().padding_width != 1 ||
      conv->activation_kind() != ActivationType::TANH)
    ++failures;
  const auto bytes = read_bytes(path);
  failures += std::memcmp(bytes.data(), "NNWMOD2", 7) != 0;

  // Loading reconstructs the architecture, which can be compiled and trained again.
  Tensor target(before.shape());
  MSELoss loss;
  const float loss_before = loss.forward(after, target);
  restored.compile(nnw::AdamW{0.01f}, nnw::MSE{}, nnw::FitOptions{30, 2, false});
  restored.fit(input, target);
  const float loss_after = loss.forward(restored.predict(input), target);
  if (!std::isfinite(loss_after) || loss_after >= loss_before)
    ++failures;
  return failures;
}

template <typename Value> void write_value(std::ofstream &out, Value value) {
  out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

int check_legacy_file(const std::filesystem::path &path) {
  // Handwritten version-1 fixture, independent of the current writer.
  {
    std::ofstream out(path, std::ios::binary);
    out.write("NNWMOD1", 8);
    write_value<uint64_t>(out, 2); // input features
    write_value<uint64_t>(out, 1); // layers
    write_value<uint64_t>(out, 1); // output units
    write_value<int32_t>(out, 0);  // linear activation
    write_value<uint64_t>(out, 3); // weights + bias
    for (float value : {0.2f, -0.4f, 0.3f})
      write_value<float>(out, value);
  }
  auto model = nnw::Model::load(path.string());
  const Tensor input(std::vector<float>{1, 2}, {1, 2});
  int failures =
      !check_close(model.predict(input).data()[0], -0.3f, 1e-6f, "Legacy dense checkpoint");
  model.save(path.string());
  const auto bytes = read_bytes(path);
  failures += std::memcmp(bytes.data(), "NNWMOD1", 7) != 0;
  size_t input_dim = 0;
  auto native = nnw::serialization::load(path.string(), input_dim);
  failures += input_dim != 2 || native->layers().size() != 1;
  return failures;
}

template <typename Value>
int check_corruption(const std::filesystem::path &path, const std::vector<char> &original,
                     size_t offset, Value value) {
  auto bytes = original;
  std::memcpy(bytes.data() + offset, &value, sizeof(value));
  write_bytes(path, bytes);
  return expect_failure([&] { nnw::Model::load(path.string()); });
}

int check_invalid_files(const std::filesystem::path &path) {
  auto model = nnw::sequential().input({1, 3, 4}).conv2d(2, 2, 2).flatten().dense(1).build();
  model.save(path.string());
  const auto bytes = read_bytes(path);
  // Header: magic, rank, 3 input dimensions, layer count; then the first layer kind.
  constexpr size_t first_layer = 8 + 8 + 3 * 8 + 8;
  const size_t count_offset = bytes.size() - model.inspect().total_parameters * sizeof(float) - 8;
  int failures = check_corruption<uint64_t>(path, bytes, 8, 0);
  failures += check_corruption<uint64_t>(path, bytes, 8, 17);
  failures += check_corruption<uint32_t>(path, bytes, first_layer, 999);
  failures += check_corruption<uint64_t>(path, bytes, first_layer + 4, 0); // filter count
  failures += check_corruption<uint64_t>(path, bytes, first_layer + 4,
                                         std::numeric_limits<uint64_t>::max());
  failures += check_corruption<uint64_t>(path, bytes, first_layer + 4 + 3 * 8, 0); // stride
  failures += check_corruption<int32_t>(path, bytes, first_layer + 4 + 7 * 8, 4);  // softmax
  failures += check_corruption<uint64_t>(path, bytes, count_offset, 0);
  auto truncated = bytes;
  truncated.pop_back();
  write_bytes(path, truncated);
  failures += expect_failure([&] { nnw::Model::load(path.string()); });
  auto trailing = bytes;
  trailing.push_back(0);
  write_bytes(path, trailing);
  failures += expect_failure([&] { nnw::Model::load(path.string()); });
  write_bytes(path, bytes);
  // Older, dense-only entry points fail cleanly instead of assuming a DenseLayer.
  size_t input_dim = 0;
  failures += expect_failure([&] { nnw::serialization::load(path.string(), input_dim); });
  return failures;
}

int check_shape_validation() {
  int failures = expect_failure([] { nnw::sequential().input({1, 3, 4}).dense(2).build(); });
  failures += expect_failure([] { nnw::sequential().input(12).conv2d(2, 2, 2).build(); });
  failures += expect_failure([] { nnw::sequential().input({1, 3, 4}).conv2d(2, 5, 5).build(); });
  auto model = nnw::sequential().input({1, 3, 4}).conv2d(2, 2, 2).flatten().dense(1).build();
  failures += model.output_shape() != std::vector<size_t>{1};
  failures += expect_failure([&] { model.predict(Tensor({2, 12})); });
  failures += expect_failure([&] { model.predict(Tensor({2, 1, 4, 3})); });
  model.compile(nnw::SGD{0.01f}, nnw::MSE{});
  failures += expect_failure([&] { model.add_dense(2); });
  failures += expect_failure([&] { model.fit(Tensor({2, 1, 3, 4}), Tensor({2, 1, 1})); });
  return failures;
}

} // namespace

int main() {
  TemporaryDirectory directory;
  int failures = check_round_trip(directory.path / "cnn.nnw", true);
  failures += check_round_trip(directory.path / "conv.nnw", false);
  failures += check_round_trip(directory.path / "pooled-cnn.nnw", true, true);
  failures += check_legacy_file(directory.path / "legacy.nnw");
  auto pool_only = nnw::sequential().input({1, 3, 4}).max_pool2d().build();
  const auto pool_path = directory.path / "pool-only.nnw";
  pool_only.save(pool_path.string());
  auto restored_pool = nnw::Model::load(pool_path.string());
  failures += restored_pool.output_shape() != std::vector<size_t>{1, 1, 2};
  failures += restored_pool.inspect().total_parameters != 0;
  const auto pool_bytes = read_bytes(pool_path);
  constexpr size_t first_pool = 8 + 8 + 3 * 8 + 8;
  failures += check_corruption<uint64_t>(pool_path, pool_bytes, first_pool + 4, 100);
  failures += check_corruption<uint64_t>(pool_path, pool_bytes, first_pool + 4 + 2 * 8, 0);
  failures += check_invalid_files(directory.path / "invalid.nnw");
  failures += check_shape_validation();
  return finish_tests(failures);
}
