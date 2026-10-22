#include "nn/model_serialization.h"

#include "nn/layers/dense_layer.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nnw::serialization {

namespace {

constexpr uint64_t max_layers = 10'000;
constexpr char magic[8] = {'N', 'N', 'W', 'M', 'O', 'D', '1', '\0'};

} // namespace

void save(const Model &model, size_t input_dim, const std::string &path) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    throw std::runtime_error("Could not open model file for writing");

  const uint64_t input = input_dim, layers = model.layers().size();

  out.write(magic, sizeof(magic));
  out.write(reinterpret_cast<const char *>(&input), sizeof(input));
  out.write(reinterpret_cast<const char *>(&layers), sizeof(layers));

  std::vector<float> values;

  for (const auto &ptr : model.layers()) {
    const auto *dense = dynamic_cast<const DenseLayer *>(ptr.get());
    if (!dense)
      throw std::runtime_error("Model contains an unsupported layer");
    const uint64_t units = dense->output_features();
    const int32_t activation = static_cast<int32_t>(dense->activation_kind());
    out.write(reinterpret_cast<const char *>(&units), sizeof(units));
    out.write(reinterpret_cast<const char *>(&activation), sizeof(activation));

    for (const auto &[parameter, gradient] : const_cast<Layer *>(ptr.get())->get_parameters())
      if (parameter)
        values.insert(values.end(), parameter->data(), parameter->data() + parameter->numel());
  }

  const uint64_t count = values.size();

  out.write(reinterpret_cast<const char *>(&count), sizeof(count));
  out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
  if (!out.good())
    throw std::runtime_error("Could not write model file");
}

std::unique_ptr<Model> load(const std::string &path, size_t &input_dim) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Could not open model file for reading");

  char header[8]{};
  uint64_t input = 0, layers = 0;

  in.read(header, sizeof(header));
  in.read(reinterpret_cast<char *>(&input), sizeof(input));
  in.read(reinterpret_cast<char *>(&layers), sizeof(layers));
  if (!in || std::memcmp(header, magic, sizeof(magic)) != 0 || input == 0 || layers > max_layers ||
      input > std::numeric_limits<size_t>::max())
    throw std::runtime_error("Invalid NNW model file");

  auto model = std::make_unique<Model>();
  std::vector<std::pair<uint64_t, int32_t>> specs;

  for (uint64_t i = 0; i < layers; ++i) {
    uint64_t units = 0;
    int32_t activation = -1;
    in.read(reinterpret_cast<char *>(&units), sizeof(units));
    in.read(reinterpret_cast<char *>(&activation), sizeof(activation));
    if (!in || units == 0 || activation < 0 || activation > 4)
      throw std::runtime_error("Invalid layer in NNW model file");

    specs.emplace_back(units, activation);
  }

  uint64_t count = 0;
  in.read(reinterpret_cast<char *>(&count), sizeof(count));
  uint64_t expected_count = 0;
  uint64_t previous_units = input;
  const uint64_t max_count = std::numeric_limits<size_t>::max() / sizeof(float);
  for (const auto &[units, activation] : specs) {
    (void)activation;
    if (units > max_count || previous_units >= max_count ||
        units > (max_count - expected_count) / (previous_units + 1)) {
      throw std::runtime_error("Model dimensions exceed the supported size");
    }
    expected_count += units * (previous_units + 1);
    previous_units = units;
  }
  if (!in || count != expected_count)
    throw std::runtime_error("Model parameter count does not match its architecture");

  const auto parameters_start = in.tellg();
  in.seekg(0, std::ios::end);
  if (in.tellg() - parameters_start != static_cast<std::streamoff>(count * sizeof(float)))
    throw std::runtime_error("Model file has an invalid parameter payload");
  in.seekg(parameters_start);

  std::vector<float> values(static_cast<size_t>(count));
  in.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float));
  if (!in)
    throw std::runtime_error("Could not read model parameters");

  size_t current = static_cast<size_t>(input), offset = 0;

  for (const auto &[units, activation] : specs) {
    model->add_layer(
        std::make_unique<DenseLayer>(current, units, static_cast<ActivationType>(activation)));
    current = units;
  }

  for (const auto &ptr : model->layers())
    for (const auto &[parameter, gradient] : ptr->get_parameters()) {
      if (!parameter || offset + parameter->numel() > values.size())
        throw std::runtime_error("Model parameter count does not match file");
      std::copy(values.begin() + offset, values.begin() + offset + parameter->numel(),
                parameter->data());
      offset += parameter->numel();
    }

  if (offset != values.size())
    throw std::runtime_error("Model parameter count does not match file");
  input_dim = static_cast<size_t>(input);

  return model;
}

} // namespace nnw::serialization
