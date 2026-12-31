#include "nn/model_serialization.h"

#include "nn/layers/conv2d_layer.h"
#include "nn/layers/dense_layer.h"
#include "nn/layers/dropout_layer.h"
#include "nn/layers/flatten_layer.h"
#include "nn/layers/layer_norm_layer.h"
#include "nn/layers/max_pool2d_layer.h"
#include "nn/shape.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace nnw::serialization {
namespace {

constexpr uint64_t max_layers = 10'000;
constexpr uint64_t max_rank = 16;
constexpr char dense_magic[8] = {'N', 'N', 'W', 'M', 'O', 'D', '1', '\0'};
constexpr char mixed_magic[8] = {'N', 'N', 'W', 'M', 'O', 'D', '2', '\0'};
enum class LayerKind : uint32_t {
  Dense = 1,
  Conv2D = 2,
  Flatten = 3,
  MaxPool2D = 4,
  LayerNorm = 5,
  Dropout = 6
};

struct LayerSpec {
  LayerKind kind = LayerKind::Dense;
  size_t units = 0;
  size_t kernel_height = 0, kernel_width = 0;
  size_t stride_height = 0, stride_width = 0;
  float epsilon = 1e-5f;
  float dropout_rate = 0.0f;
  Conv2DOptions options;
  ActivationType activation = ActivationType::LINEAR;
  std::vector<size_t> input_shape;
};

template <typename Value> void write(std::ostream &out, Value value) {
  out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

template <typename Value> Value read(std::istream &in) {
  Value value{};
  in.read(reinterpret_cast<char *>(&value), sizeof(value));
  if (!in) throw std::runtime_error("Truncated NNW model file");
  return value;
}

size_t read_size(std::istream &in) {
  const auto value = read<uint64_t>(in);
  if (value > std::numeric_limits<size_t>::max())
    throw std::runtime_error("Model dimension exceeds size_t");
  return static_cast<size_t>(value);
}

ActivationType read_activation(std::istream &in) {
  return activation_type_from_code(read<int32_t>(in));
}

// Validate metadata and payload length before constructing layers or allocating their weights.
uint64_t add_parameters(uint64_t current, size_t units, size_t fan_in) {
  const uint64_t max_count =
      std::min<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float),
                         std::numeric_limits<std::streamoff>::max() / sizeof(float));
  if (units == 0 || fan_in == 0 || fan_in >= max_count || current > max_count ||
      units > (max_count - current) / (fan_in + 1))
    throw std::runtime_error("Model dimensions exceed the supported size");
  return current + units * (fan_in + 1);
}

bool is_dense_only(const Model &model) {
  for (const auto &layer : model.layers())
    if (!dynamic_cast<const DenseLayer *>(layer.get())) return false;
  return true;
}

} // namespace

void save(const Model &model, const std::vector<size_t> &input_shape, const std::string &path) {
  if (input_shape.size() > max_rank || model.layers().size() > max_layers)
    throw std::runtime_error("Model has too many dimensions or layers");
  model.infer_output_shape(input_shape);
  for (const auto &layer : model.layers())
    if (!dynamic_cast<const DenseLayer *>(layer.get()) &&
        !dynamic_cast<const Conv2DLayer *>(layer.get()) &&
        !dynamic_cast<const FlattenLayer *>(layer.get()) &&
        !dynamic_cast<const MaxPool2DLayer *>(layer.get()) &&
        !dynamic_cast<const LayerNormLayer *>(layer.get()) &&
        !dynamic_cast<const DropoutLayer *>(layer.get()))
      throw std::runtime_error("Model contains an unsupported layer");

  const bool legacy = input_shape.size() == 1 && is_dense_only(model);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("Could not open model file for writing");
  out.write(legacy ? dense_magic : mixed_magic, sizeof(dense_magic));
  if (legacy) {
    write<uint64_t>(out, input_shape[0]);
  } else {
    write<uint64_t>(out, input_shape.size());
    for (size_t dimension : input_shape) write<uint64_t>(out, dimension);
  }
  write<uint64_t>(out, model.layers().size());

  std::vector<float> values;
  for (const auto &layer : model.layers()) {
    if (const auto *dense = dynamic_cast<const DenseLayer *>(layer.get())) {
      if (!legacy) write<uint32_t>(out, static_cast<uint32_t>(LayerKind::Dense));
      write<uint64_t>(out, dense->output_features());
      write<int32_t>(out, static_cast<int32_t>(dense->activation_kind()));
    } else if (const auto *conv = dynamic_cast<const Conv2DLayer *>(layer.get())) {
      write<uint32_t>(out, static_cast<uint32_t>(LayerKind::Conv2D));
      write<uint64_t>(out, conv->output_channels());
      write<uint64_t>(out, conv->kernel_height());
      write<uint64_t>(out, conv->kernel_width());
      write<uint64_t>(out, conv->options().stride_height);
      write<uint64_t>(out, conv->options().stride_width);
      write<uint64_t>(out, conv->options().padding_height);
      write<uint64_t>(out, conv->options().padding_width);
      write<int32_t>(out, static_cast<int32_t>(conv->activation_kind()));
    } else if (const auto *pool = dynamic_cast<const MaxPool2DLayer *>(layer.get())) {
      write<uint32_t>(out, static_cast<uint32_t>(LayerKind::MaxPool2D));
      write<uint64_t>(out, pool->kernel_height());
      write<uint64_t>(out, pool->kernel_width());
      write<uint64_t>(out, pool->stride_height());
      write<uint64_t>(out, pool->stride_width());
    } else if (const auto *ln = dynamic_cast<const LayerNormLayer *>(layer.get())) {
      write<uint32_t>(out, static_cast<uint32_t>(LayerKind::LayerNorm));
      write<float>(out, ln->epsilon());
    } else if (const auto *drop = dynamic_cast<const DropoutLayer *>(layer.get())) {
      write<uint32_t>(out, static_cast<uint32_t>(LayerKind::Dropout));
      write<float>(out, drop->rate());
    } else {
      write<uint32_t>(out, static_cast<uint32_t>(LayerKind::Flatten));
    }
    for (const auto &[parameter, gradient] : layer->get_parameters())
      if (parameter)
        values.insert(values.end(), parameter->data(), parameter->data() + parameter->numel());
  }
  write<uint64_t>(out, values.size());
  out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
  if (!out) throw std::runtime_error("Could not write model file");
}

std::unique_ptr<Model> load(const std::string &path, std::vector<size_t> &input_shape) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Could not open model file for reading");
  char header[8]{};
  in.read(header, sizeof(header));
  const bool legacy = std::memcmp(header, dense_magic, sizeof(header)) == 0;
  if (!in || (!legacy && std::memcmp(header, mixed_magic, sizeof(header)) != 0))
    throw std::runtime_error("Invalid NNW model file");

  const size_t rank = legacy ? 1 : read_size(in);
  if (rank == 0 || rank > max_rank)
    throw std::runtime_error("Invalid input rank in NNW model file");
  std::vector<size_t> shape(rank);
  for (size_t &dimension : shape) dimension = read_size(in);
  feature_count(shape);
  const auto original_shape = shape;
  const uint64_t layers = read<uint64_t>(in);
  if (layers > max_layers) throw std::runtime_error("Too many layers in NNW model file");

  std::vector<LayerSpec> specs;
  uint64_t expected_count = 0;
  for (uint64_t i = 0; i < layers; ++i) {
    LayerSpec spec;
    spec.input_shape = shape;
    spec.kind = legacy ? LayerKind::Dense : static_cast<LayerKind>(read<uint32_t>(in));
    switch (spec.kind) {
    case LayerKind::Dense:
      if (shape.size() != 1)
        throw std::runtime_error("Dense layer requires Flatten before spatial inputs");
      spec.units = read_size(in);
      spec.activation = read_activation(in);
      expected_count = add_parameters(expected_count, spec.units, shape[0]);
      shape = {spec.units};
      break;
    case LayerKind::Conv2D: {
      spec.units = read_size(in);
      spec.kernel_height = read_size(in);
      spec.kernel_width = read_size(in);
      spec.options.stride_height = read_size(in);
      spec.options.stride_width = read_size(in);
      spec.options.padding_height = read_size(in);
      spec.options.padding_width = read_size(in);
      spec.activation = read_activation(in);
      if (spec.activation == ActivationType::SOFTMAX)
        throw std::runtime_error("Conv2D softmax activation is unsupported");
      shape = conv2d_output_shape(shape, spec.units, spec.kernel_height, spec.kernel_width,
                                  spec.options);
      const size_t fan_in =
          feature_count({spec.input_shape[0], spec.kernel_height, spec.kernel_width});
      expected_count = add_parameters(expected_count, spec.units, fan_in);
      break;
    }
    case LayerKind::Flatten:
      shape = {feature_count(shape)};
      break;
    case LayerKind::MaxPool2D:
      spec.kernel_height = read_size(in);
      spec.kernel_width = read_size(in);
      spec.stride_height = read_size(in);
      spec.stride_width = read_size(in);
      shape = MaxPool2DLayer(spec.kernel_height, spec.kernel_width, spec.stride_height,
                             spec.stride_width)
                  .infer_output_shape(shape);
      break;
    case LayerKind::LayerNorm:
      if (shape.size() != 1) throw std::runtime_error("LayerNorm requires 1-D vector input");
      spec.epsilon = read<float>(in);
      expected_count = add_parameters(expected_count, shape[0], 1);
      break;
    case LayerKind::Dropout:
      spec.dropout_rate = read<float>(in);
      break;
    default:
      throw std::runtime_error("Unknown layer kind in NNW model file");
    }
    specs.push_back(spec);
  }

  const uint64_t count = read<uint64_t>(in);
  if (count != expected_count)
    throw std::runtime_error("Model parameter count does not match its architecture");
  const auto parameters_start = in.tellg();
  in.seekg(0, std::ios::end);
  if (in.tellg() - parameters_start != static_cast<std::streamoff>(count * sizeof(float)))
    throw std::runtime_error("Model file has an invalid parameter payload");
  in.seekg(parameters_start);

  auto model = std::make_unique<Model>();
  for (const auto &spec : specs) {
    switch (spec.kind) {
    case LayerKind::Dense:
      model->add_layer(
          std::make_unique<DenseLayer>(spec.input_shape[0], spec.units, spec.activation));
      break;
    case LayerKind::Conv2D:
      model->add_layer(std::make_unique<Conv2DLayer>(spec.input_shape[0], spec.units,
                                                     spec.kernel_height, spec.kernel_width,
                                                     spec.options, spec.activation));
      break;
    case LayerKind::Flatten:
      model->add_layer(std::make_unique<FlattenLayer>());
      break;
    case LayerKind::MaxPool2D:
      model->add_layer(std::make_unique<MaxPool2DLayer>(spec.kernel_height, spec.kernel_width,
                                                        spec.stride_height, spec.stride_width));
      break;
    case LayerKind::LayerNorm:
      model->add_layer(std::make_unique<LayerNormLayer>(spec.input_shape[0], spec.epsilon));
      break;
    case LayerKind::Dropout:
      model->add_layer(std::make_unique<DropoutLayer>(spec.dropout_rate));
      break;
    }
  }
  for (const auto &layer : model->layers()) {
    for (const auto &[parameter, gradient] : layer->get_parameters()) {
      in.read(reinterpret_cast<char *>(parameter->data()), parameter->numel() * sizeof(float));
      if (!in) throw std::runtime_error("Could not read model parameters");
    }
  }
  input_shape = original_shape;
  return model;
}

void save(const Model &model, size_t input_dim, const std::string &path) {
  save(model, std::vector<size_t>{input_dim}, path);
}

std::unique_ptr<Model> load(const std::string &path, size_t &input_dim) {
  std::vector<size_t> input_shape;
  auto model = load(path, input_shape);
  if (input_shape.size() != 1 || !is_dense_only(*model))
    throw std::runtime_error("This model requires the shape-aware loading API");
  input_dim = input_shape[0];
  return model;
}

} // namespace nnw::serialization
