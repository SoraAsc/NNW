#pragma once

#include "nn/layers/conv2d_layer.h"
#include "nn/layers/dense_layer.h"
#include "nn/layers/dropout_layer.h"
#include "nn/layers/flatten_layer.h"
#include "nn/layers/layer_norm_layer.h"
#include "nn/layers/max_pool2d_layer.h"
#include "nn/loss/loss.h"
#include "nn/model.h"
#include "nn/model_serialization.h"
#include "nn/shape.h"
#include "nn/training/optimizer/optimizer.h"
#include "nn/training/trainer.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nnw {

using Tensor = ::Tensor;
using ActivationType = ::ActivationType;
using LossType = ::LossType;
using OptimizerType = ::OptimizerType;
using Activation = ::ActivationType;
using Loss = ::LossType;
using Optimizer = ::OptimizerType;
using ModelInfo = ::ModelInfo;
using ModelState = ::ModelState;

struct SGD {
  float learning_rate;
};
struct AdamW {
  float learning_rate;
};
struct MSE {};
struct BinaryCrossEntropy {};

struct FitOptions {
  size_t epochs = 1;
  size_t batch_size = 32;
  bool shuffle = true;
};

class Model {
public:
  explicit Model(size_t input_dim) : Model(std::vector<size_t>{input_dim}) {}

  explicit Model(const std::vector<size_t> &input_shape)
      : m_input_dim(feature_count(input_shape)), m_input_shape(input_shape) {}

  Model(Model &&other)
      : m_input_dim(ensure_movable(other)), m_output_dim(other.m_output_dim),
        m_input_shape(std::move(other.m_input_shape)),
        m_output_shape(std::move(other.m_output_shape)), m_model(std::move(other.m_model)),
        m_loss(std::move(other.m_loss)), m_optimizer(std::move(other.m_optimizer)),
        m_trainer(std::move(other.m_trainer)) {
    if (m_trainer) throw std::logic_error("A compiled Model cannot be moved");
  }
  Model &operator=(Model &&other) {
    if (this == &other) return *this;
    if (m_trainer || other.m_trainer) throw std::logic_error("A compiled Model cannot be moved");
    m_input_dim = other.m_input_dim;
    m_output_dim = other.m_output_dim;
    m_input_shape = std::move(other.m_input_shape);
    m_output_shape = std::move(other.m_output_shape);
    m_model = std::move(other.m_model);
    m_loss = std::move(other.m_loss);
    m_optimizer = std::move(other.m_optimizer);
    return *this;
  }
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  Model &add_dense(size_t units, Activation activation = ActivationType::LINEAR) {
    if (units == 0) throw std::invalid_argument("Dense units must be greater than zero");
    const auto &shape = current_shape();
    if (shape.size() != 1)
      throw std::invalid_argument("Dense requires vector input; add Flatten after Conv2D");
    return append(std::make_unique<::DenseLayer>(shape[0], units, activation));
  }

  Model &add_conv2d(size_t filters, size_t kernel_height, size_t kernel_width,
                    const Conv2DOptions &options = {},
                    Activation activation = ActivationType::LINEAR) {
    const auto &shape = current_shape();
    conv2d_output_shape(shape, filters, kernel_height, kernel_width, options);
    return append(std::make_unique<::Conv2DLayer>(shape[0], filters, kernel_height, kernel_width,
                                                  options, activation));
  }

  Model &add_flatten() { return append(std::make_unique<::FlattenLayer>()); }
  Model &add_layer_norm(float epsilon = 1e-5f) {
    const auto shape = m_model.infer_output_shape(m_input_shape);
    if (shape.size() != 1) throw std::invalid_argument("LayerNorm requires 1-D vector input");
    return append(std::make_unique<::LayerNormLayer>(shape[0], epsilon));
  }
  Model &add_dropout(float rate = 0.5f) { return append(std::make_unique<::DropoutLayer>(rate)); }

  Model &add_max_pool2d(size_t kernel_size = 2) { return add_max_pool2d(kernel_size, kernel_size); }

  Model &add_max_pool2d(size_t kernel_height, size_t kernel_width) {
    return add_max_pool2d(kernel_height, kernel_width, kernel_height, kernel_width);
  }

  Model &add_max_pool2d(size_t kernel_height, size_t kernel_width, size_t stride_height,
                        size_t stride_width) {
    return append(std::make_unique<::MaxPool2DLayer>(kernel_height, kernel_width, stride_height,
                                                     stride_width));
  }

  Model &compile(Optimizer optimizer, Loss loss, float learning_rate, FitOptions options = {}) {
    if (m_output_dim == 0) throw std::logic_error("Cannot compile a model without layers");
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0f)
      throw std::invalid_argument("Learning rate must be greater than zero");
    m_loss = create_loss(loss);
    m_optimizer = create_optimizer(m_model, optimizer, learning_rate);
    TrainerConfig config;
    config.epochs = options.epochs;
    config.batch_size = options.batch_size;
    config.shuffle = options.shuffle;
    m_trainer = std::make_unique<::Trainer>(&m_model, m_loss.get(), m_optimizer.get(), config);
    return *this;
  }

  Model &compile(SGD optimizer, MSE, FitOptions options = {}) {
    return compile(OptimizerType::SGD, LossType::MSE, optimizer.learning_rate, options);
  }
  Model &compile(SGD optimizer, BinaryCrossEntropy, FitOptions options = {}) {
    return compile(OptimizerType::SGD, LossType::BINARY_CROSS_ENTROPY, optimizer.learning_rate,
                   options);
  }
  Model &compile(AdamW optimizer, MSE, FitOptions options = {}) {
    return compile(OptimizerType::ADAMW, LossType::MSE, optimizer.learning_rate, options);
  }
  Model &compile(AdamW optimizer, BinaryCrossEntropy, FitOptions options = {}) {
    return compile(OptimizerType::ADAMW, LossType::BINARY_CROSS_ENTROPY, optimizer.learning_rate,
                   options);
  }

  float fit(const Tensor &inputs, const Tensor &targets) {
    ensure_compiled();
    validate_batch(inputs, targets);
    return m_trainer->train_epochs(inputs, targets);
  }

  Model &on_update(TrainingUpdateCallback callback) {
    ensure_compiled();
    m_trainer->on_update(std::move(callback));
    return *this;
  }

  Tensor predict(const Tensor &inputs) {
    if (m_output_dim == 0) throw std::logic_error("Cannot predict with a model without layers");
    if (!matches_batch_shape(inputs, m_input_shape))
      throw std::invalid_argument("Prediction input shape does not match the model");
    return m_model.forward(inputs);
  }

  ModelInfo inspect() const { return m_model.inspect(); }
  ModelState inspect_state() { return m_model.inspect_state(); }

  void save(const std::string &path) const {
    nnw::serialization::save(m_model, m_input_shape, path);
  }

  static Model load(const std::string &path) {
    std::vector<size_t> input_shape;
    std::unique_ptr<::Model> native = nnw::serialization::load(path, input_shape);
    Model result(input_shape);
    result.m_model = std::move(*native);
    if (!result.m_model.layers().empty()) {
      result.m_output_shape = result.m_model.infer_output_shape(input_shape);
      result.m_output_dim = feature_count(result.m_output_shape);
    }
    return result;
  }

  const std::vector<size_t> &input_shape() const { return m_input_shape; }
  const std::vector<size_t> &output_shape() const { return m_output_shape; }
  size_t input_dim() const { return m_input_dim; }
  size_t output_dim() const { return m_output_dim; }
  ::Model &native() { return m_model; }
  const ::Model &native() const { return m_model; }

private:
  static size_t ensure_movable(const Model &model) {
    if (model.m_trainer) throw std::logic_error("A compiled Model cannot be moved");
    return model.m_input_dim;
  }

  void ensure_compiled() const {
    if (!m_trainer) throw std::logic_error("Model must be compiled before fit");
  }

  void validate_batch(const Tensor &inputs, const Tensor &targets) const {
    if (!matches_batch_shape(inputs, m_input_shape) ||
        !matches_batch_shape(targets, m_output_shape) || inputs.shape()[0] != targets.shape()[0])
      throw std::invalid_argument("Training tensor dimensions do not match the model");
  }

  static bool matches_batch_shape(const Tensor &tensor, const std::vector<size_t> &shape) {
    return tensor.shape().size() == shape.size() + 1 && tensor.shape()[0] > 0 &&
           std::equal(shape.begin(), shape.end(), tensor.shape().begin() + 1);
  }

  const std::vector<size_t> &current_shape() const {
    return m_output_shape.empty() ? m_input_shape : m_output_shape;
  }

  Model &append(std::unique_ptr<::Layer> layer) {
    if (m_trainer) throw std::logic_error("Cannot add layers to a compiled model");
    auto output_shape = layer->infer_output_shape(current_shape());
    const size_t output_dim = feature_count(output_shape);
    m_model.add_layer(std::move(layer));
    m_output_shape = std::move(output_shape);
    m_output_dim = output_dim;
    return *this;
  }

  size_t m_input_dim;
  size_t m_output_dim = 0;
  std::vector<size_t> m_input_shape;
  std::vector<size_t> m_output_shape;
  ::Model m_model;
  std::unique_ptr<::Loss> m_loss;
  std::unique_ptr<::Optimizer> m_optimizer;
  std::unique_ptr<::Trainer> m_trainer;
};

struct DenseSpec {
  size_t units;
  Activation activation;
};

struct SequentialLayerSpec {
  enum class Kind { Dense, Conv2D, Flatten, MaxPool2D };
  Kind kind;
  size_t units = 0;
  Activation activation = ActivationType::LINEAR;
  size_t kernel_height = 0, kernel_width = 0;
  Conv2DOptions options;
  size_t stride_height = 0, stride_width = 0;
};

class SequentialBuilder {
public:
  SequentialBuilder &input(size_t input_dim) {
    if (input_dim == 0)
      throw std::invalid_argument("Model input dimension must be greater than zero");
    m_input_shape = {input_dim};
    return *this;
  }

  SequentialBuilder &input(const std::vector<size_t> &input_shape) {
    feature_count(input_shape);
    m_input_shape = input_shape;
    return *this;
  }

  SequentialBuilder &dense(size_t units, Activation activation = ActivationType::LINEAR) {
    if (units == 0) throw std::invalid_argument("Dense units must be greater than zero");
    m_layers.push_back({SequentialLayerSpec::Kind::Dense, units, activation});
    return *this;
  }

  SequentialBuilder &conv2d(size_t filters, size_t kernel_height, size_t kernel_width,
                            const Conv2DOptions &options = {},
                            Activation activation = ActivationType::LINEAR) {
    m_layers.push_back({SequentialLayerSpec::Kind::Conv2D, filters, activation, kernel_height,
                        kernel_width, options});
    return *this;
  }

  SequentialBuilder &flatten() {
    m_layers.push_back({SequentialLayerSpec::Kind::Flatten});
    return *this;
  }

  SequentialBuilder &max_pool2d(size_t kernel_size = 2) {
    return max_pool2d(kernel_size, kernel_size);
  }

  SequentialBuilder &max_pool2d(size_t kernel_height, size_t kernel_width) {
    return max_pool2d(kernel_height, kernel_width, kernel_height, kernel_width);
  }

  SequentialBuilder &max_pool2d(size_t kernel_height, size_t kernel_width, size_t stride_height,
                                size_t stride_width) {
    SequentialLayerSpec spec{SequentialLayerSpec::Kind::MaxPool2D};
    spec.kernel_height = kernel_height;
    spec.kernel_width = kernel_width;
    spec.stride_height = stride_height;
    spec.stride_width = stride_width;
    m_layers.push_back(spec);
    return *this;
  }

  Model build() const {
    if (m_input_shape.empty())
      throw std::logic_error("Sequential model requires input() before build()");
    Model model(m_input_shape);
    for (const auto &layer : m_layers) {
      switch (layer.kind) {
      case SequentialLayerSpec::Kind::Dense:
        model.add_dense(layer.units, layer.activation);
        break;
      case SequentialLayerSpec::Kind::Conv2D:
        model.add_conv2d(layer.units, layer.kernel_height, layer.kernel_width, layer.options,
                         layer.activation);
        break;
      case SequentialLayerSpec::Kind::Flatten:
        model.add_flatten();
        break;
      case SequentialLayerSpec::Kind::MaxPool2D:
        model.add_max_pool2d(layer.kernel_height, layer.kernel_width, layer.stride_height,
                             layer.stride_width);
        break;
      }
    }
    return model;
  }

private:
  std::vector<size_t> m_input_shape;
  std::vector<SequentialLayerSpec> m_layers;
};

inline SequentialBuilder sequential() { return {}; }

} // namespace nnw
