#pragma once

#include "nn/layers/dense_layer.h"
#include "nn/loss/loss.h"
#include "nn/model.h"
#include "nn/model_serialization.h"
#include "nn/training/optimizer/optimizer.h"
#include "nn/training/trainer.h"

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
  explicit Model(size_t input_dim) : m_input_dim(input_dim) {
    if (input_dim == 0)
      throw std::invalid_argument("Model input dimension must be greater than zero");
  }

  Model(Model &&other)
      : m_input_dim(ensure_movable(other)), m_output_dim(other.m_output_dim),
        m_model(std::move(other.m_model)), m_loss(std::move(other.m_loss)),
        m_optimizer(std::move(other.m_optimizer)), m_trainer(std::move(other.m_trainer)) {
    if (m_trainer)
      throw std::logic_error("A compiled Model cannot be moved");
  }
  Model &operator=(Model &&other) {
    if (this == &other)
      return *this;
    if (m_trainer || other.m_trainer)
      throw std::logic_error("A compiled Model cannot be moved");
    m_input_dim = other.m_input_dim;
    m_output_dim = other.m_output_dim;
    m_model = std::move(other.m_model);
    m_loss = std::move(other.m_loss);
    m_optimizer = std::move(other.m_optimizer);
    return *this;
  }
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  Model &add_dense(size_t units, Activation activation = ActivationType::LINEAR) {
    if (units == 0)
      throw std::invalid_argument("Dense units must be greater than zero");
    const size_t input = m_output_dim == 0 ? m_input_dim : m_output_dim;
    m_model.add_layer(std::make_unique<::DenseLayer>(input, units, activation));
    m_output_dim = units;
    return *this;
  }

  Model &compile(Optimizer optimizer, Loss loss, float learning_rate, FitOptions options = {}) {
    if (m_output_dim == 0)
      throw std::logic_error("Cannot compile a model without layers");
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
    if (m_output_dim == 0)
      throw std::logic_error("Cannot predict with a model without layers");
    if (inputs.shape().size() != 2 || inputs.shape()[1] != m_input_dim)
      throw std::invalid_argument("Prediction input must have shape {batch, input_dim}");
    return m_model.forward(inputs);
  }

  ModelInfo inspect() const { return m_model.inspect(); }
  ModelState inspect_state() { return m_model.inspect_state(); }

  void save(const std::string &path) const { nnw::serialization::save(m_model, m_input_dim, path); }

  static Model load(const std::string &path) {
    size_t input_dim = 0;
    std::unique_ptr<::Model> native = nnw::serialization::load(path, input_dim);
    Model result(input_dim);
    result.m_model = std::move(*native);
    result.m_output_dim =
        result.m_model.layers().empty()
            ? 0
            : dynamic_cast<const ::DenseLayer *>(result.m_model.layers().back().get())
                  ->output_features();
    return result;
  }

  size_t input_dim() const { return m_input_dim; }
  size_t output_dim() const { return m_output_dim; }
  ::Model &native() { return m_model; }
  const ::Model &native() const { return m_model; }

private:
  static size_t ensure_movable(const Model &model) {
    if (model.m_trainer)
      throw std::logic_error("A compiled Model cannot be moved");
    return model.m_input_dim;
  }

  void ensure_compiled() const {
    if (!m_trainer)
      throw std::logic_error("Model must be compiled before fit");
  }

  void validate_batch(const Tensor &inputs, const Tensor &targets) const {
    if (inputs.shape().size() != 2 || targets.shape().size() != 2)
      throw std::invalid_argument("Training inputs and targets must be 2-D batched tensors");
    if (inputs.shape()[0] != targets.shape()[0] || inputs.shape()[1] != m_input_dim ||
        targets.shape()[1] != m_output_dim)
      throw std::invalid_argument("Training tensor dimensions do not match the model");
  }

  size_t m_input_dim;
  size_t m_output_dim = 0;
  ::Model m_model;
  std::unique_ptr<::Loss> m_loss;
  std::unique_ptr<::Optimizer> m_optimizer;
  std::unique_ptr<::Trainer> m_trainer;
};

struct DenseSpec {
  size_t units;
  Activation activation;
};

class SequentialBuilder {
public:
  SequentialBuilder &input(size_t input_dim) {
    if (input_dim == 0)
      throw std::invalid_argument("Model input dimension must be greater than zero");
    m_input_dim = input_dim;
    return *this;
  }

  SequentialBuilder &dense(size_t units, Activation activation = ActivationType::LINEAR) {
    if (units == 0)
      throw std::invalid_argument("Dense units must be greater than zero");
    m_layers.push_back({units, activation});
    return *this;
  }

  Model build() const {
    if (m_input_dim == 0)
      throw std::logic_error("Sequential model requires input() before build()");
    Model model(m_input_dim);
    for (const DenseSpec &layer : m_layers)
      model.add_dense(layer.units, layer.activation);
    return model;
  }

private:
  size_t m_input_dim = 0;
  std::vector<DenseSpec> m_layers;
};

inline SequentialBuilder sequential() { return {}; }

} // namespace nnw
