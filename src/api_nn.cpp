#include "api_nn.h"

#include "nn/layers/dense_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/loss/binary_cross_entropy_loss.h"
#include "nn/model.h"
#include "nn/tensor.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/training/optimizer/sgd_optimizer.h"
#include "nn/training/trainer.h"

#include <cstring>
#include <algorithm>
#include <vector>
#include <string>
#include <exception>

static_assert(NNW_ACT_LINEAR == static_cast<int>(ActivationType::LINEAR));
static_assert(NNW_ACT_RELU == static_cast<int>(ActivationType::RELU));
static_assert(NNW_ACT_SIGMOID == static_cast<int>(ActivationType::SIGMOID));
static_assert(NNW_ACT_TANH == static_cast<int>(ActivationType::TANH));
static_assert(NNW_ACT_SOFTMAX == static_cast<int>(ActivationType::SOFTMAX));

static thread_local std::string g_nn_last_error;
static void set_error(const char* message) { g_nn_last_error = message ? message : "Unknown error"; }
const char* nn_get_last_error(void) { return g_nn_last_error.c_str(); }
void nn_clear_last_error(void) { g_nn_last_error.clear(); }

// Types
struct NN_Model { Model impl; size_t input_dim = 0; size_t output_dim = 0; };
struct NN_Trainer {
  // Declaration order matters: impl must be destroyed before the objects it references.
  std::unique_ptr<Optimizer> optimizer;
  std::unique_ptr<Loss> loss;
  std::unique_ptr<Trainer> impl;
};

// Model
NN_Model* nn_create_model(size_t input_dim) {
  nn_clear_last_error();
  if (input_dim == 0) { set_error("Model input dimension must be greater than zero"); return nullptr; }
  try {
    NN_Model* model = new NN_Model();
    model->input_dim = input_dim;
    return model;
  } catch (const std::exception& e) { set_error(e.what()); return nullptr; }
}

void nn_free_model(NN_Model* model) { delete model; }

void nn_add_dense(NN_Model* model, size_t units, NNW_Activation act) {
  nn_clear_last_error();
  if (!model) { set_error("Cannot add a layer to a null model"); return; }
  if (units == 0) { set_error("Dense units must be greater than zero"); return; }
  ActivationType a;
  try { a = activation_type_from_code(static_cast<int>(act)); }
  catch (const std::exception& e) { set_error(e.what()); return; }
  size_t in = model->output_dim;
  if(model->impl.layers().empty()) in = model->input_dim;
  try {
    model->impl.add_layer(std::make_unique<DenseLayer>(in, units, a));
    model->output_dim = units;
  } catch (const std::exception& e) {
    set_error(e.what());
  }
}

size_t nn_get_input_dim(const NN_Model* model) { return model ? model->input_dim : 0; }
size_t nn_get_output_dim(const NN_Model* model) { return model ? model->output_dim : 0; }

size_t nn_get_parameter_count(const NN_Model* model) {
  if (!model) return 0;
  size_t count = 0;
  for (const auto& layer_ptr : const_cast<Model&>(model->impl).layers()) { 
    Layer* layer = layer_ptr.get();
    for (const auto& [parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      if (parameter) count += parameter->numel();
    }}
  return count;
}

int nn_export_parameters(const NN_Model* model, float* out, size_t count) {
  if (!model || !out || count != nn_get_parameter_count(model)) return 0;
  size_t offset = 0;
  for (const auto& layer_ptr : const_cast<Model&>(model->impl).layers()) { Layer* layer = layer_ptr.get();
    for (const auto& [parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      if (!parameter) continue;
      std::copy(parameter->data(), parameter->data() + parameter->numel(), out + offset);
      offset += parameter->numel();
    }
  }
  return 1;
}

int nn_import_parameters(NN_Model* model, const float* data, size_t count) {
  if (!model || !data || count != nn_get_parameter_count(model)) return 0;
  size_t offset = 0;
  for (const auto& layer_ptr : model->impl.layers()) { Layer* layer = layer_ptr.get();
    for (const auto& [parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      if (!parameter) continue;
      std::copy(data + offset, data + offset + parameter->numel(), parameter->data());
      offset += parameter->numel();
    }
  }
  return 1;
}

void nn_reset_parameters(NN_Model* model) {
  if (model) model->impl.reset_parameters();
}

void* nn_model_get_internal(NN_Model* model) { return model ? &model->impl : nullptr; }

// Trainer
NN_Trainer* nn_create_trainer(NN_Model* model, NNW_Optimizer opt, NNW_Loss loss, const NN_TrainerConfig* cfg) {
  nn_clear_last_error();
  if (!model || model->output_dim == 0) { set_error("Trainer requires a valid model with an output layer"); return nullptr; }
  const float learning_rate = cfg ? cfg->learning_rate : 1e-3f;
  if (!(learning_rate > 0.0f)) { set_error("Learning rate must be greater than zero"); return nullptr; }
  std::unique_ptr<Optimizer> optimizer;
  std::unique_ptr<Loss> lossfn;
  try {
    optimizer = create_optimizer(model->impl, static_cast<OptimizerType>(opt), learning_rate);
    lossfn = create_loss(static_cast<LossType>(loss));
    TrainerConfig tcfg;
    if (cfg) {
      tcfg.epochs = cfg->epochs;
      tcfg.batch_size = cfg->batch_size;
      tcfg.shuffle = cfg->shuffle != 0;
    }
    NN_Trainer* trainer = new NN_Trainer();
    trainer->optimizer = std::move(optimizer);
    trainer->loss = std::move(lossfn);
    trainer->impl = std::make_unique<Trainer>(
      &model->impl, trainer->loss.get(), trainer->optimizer.get(), tcfg);
    return trainer;
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void nn_free_trainer(NN_Trainer* trainer) { delete trainer; }

// Helper
static Tensor make_tensor_from_row(const float* base, size_t stride_elems, size_t row, size_t dim) {
  Tensor t({dim});
  std::memcpy(t.data(), base + row*stride_elems, sizeof(float)*dim);
  return t;
}

float nn_train_fit(NN_Trainer* trainer, const float* x, size_t n_samples, size_t x_dim, const float* y, size_t y_dim) {
  nn_clear_last_error();
  if (!trainer || !trainer->impl || !x || !y || n_samples == 0 || x_dim == 0 || y_dim == 0) {
    set_error("Invalid trainer, data pointer, sample count, or dimension"); return 0.0f;
  }
  try {
  std::vector<Tensor> vin; vin.reserve(n_samples);
  std::vector<Tensor> vtar; vtar.reserve(n_samples);

  for(size_t i = 0; i < n_samples; ++i) {
    vin.emplace_back(make_tensor_from_row(x, x_dim, i, x_dim));
    vtar.emplace_back(make_tensor_from_row(y, y_dim, i, y_dim));
  }

  return trainer->impl->train_epochs(vin, vtar);
  } catch (const std::exception& e) { set_error(e.what()); return 0.0f; }
}

void nn_predict(const NN_Model* model, const float* x, size_t n_samples, size_t x_dim, float* out, size_t y_dim) {
  nn_clear_last_error();
  if (!model || !x || !out || n_samples == 0 || x_dim != model->input_dim || y_dim != model->output_dim || model->output_dim == 0) {
    set_error("Invalid prediction arguments or model dimensions"); return;
  }
  try {
    Tensor batch_input({n_samples, x_dim});
    std::memcpy(batch_input.data(), x, sizeof(float) * n_samples * x_dim);
    Tensor batch_output = const_cast<Model&>(model->impl).forward(batch_input);
    if (batch_output.numel() != n_samples * y_dim) {
      set_error("Model output size does not match requested output dimensions");
      return;
    }
    std::memcpy(out, batch_output.data(), sizeof(float) * n_samples * y_dim);
  } catch (const std::exception& e) { set_error(e.what()); }
}
