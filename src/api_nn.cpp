#include "api_nn.h"

#include "nn/backend/gpu_backend.h"
#include "nn/layers/conv2d_layer.h"
#include "nn/layers/dense_layer.h"
#include "nn/layers/dropout_layer.h"
#include "nn/layers/flatten_layer.h"
#include "nn/layers/layer_norm_layer.h"
#include "nn/layers/max_pool2d_layer.h"
#include "nn/loss/binary_cross_entropy_loss.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/model_serialization.h"
#include "nn/shape.h"
#include "nn/tensor.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/training/optimizer/sgd_optimizer.h"
#include "nn/training/trainer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

static_assert(NNW_ACT_LINEAR == static_cast<int>(ActivationType::LINEAR));
static_assert(NNW_ACT_RELU == static_cast<int>(ActivationType::RELU));
static_assert(NNW_ACT_SIGMOID == static_cast<int>(ActivationType::SIGMOID));
static_assert(NNW_ACT_TANH == static_cast<int>(ActivationType::TANH));
static_assert(NNW_ACT_SOFTMAX == static_cast<int>(ActivationType::SOFTMAX));

static thread_local std::string g_nn_last_error;
static constexpr uint64_t NNW_MAX_CHECKPOINT_LAYERS = 10'000;
static void set_error(const char *message) {
  g_nn_last_error = message ? message : "Unknown error";
}
const char *nn_get_last_error(void) { return g_nn_last_error.c_str(); }
void nn_clear_last_error(void) { g_nn_last_error.clear(); }

// Types
struct NN_Model {
  Model impl;
  std::vector<size_t> input_shape;
  size_t input_dim = 0;
  size_t output_dim = 0;
};
struct NN_Trainer {
  // Declaration order matters: impl must be destroyed before the objects it
  // references.
  std::unique_ptr<Optimizer> optimizer;
  std::unique_ptr<Loss> loss;
  std::unique_ptr<Trainer> impl;
  NN_Model *model = nullptr;
  NN_TrainCallback callback = nullptr;
  void *callback_user_data = nullptr;
};

// Model
NN_Model *nn_create_model(size_t input_dim) {
  nn_clear_last_error();
  if (input_dim == 0) {
    set_error("Model input dimension must be greater than zero");
    return nullptr;
  }
  try {
    NN_Model *model = new NN_Model();
    model->input_dim = input_dim;
    model->input_shape = {input_dim};
    return model;
  } catch (const std::exception &e) {
    set_error(e.what());
    return nullptr;
  }
}

namespace {
std::vector<size_t> batch_shape(const NN_Model &model, size_t batch) {
  auto shape = model.input_shape;
  shape.insert(shape.begin(), batch);
  return shape;
}
void append_layer(NN_Model *model, std::unique_ptr<Layer> layer) {
  if (!model) throw std::invalid_argument("Model is null");
  auto shape = model->impl.infer_output_shape(model->input_shape);
  auto output = layer->infer_output_shape(shape);
  const size_t count = nnw::feature_count(output);
  model->impl.add_layer(std::move(layer));
  model->output_dim = count;
}
int compute_buffer_stats(const float *values, size_t count, float *min_value, float *max_value,
                         float *mean, float *stddev) {
  if (!values || count == 0 || !min_value || !max_value || !mean || !stddev) return 0;
  float lo = values[0];
  float hi = values[0];
  float sum = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float v = values[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
    sum += v;
  }
  const float avg = sum / static_cast<float>(count);
  float squared = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float diff = values[i] - avg;
    squared += diff * diff;
  }
  *min_value = lo;
  *max_value = hi;
  *mean = avg;
  *stddev = std::sqrt(squared / static_cast<float>(count));
  return 1;
}
} // namespace
NN_Model *nn_create_model_with_shape(const size_t *shape, size_t rank) {
  nn_clear_last_error();
  try {
    if (!shape || (rank != 1 && rank != 3))
      throw std::invalid_argument("Input shape must have rank 1 or 3");
    std::vector<size_t> dimensions(shape, shape + rank);
    for (size_t value : dimensions)
      if (!value) throw std::invalid_argument("Input dimensions must be positive");
    auto model = std::make_unique<NN_Model>();
    model->input_dim = nnw::feature_count(dimensions);
    model->input_shape = dimensions;
    return model.release();
  } catch (const std::exception &e) {
    set_error(e.what());
    return nullptr;
  }
}
void nn_add_conv2d(NN_Model *model, size_t filters, size_t kh, size_t kw, size_t sh, size_t sw,
                   size_t ph, size_t pw, NNW_Activation act) {
  nn_clear_last_error();
  try {
    if (!model) throw std::invalid_argument("Model is null");
    const auto shape = model->impl.infer_output_shape(model->input_shape);
    if (shape.size() != 3) throw std::invalid_argument("Conv2D requires spatial input");
    nnw::Conv2DOptions options;
    options.stride_height = sh;
    options.stride_width = sw;
    options.padding_height = ph;
    options.padding_width = pw;
    append_layer(model,
                 std::make_unique<Conv2DLayer>(shape[0], filters, kh, kw, options,
                                               activation_type_from_code(static_cast<int>(act))));
  } catch (const std::exception &e) {
    set_error(e.what());
  }
}
void nn_add_max_pool2d(NN_Model *model, size_t kh, size_t kw, size_t sh, size_t sw) {
  nn_clear_last_error();
  try {
    append_layer(model, std::make_unique<MaxPool2DLayer>(kh, kw, sh, sw));
  } catch (const std::exception &e) {
    set_error(e.what());
  }
}
void nn_add_flatten(NN_Model *model) {
  nn_clear_last_error();
  try {
    append_layer(model, std::make_unique<FlattenLayer>());
  } catch (const std::exception &e) {
    set_error(e.what());
  }
}
void nn_add_layer_norm(NN_Model *model, float epsilon) {
  nn_clear_last_error();
  try {
    if (!model) throw std::invalid_argument("Model is null");
    const auto shape = model->impl.infer_output_shape(model->input_shape);
    if (shape.size() != 1) throw std::invalid_argument("LayerNorm requires 1-D vector input");
    append_layer(model, std::make_unique<LayerNormLayer>(shape[0], epsilon));
  } catch (const std::exception &e) {
    set_error(e.what());
  }
}
void nn_add_dropout(NN_Model *model, float rate) {
  nn_clear_last_error();
  try {
    append_layer(model, std::make_unique<DropoutLayer>(rate));
  } catch (const std::exception &e) {
    set_error(e.what());
  }
}

void nn_free_model(NN_Model *model) { delete model; }

void nn_add_dense(NN_Model *model, size_t units, NNW_Activation act) {
  nn_clear_last_error();
  if (!model) {
    set_error("Cannot add a layer to a null model");
    return;
  }
  if (units == 0) {
    set_error("Dense units must be greater than zero");
    return;
  }
  ActivationType a;
  try {
    a = activation_type_from_code(static_cast<int>(act));
  } catch (const std::exception &e) {
    set_error(e.what());
    return;
  }
  size_t in = model->output_dim;
  if (model->impl.layers().empty()) in = model->input_dim;
  try {
    append_layer(model, std::make_unique<DenseLayer>(in, units, a));
    model->output_dim = units;
  } catch (const std::exception &e) {
    set_error(e.what());
  }
}

int nn_gpu_init(void) { return nnw::backend::gpu::available() ? 1 : 0; }
void nn_gpu_set_blocking(int allowed) { nnw::backend::gpu::set_blocking_allowed(allowed != 0); }
void nn_materialize(NN_Model *model) {
  if (!model) return;
  for (const auto &layer : model->impl.layers()) layer->materialize_host_caches();
}
int nn_gpu_available(void) { return nnw::backend::gpu::available() ? 1 : 0; }
int nn_gpu_enabled(void) { return nnw::backend::gpu::enabled() ? 1 : 0; }
void nn_gpu_set_enabled(int enabled) { nnw::backend::gpu::set_enabled(enabled != 0); }
const char *nn_gpu_device_name(void) {
  static thread_local std::string name;
  name = nnw::backend::gpu::device_name();
  return name.c_str();
}

size_t nn_get_input_dim(const NN_Model *model) { return model ? model->input_dim : 0; }
size_t nn_get_input_shape(const NN_Model *model, size_t *out_dims, size_t capacity) {
  if (!model) return 0;
  if (out_dims)
    for (size_t i = 0; i < model->input_shape.size() && i < capacity; ++i)
      out_dims[i] = model->input_shape[i];
  return model->input_shape.size();
}
size_t nn_get_output_dim(const NN_Model *model) { return model ? model->output_dim : 0; }

size_t nn_get_layer_count(const NN_Model *model) { return model ? model->impl.layers().size() : 0; }

size_t nn_get_layer_parameter_count(const NN_Model *model, size_t layer_index) {
  if (!model || layer_index >= model->impl.layers().size()) return 0;
  size_t count = 0;
  Layer *layer = model->impl.layers()[layer_index].get();
  for (const auto &[parameter, gradient] : layer->get_parameters()) {
    (void)gradient;
    if (parameter) count += parameter->numel();
  }
  return count;
}

size_t nn_get_layer_tensor_count(const NN_Model *model, size_t layer_index) {
  if (!model || layer_index >= model->impl.layers().size()) return 0;
  return model->impl.layers()[layer_index]->get_parameters().size();
}

static size_t copy_inspection_name(const std::string &name, char *out, size_t capacity) {
  const size_t required = name.size() + 1;
  if (out && capacity > 0) {
    const size_t copied = std::min(name.size(), capacity - 1);
    std::memcpy(out, name.data(), copied);
    out[copied] = '\0';
  }
  return required;
}

size_t nn_get_layer_name(const NN_Model *model, size_t layer_index, char *out, size_t capacity) {
  if (!model || layer_index >= model->impl.layers().size()) return 0;
  return copy_inspection_name(model->impl.layers()[layer_index]->info(), out, capacity);
}

size_t nn_get_layer_description(const NN_Model *model, size_t layer_index, char *out,
                                size_t capacity) {
  if (!model || layer_index >= model->impl.layers().size()) return 0;
  return copy_inspection_name(model->impl.layers()[layer_index]->detailed_info(), out, capacity);
}

size_t nn_get_layer_parameter_name(const NN_Model *model, size_t layer_index,
                                   size_t parameter_index, char *out, size_t capacity) {
  if (!model || layer_index >= model->impl.layers().size()) return 0;
  const auto names = model->impl.layers()[layer_index]->parameter_names();
  if (parameter_index >= names.size()) return 0;
  return copy_inspection_name(names[parameter_index], out, capacity);
}

size_t nn_get_layer_gradient_name(const NN_Model *model, size_t layer_index, size_t gradient_index,
                                  char *out, size_t capacity) {
  if (!model || layer_index >= model->impl.layers().size()) return 0;
  const auto names = model->impl.layers()[layer_index]->parameter_names();
  if (gradient_index >= names.size()) return 0;
  return copy_inspection_name(names[gradient_index], out, capacity);
}

static const Tensor *get_layer_tensor(const NN_Model *model, size_t layer_index,
                                      size_t parameter_index, bool gradient) {
  if (!model || layer_index >= model->impl.layers().size()) return nullptr;
  const auto &layer_ptr = model->impl.layers()[layer_index];
  Layer *layer = layer_ptr.get();
  const auto parameters = layer->get_parameters();
  if (parameter_index >= parameters.size()) return nullptr;
  return gradient ? parameters[parameter_index].second : parameters[parameter_index].first;
}

static const float *copy_tensor_metadata(const Tensor *tensor, size_t *count, size_t *shape,
                                         size_t shape_capacity, size_t *rank) {
  if (!tensor) return nullptr;
  if (count) *count = tensor->numel();
  if (rank) *rank = tensor->shape().size();
  if (shape && shape_capacity > 0) {
    const size_t copied = std::min(shape_capacity, tensor->shape().size());
    std::copy_n(tensor->shape().begin(), copied, shape);
  }
  return tensor->data();
}

const float *nn_get_layer_parameter_data(const NN_Model *model, size_t layer_index,
                                         size_t parameter_index, size_t *count, size_t *shape,
                                         size_t shape_capacity, size_t *rank) {
  return copy_tensor_metadata(get_layer_tensor(model, layer_index, parameter_index, false), count,
                              shape, shape_capacity, rank);
}

const float *nn_get_layer_gradient_data(const NN_Model *model, size_t layer_index,
                                        size_t parameter_index, size_t *count, size_t *shape,
                                        size_t shape_capacity, size_t *rank) {
  return copy_tensor_metadata(get_layer_tensor(model, layer_index, parameter_index, true), count,
                              shape, shape_capacity, rank);
}

int nn_get_layer_parameter_stats(const NN_Model *model, size_t layer_index, size_t parameter_index,
                                 float *min_value, float *max_value, float *mean, float *stddev) {
  const Tensor *tensor = get_layer_tensor(model, layer_index, parameter_index, false);
  if (!tensor) return 0;
  return compute_buffer_stats(tensor->data(), tensor->numel(), min_value, max_value, mean, stddev);
}

int nn_get_layer_gradient_stats(const NN_Model *model, size_t layer_index, size_t gradient_index,
                                float *min_value, float *max_value, float *mean, float *stddev) {
  const Tensor *tensor = get_layer_tensor(model, layer_index, gradient_index, true);
  if (!tensor) return 0;
  return compute_buffer_stats(tensor->data(), tensor->numel(), min_value, max_value, mean, stddev);
}

static const TensorView *get_layer_view(const NN_Model *model, size_t layer_index, bool output) {
  if (!model || layer_index >= model->impl.layers().size()) return nullptr;
  Layer *layer = model->impl.layers()[layer_index].get();
  layer->materialize_host_caches();
  static thread_local TensorView view;
  view = output ? layer->output_view() : layer->input_view();
  return &view;
}

static const float *copy_view_metadata(const TensorView *view, size_t *count, size_t *shape,
                                       size_t shape_capacity, size_t *rank) {
  if (!view || !view->data()) return nullptr;
  if (count) *count = view->numel();
  if (rank) *rank = view->shape().size();
  if (shape && shape_capacity > 0) {
    const size_t copied = std::min(shape_capacity, view->shape().size());
    std::copy_n(view->shape().begin(), copied, shape);
  }
  return view->data();
}

const float *nn_get_layer_input_data(const NN_Model *model, size_t layer_index, size_t *count,
                                     size_t *shape, size_t shape_capacity, size_t *rank) {
  return copy_view_metadata(get_layer_view(model, layer_index, false), count, shape, shape_capacity,
                            rank);
}

const float *nn_get_layer_output_data(const NN_Model *model, size_t layer_index, size_t *count,
                                      size_t *shape, size_t shape_capacity, size_t *rank) {
  return copy_view_metadata(get_layer_view(model, layer_index, true), count, shape, shape_capacity,
                            rank);
}

static int copy_view_stats(const NN_Model *model, size_t layer_index, bool output, float *min_value,
                           float *max_value, float *mean, float *stddev) {
  const TensorView *view = get_layer_view(model, layer_index, output);
  if (!view || !view->data()) return 0;
  return compute_buffer_stats(view->data(), view->numel(), min_value, max_value, mean, stddev);
}

int nn_get_layer_input_stats(const NN_Model *model, size_t layer_index, float *min_value,
                             float *max_value, float *mean, float *stddev) {
  return copy_view_stats(model, layer_index, false, min_value, max_value, mean, stddev);
}

int nn_get_layer_output_stats(const NN_Model *model, size_t layer_index, float *min_value,
                              float *max_value, float *mean, float *stddev) {
  return copy_view_stats(model, layer_index, true, min_value, max_value, mean, stddev);
}

size_t nn_get_parameter_count(const NN_Model *model) {
  if (!model) return 0;
  size_t count = 0;
  for (const auto &layer_ptr : const_cast<Model &>(model->impl).layers()) {
    Layer *layer = layer_ptr.get();
    for (const auto &[parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      if (parameter) count += parameter->numel();
    }
  }
  return count;
}

int nn_export_parameters(const NN_Model *model, float *out, size_t count) {
  if (!model || !out || count != nn_get_parameter_count(model)) return 0;
  size_t offset = 0;
  for (const auto &layer_ptr : const_cast<Model &>(model->impl).layers()) {
    Layer *layer = layer_ptr.get();
    for (const auto &[parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      if (!parameter) continue;
      std::copy(parameter->data(), parameter->data() + parameter->numel(), out + offset);
      offset += parameter->numel();
    }
  }
  return 1;
}

int nn_import_parameters(NN_Model *model, const float *data, size_t count) {
  if (!model || !data || count != nn_get_parameter_count(model)) return 0;
  size_t offset = 0;
  for (const auto &layer_ptr : model->impl.layers()) {
    Layer *layer = layer_ptr.get();
    for (const auto &[parameter, gradient] : layer->get_parameters()) {
      (void)gradient;
      if (!parameter) continue;
      std::copy(data + offset, data + offset + parameter->numel(), parameter->data());
      offset += parameter->numel();
    }
  }
  return 1;
}

void nn_reset_parameters(NN_Model *model) {
  if (model) model->impl.reset_parameters();
}

int nn_save_model(const NN_Model *model, const char *path) {
  nn_clear_last_error();
  if (!model || !path || !*path) {
    set_error("Model and path are required");
    return 0;
  }
  try {
    nnw::serialization::save(model->impl, model->input_shape, path);
    return 1;
  } catch (const std::exception &e) {
    set_error(e.what());
    return 0;
  }
}

NN_Model *nn_load_model(const char *path) {
  nn_clear_last_error();
  if (!path || !*path) {
    set_error("Model path is required");
    return nullptr;
  }

  try {
    std::vector<size_t> shape;
    auto native = nnw::serialization::load(path, shape);
    auto model = std::make_unique<NN_Model>();
    model->input_shape = shape;
    model->input_dim = nnw::feature_count(shape);
    model->output_dim =
        native->layers().empty() ? 0 : nnw::feature_count(native->infer_output_shape(shape));
    model->impl = std::move(*native);
    return model.release();
  } catch (const std::exception &e) {
    set_error(e.what());
    return nullptr;
  }
}

void *nn_model_get_internal(NN_Model *model) { return model ? &model->impl : nullptr; }

void nn_trainer_set_lr_schedule(NN_Trainer *trainer, NNW_LRSchedule schedule,
                                float min_learning_rate) {
  nn_clear_last_error();
  if (!trainer || !trainer->impl) {
    set_error("Trainer is null");
    return;
  }
  if (!std::isfinite(min_learning_rate) || min_learning_rate < 0.0f) {
    set_error("Minimum learning rate must be finite and non-negative");
    return;
  }
  trainer->impl->set_lr_schedule(static_cast<LRScheduleType>(schedule), min_learning_rate);
}

// Trainer
NN_Trainer *nn_create_trainer(NN_Model *model, NNW_Optimizer opt, NNW_Loss loss,
                              const NN_TrainerConfig *cfg) {
  nn_clear_last_error();
  if (!model || model->output_dim == 0) {
    set_error("Trainer requires a valid model with an output layer");
    return nullptr;
  }
  const float learning_rate = cfg ? cfg->learning_rate : 1e-3f;
  if (!std::isfinite(learning_rate) || learning_rate <= 0.0f) {
    set_error("Learning rate must be greater than zero");
    return nullptr;
  }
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
    NN_Trainer *trainer = new NN_Trainer();
    trainer->optimizer = std::move(optimizer);
    trainer->loss = std::move(lossfn);
    trainer->model = model;
    trainer->impl = std::make_unique<Trainer>(&model->impl, trainer->loss.get(),
                                              trainer->optimizer.get(), tcfg);
    return trainer;
  } catch (const std::exception &e) {
    set_error(e.what());
    return nullptr;
  }
}

void nn_free_trainer(NN_Trainer *trainer) { delete trainer; }

void nn_trainer_set_callback(NN_Trainer *trainer, NN_TrainCallback callback, void *user_data) {
  if (!trainer || !trainer->impl) return;
  trainer->callback = callback;
  trainer->callback_user_data = user_data;
  trainer->impl->on_update([trainer](const TrainingUpdate &update) {
    if (trainer->callback)
      trainer->callback(update.loss, update.epoch, update.step, trainer->model,
                        trainer->callback_user_data);
  });
}

float nn_train_fit(NN_Trainer *trainer, const float *x, size_t n_samples, size_t x_dim,
                   const float *y, size_t y_dim) {
  nn_clear_last_error();
  if (!trainer || !trainer->impl || !x || !y || n_samples == 0 || x_dim == 0 || y_dim == 0) {
    set_error("Invalid trainer, data pointer, sample count, or dimension");
    return 0.0f;
  }
  try {
    if (x_dim != trainer->model->input_dim || y_dim != trainer->model->output_dim)
      throw std::invalid_argument("Training dimensions do not match model");
    return trainer->impl->train_epochs(x, batch_shape(*trainer->model, n_samples), y,
                                       {n_samples, y_dim});
  } catch (const std::exception &e) {
    set_error(e.what());
    return 0.0f;
  }
}

void nn_predict(const NN_Model *model, const float *x, size_t n_samples, size_t x_dim, float *out,
                size_t y_dim) {
  nn_clear_last_error();
  if (!model || !x || !out || n_samples == 0 || x_dim != model->input_dim ||
      y_dim != model->output_dim || model->output_dim == 0) {
    set_error("Invalid prediction arguments or model dimensions");
    return;
  }
  try {
    Tensor batch_input(batch_shape(*model, n_samples));
    std::memcpy(batch_input.data(), x, sizeof(float) * n_samples * x_dim);
    Tensor batch_output = const_cast<Model &>(model->impl).forward(batch_input);
    if (batch_output.numel() != n_samples * y_dim) {
      set_error("Model output size does not match requested output dimensions");
      return;
    }
    std::memcpy(out, batch_output.data(), sizeof(float) * n_samples * y_dim);
  } catch (const std::exception &e) {
    set_error(e.what());
  }
}
