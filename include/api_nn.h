#pragma once

#include <stddef.h>

#define API

#ifdef __cplusplus
extern "C" {
#endif
  // Opaque handlers
  typedef struct NN_Model NN_Model;
  typedef struct NN_Trainer NN_Trainer;

  // Public Type
  // Shared public configuration types used by neural networks and RL.
  typedef enum {
    NNW_ACT_LINEAR = 0,
    NNW_ACT_RELU = 1,
    NNW_ACT_SIGMOID = 2,
    NNW_ACT_TANH = 3,
    NNW_ACT_SOFTMAX = 4
  } NNW_Activation;
  typedef enum {
    NNW_OPT_SGD = 0,
    NNW_OPT_ADAMW = 1
  } NNW_Optimizer;
  typedef enum {
    NNW_LOSS_MSE = 0,
    NNW_LOSS_BINARY_CROSS_ENTROPY = 1
  } NNW_Loss;


  // Trainer config (C struct)
  typedef struct {
    size_t epochs;
    size_t batch_size;
    int shuffle; // 0=false, non-zero=true
    float learning_rate;
  } NN_TrainerConfig; 

  typedef void (*NN_TrainCallback)(float loss, size_t epoch, size_t step,
                                   NN_Model* model, void* user_data);

  // Model
  API NN_Model* nn_create_model(size_t input_dim);
  // Shape excludes batch; spatial input uses [channels, height, width].
  API NN_Model* nn_create_model_with_shape(const size_t* shape, size_t rank);
  API void nn_add_conv2d(NN_Model* model, size_t filters, size_t kernel_height,
                         size_t kernel_width, size_t stride_height, size_t stride_width,
                         size_t padding_height, size_t padding_width, NNW_Activation act);
  API void nn_add_max_pool2d(NN_Model* model, size_t kernel_height, size_t kernel_width,
                             size_t stride_height, size_t stride_width);
  API void nn_add_flatten(NN_Model* model);
  API void nn_free_model(NN_Model* model);
  API void nn_add_dense(NN_Model* model, size_t units, NNW_Activation act);
  API const char* nn_get_last_error(void);
  API void nn_clear_last_error(void);

  // Optional GPU acceleration (needs a build with NNW_ENABLE_WEBGPU=ON and a real GPU).
  // Initialise the GPU and report whether it is usable. Natively this happens lazily and
  // nn_gpu_available() is enough; in WebAssembly the browser's adapter and device requests are
  // asynchronous, so call this (an async export there) once before using the GPU.
  API int nn_gpu_init(void);
  // WebAssembly only (no-op elsewhere): allow the module to suspend while it waits for the GPU.
  // JavaScript sets it around the async exports (nn_predict, nn_train_fit, rl_ppo_*,
  // nn_materialize, nn_gpu_init); while it is off everything runs on the CPU and cannot trap.
  API void nn_gpu_set_blocking(int allowed);
  // Copy activations kept on the GPU back to the host so layer inspection sees them.
  API void nn_materialize(NN_Model *model);
  API int nn_gpu_available(void);
  API int nn_gpu_enabled(void);
  API void nn_gpu_set_enabled(int enabled);
  API const char* nn_gpu_device_name(void);  // empty string when unavailable

  API size_t nn_get_input_dim(const NN_Model* model);
  // Writes up to `capacity` input dimensions (excluding batch) and returns the rank.
  API size_t nn_get_input_shape(const NN_Model* model, size_t* out_dims, size_t capacity);
  API size_t nn_get_output_dim(const  NN_Model* model);
  API size_t nn_get_layer_count(const NN_Model* model);
  // Number of parameter tensors owned by a layer (weights, bias, etc.).
  API size_t nn_get_layer_tensor_count(const NN_Model* model, size_t layer_index);
  // Total scalar values across a layer's trainable parameter tensors.
  API size_t nn_get_layer_parameter_count(const NN_Model* model, size_t layer_index);
  // Returns required buffer size including the terminating null byte.
  API size_t nn_get_layer_name(const NN_Model* model, size_t layer_index,
                               char* out, size_t capacity);
  API size_t nn_get_layer_description(const NN_Model* model, size_t layer_index,
                                      char* out, size_t capacity);
  API size_t nn_get_layer_parameter_name(const NN_Model* model, size_t layer_index,
                                         size_t parameter_index, char* out,
                                         size_t capacity);
  API size_t nn_get_layer_gradient_name(const NN_Model* model, size_t layer_index,
                                        size_t gradient_index, char* out,
                                        size_t capacity);
  // Returned data belongs to the model and must not be freed. It remains valid
  // until the model is modified or destroyed. Shape data is copied to `shape`.
  API const float* nn_get_layer_parameter_data(const NN_Model* model,
                                                size_t layer_index,
                                                size_t parameter_index,
                                                size_t* count,
                                                size_t* shape,
                                                size_t shape_capacity,
                                                size_t* rank);
  API const float* nn_get_layer_gradient_data(const NN_Model* model,
                                              size_t layer_index,
                                              size_t parameter_index,
                                              size_t* count,
                                              size_t* shape,
                                              size_t shape_capacity,
                                              size_t* rank);
  API int nn_get_layer_parameter_stats(const NN_Model* model, size_t layer_index,
                                       size_t parameter_index, float* min_value,
                                       float* max_value, float* mean,
                                       float* stddev);
  API int nn_get_layer_gradient_stats(const NN_Model* model, size_t layer_index,
                                      size_t gradient_index, float* min_value,
                                      float* max_value, float* mean,
                                      float* stddev);
  API const float* nn_get_layer_input_data(const NN_Model* model,
                                            size_t layer_index, size_t* count,
                                            size_t* shape, size_t shape_capacity,
                                            size_t* rank);
  API const float* nn_get_layer_output_data(const NN_Model* model,
                                             size_t layer_index, size_t* count,
                                             size_t* shape, size_t shape_capacity,
                                             size_t* rank);
  API int nn_get_layer_input_stats(const NN_Model* model, size_t layer_index,
                                   float* min_value, float* max_value,
                                   float* mean, float* stddev);
  API int nn_get_layer_output_stats(const NN_Model* model, size_t layer_index,
                                    float* min_value, float* max_value,
                                    float* mean, float* stddev);

  // Flat model-parameter serialization. The architecture must be constructed
  // before import; import fails when the parameter count does not match.
  API size_t nn_get_parameter_count(const NN_Model* model);
  API int nn_export_parameters(const NN_Model* model, float* out, size_t count);
  API int nn_import_parameters(NN_Model* model, const float* data, size_t count);
  API void nn_reset_parameters(NN_Model* model);
  API int nn_save_model(const NN_Model* model, const char* path);
  API NN_Model* nn_load_model(const char* path);

  API void* nn_model_get_internal(NN_Model* model);

  // Trainer
  API NN_Trainer* nn_create_trainer(NN_Model* model, NNW_Optimizer opt, NNW_Loss loss, const NN_TrainerConfig* cfg);
  API void nn_free_trainer(NN_Trainer* trainer);
  API void nn_trainer_set_callback(NN_Trainer* trainer,
                                   NN_TrainCallback callback,
                                   void* user_data);

  API float nn_train_fit(NN_Trainer* trainer, const float* x, size_t n_samples, size_t x_dim, const float* y, size_t y_dim);
  API void nn_predict(const NN_Model* model, const float* x, size_t n_samples, size_t x_dim, float* out, size_t y_dim);

#ifdef __cplusplus
}
#endif
