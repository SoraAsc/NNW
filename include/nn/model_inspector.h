#pragma once

#include "nn/tensor_view.h"
#include <cstddef>
#include <string>
#include <vector>

struct TensorStats {
  std::size_t count = 0;
  float min = 0.0f;
  float max = 0.0f;
  float mean = 0.0f;
  float stddev = 0.0f;
};

struct LayerInfo {
  std::string name;
  std::string description;
  std::vector<std::string> parameter_names;
  std::size_t parameter_count = 0;
};

struct ModelInfo {
  std::vector<LayerInfo> layers;
  std::size_t total_parameters = 0;
};

struct LayerState {
  LayerInfo info;
  std::vector<std::string> parameter_names;
  std::vector<std::string> gradient_names;
  std::vector<TensorView> parameters;
  std::vector<TensorView> gradients;
  std::vector<TensorStats> parameter_stats;
  std::vector<TensorStats> gradient_stats;
};

struct ModelState {
  std::vector<LayerState> layers;
  std::size_t total_parameters = 0;
};
