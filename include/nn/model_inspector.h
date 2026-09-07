#pragma once

#include "nn/tensor_view.h"
#include <cstddef>
#include <string>
#include <vector>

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
};

struct ModelState {
  std::vector<LayerState> layers;
  std::size_t total_parameters = 0;
};
