#pragma once

#include "nn/model.h"
#include <memory>
#include <string>

namespace nnw::serialization {
void save(const Model &model, const std::vector<size_t> &input_shape, const std::string &path);
std::unique_ptr<Model> load(const std::string &path, std::vector<size_t> &input_shape);
// Compatibility entry points for vector-input, dense-only consumers.
void save(const Model &model, size_t input_dim, const std::string &path);
std::unique_ptr<Model> load(const std::string &path, size_t &input_dim);
} // namespace nnw::serialization
