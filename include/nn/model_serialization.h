#pragma once

#include "nn/model.h"
#include <memory>
#include <string>

namespace nnw::serialization {
void save(const Model& model, size_t input_dim, const std::string& path);
std::unique_ptr<Model> load(const std::string& path, size_t& input_dim);
}
