#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nnw {

// Model shapes describe one sample; the batch axis is supplied at execution time.
inline size_t feature_count(const std::vector<size_t> &shape) {
  if (shape.empty())
    throw std::invalid_argument("Model input shape cannot be empty");
  size_t count = 1;
  for (size_t dimension : shape) {
    if (dimension == 0)
      throw std::invalid_argument("Model shape dimensions must be positive");
    if (count > std::numeric_limits<size_t>::max() / dimension)
      throw std::length_error("Model shape overflows size_t");
    count *= dimension;
  }
  return count;
}

} // namespace nnw
