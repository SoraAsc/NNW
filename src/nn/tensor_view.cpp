#include "nn/tensor_view.h"

#include <stdexcept>
#include <limits>

TensorView::TensorView(float* data, const std::vector<std::size_t>& shape,
                       std::size_t numel)
    : m_data(data), m_const_data(data), m_shape(shape), m_numel(numel) {}

TensorView::TensorView(const float* data, const std::vector<std::size_t>& shape,
                       std::size_t numel)
    : m_const_data(data), m_shape(shape), m_numel(numel) {}

float* TensorView::data() {
  if (!m_data) throw std::runtime_error("TensorView is read-only");
  return m_data;
}

const float* TensorView::data() const {
  return m_const_data;
}

const std::vector<std::size_t>& TensorView::shape() const {
  return m_shape;
}

std::size_t TensorView::numel() const {
  return m_numel;
}

TensorView TensorView::subview(std::size_t offset,
                               const std::vector<std::size_t>& shape) const {
  std::size_t elements = 1;
  for (std::size_t dimension : shape) {
    if (dimension != 0 && elements > std::numeric_limits<std::size_t>::max() / dimension)
      throw std::length_error("TensorView shape overflows size_t");
    elements *= dimension;
  }
  if (shape.empty() || offset > m_numel || elements > m_numel - offset)
    throw std::invalid_argument("TensorView subview is out of bounds");
  if (m_data) return TensorView(m_data + offset, shape, elements);
  return TensorView(m_const_data + offset, shape, elements);
}

TensorView TensorView::reshape(const std::vector<std::size_t>& shape) const {
  std::size_t elements = 1;
  for (std::size_t dimension : shape) {
    if (dimension != 0 && elements > std::numeric_limits<std::size_t>::max() / dimension)
      throw std::length_error("TensorView shape overflows size_t");
    elements *= dimension;
  }
  if (shape.empty() || elements != m_numel)
    throw std::invalid_argument("TensorView reshape changes the number of elements");
  return subview(0, shape);
}

TensorView TensorView::row_view(std::size_t row) const {
  if (m_shape.empty() || row >= m_shape[0])
    throw std::out_of_range("TensorView row_view index out of bounds");
  const std::size_t row_numel = m_numel / m_shape[0];
  std::vector<std::size_t> row_shape(m_shape.begin() + 1, m_shape.end());
  if (row_shape.empty()) row_shape = {1};
  return subview(row * row_numel, row_shape);
}

float& TensorView::operator[](std::size_t index) {
  if (!m_data || index >= m_numel) throw std::out_of_range("TensorView index out of bounds");
  return m_data[index];
}

const float& TensorView::operator[](std::size_t index) const {
  if (index >= m_numel) throw std::out_of_range("TensorView index out of bounds");
  return m_const_data[index];
}

float& TensorView::at(const std::vector<std::size_t>& indices) {
  if (indices.size() != m_shape.size())
    throw std::invalid_argument("TensorView indices rank does not match shape");
  std::size_t offset = 0;
  for (std::size_t axis = 0; axis < m_shape.size(); ++axis) {
    if (indices[axis] >= m_shape[axis])
      throw std::out_of_range("TensorView index out of bounds");
    offset = offset * m_shape[axis] + indices[axis];
  }
  return (*this)[offset];
}

const float& TensorView::at(const std::vector<std::size_t>& indices) const {
  if (indices.size() != m_shape.size())
    throw std::invalid_argument("TensorView indices rank does not match shape");
  std::size_t offset = 0;
  for (std::size_t axis = 0; axis < m_shape.size(); ++axis) {
    if (indices[axis] >= m_shape[axis])
      throw std::out_of_range("TensorView index out of bounds");
    offset = offset * m_shape[axis] + indices[axis];
  }
  return (*this)[offset];
}
