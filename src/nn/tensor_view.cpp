#include "nn/tensor_view.h"

#include <stdexcept>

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

float& TensorView::operator[](std::size_t index) {
  if (!m_data || index >= m_numel) throw std::out_of_range("TensorView index out of bounds");
  return m_data[index];
}

const float& TensorView::operator[](std::size_t index) const {
  if (index >= m_numel) throw std::out_of_range("TensorView index out of bounds");
  return m_const_data[index];
}
