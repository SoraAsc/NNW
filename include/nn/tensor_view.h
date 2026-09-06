#pragma once

#include <cstddef>
#include <vector>

// Non-owning view over contiguous Tensor storage.
// The referenced Tensor must outlive the view.
class TensorView {
public:
  TensorView() = default;

  float* data();
  const float* data() const;
  const std::vector<std::size_t>& shape() const;
  std::size_t numel() const;

  TensorView subview(std::size_t offset,
                     const std::vector<std::size_t>& shape) const;
  TensorView reshape(const std::vector<std::size_t>& shape) const;
  TensorView row_view(std::size_t row) const;

  float& operator[](std::size_t index);
  const float& operator[](std::size_t index) const;
  float& at(const std::vector<std::size_t>& indices);
  const float& at(const std::vector<std::size_t>& indices) const;

private:
  friend class Tensor;
  TensorView(float* data, const std::vector<std::size_t>& shape,
             std::size_t numel);
  TensorView(const float* data, const std::vector<std::size_t>& shape,
             std::size_t numel);

  float* m_data = nullptr;
  const float* m_const_data = nullptr;
  std::vector<std::size_t> m_shape;
  std::size_t m_numel = 0;
};
