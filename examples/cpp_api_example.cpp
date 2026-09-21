#include "nnw/nnw.h"

#include <iostream>

int main() {
  auto model = nnw::sequential()
      .input(2)
      .dense(4, nnw::ActivationType::TANH)
      .dense(1, nnw::ActivationType::SIGMOID)
      .build();

  model.compile(nnw::AdamW{0.03f},
                nnw::BinaryCrossEntropy{},
                nnw::FitOptions{500, 4, true});

  nnw::Tensor inputs({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
  nnw::Tensor targets({0, 1, 1, 0}, {4, 1});

  const float loss = model.fit(inputs, targets);
  const nnw::Tensor predictions = model.predict(inputs);

  std::cout << "Final loss: " << loss << "\nPredictions:\n";
  for (size_t i = 0; i < predictions.numel(); ++i)
    std::cout << "  " << predictions.data()[i] << '\n';
}
