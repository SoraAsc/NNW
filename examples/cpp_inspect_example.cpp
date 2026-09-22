#include "nnw/nnw.h"

#include <iostream>

int main() {
  // Advanced construction: the user controls each layer explicitly.
  nnw::Model model(2);
  model.add_dense(4, nnw::ActivationType::RELU)
       .add_dense(1, nnw::ActivationType::SIGMOID);

  model.compile(nnw::AdamW{0.03f},
                nnw::BinaryCrossEntropy{},
                nnw::FitOptions{500, 4, true});

  nnw::Tensor inputs({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
  nnw::Tensor targets({0, 1, 1, 0}, {4, 1});

  model.on_update([](const TrainingUpdate& update) {
    if (update.epoch == 1 || update.epoch % 100 == 0)
      std::cout << "epoch=" << update.epoch
                << " loss=" << update.loss << '\n';
  });

  const float loss = model.fit(inputs, targets);
  const nnw::Tensor predictions = model.predict(inputs);
  const nnw::ModelInfo info = model.inspect();

  std::cout << "Final loss: " << loss << '\n'
            << "Layers: " << info.layers.size() << '\n'
            << "Parameters: " << info.total_parameters << '\n'
            << "Predictions:\n";
  for (size_t i = 0; i < predictions.numel(); ++i)
    std::cout << "  " << predictions.data()[i] << '\n';
}
