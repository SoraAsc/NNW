#include <iostream>
#include <vector>
#include <memory>

#include "nn/tensor.h"
#include "nn/layers/dense_layer.h"
#include "nn/model.h"
#include "nn/loss/mse_loss.h"
#include "nn/training/optimizer/sgd_optimizer.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/training/trainer.h"

int main() {
  // Tiny network: 2 -> 2 (Tanh) -> 1 (Sigmoid)
  Model model;
  model.add_layer(std::make_unique<DenseLayer>(2, 2, ActivationType::TANH));
  model.add_layer(std::make_unique<DenseLayer>(2, 1, ActivationType::SIGMOID));

  // Loss and optimizer
  MSELoss loss;
  SGD opt(model, 0.5f);
  // AdamW opt(model);
  // Trainer config
  TrainerConfig cfg;
  cfg.epochs = 3000;
  cfg.batch_size = 4;
  cfg.shuffle = true;

  Trainer trainer(&model, &loss, &opt, cfg);

  Tensor X(std::vector<float>{0,0, 0,1, 1,0, 1,1}, {4, 2});
  Tensor Y(std::vector<float>{0,1,1,0}, {4, 1});

  std::cout << "Starting training (XOR)\n";
  trainer.train(X, Y);

  std::cout << "\nFinal Predictions:\n";
  for (size_t i = 0; i < X.shape()[0]; ++i) {
    Tensor sample_batch({1, 2});
    for (size_t j = 0; j < 2; ++j) sample_batch.data()[j] = X.data()[i * 2 + j];
    Tensor out = model.forward(sample_batch);
    float p = out.data()[0];

    std::cout << "X = [" << X.data()[i * 2] << ", " << X.data()[i * 2 + 1]
              << "] -> " << p << " (rounded: " << (p > 0.5f ? 1 : 0) << ")\n";
  }

  return 0;
}
