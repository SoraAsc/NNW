#include "nn/layers/dense_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/training/optimizer/sgd_optimizer.h"

#include <chrono>
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
  int iterations = 100;
  if (argc > 2) {
    std::cerr << "Usage: nn_training_benchmark [iterations]\n";
    return 1;
  }
  if (argc == 2) {
    char* end = nullptr;
    const long parsed = std::strtol(argv[1], &end, 10);
    if (*argv[1] == '\0' || *end != '\0' || parsed <= 0 || parsed > 1000000L) {
      std::cerr << "Iterations must be an integer between 1 and 1000000\n";
      return 1;
    }
    iterations = static_cast<int>(parsed);
  }

  constexpr size_t batch_size = 256;
  constexpr size_t input_size = 32;
  constexpr size_t hidden_size = 64;
  constexpr size_t output_size = 16;
  Tensor inputs({batch_size, input_size});
  Tensor targets({batch_size, output_size});
  inputs.fill(0.25f);
  targets.fill(0.5f);

  Model model;
  model.add_layer(std::make_unique<DenseLayer>(input_size, hidden_size, ActivationType::RELU));
  model.add_layer(std::make_unique<DenseLayer>(hidden_size, output_size, ActivationType::LINEAR));
  MSELoss loss;
  SGD optimizer(model, 0.001f);

  volatile float checksum = 0.0f;
  const auto start = std::chrono::steady_clock::now();
  for (int iteration = 0; iteration < iterations; ++iteration) {
    optimizer.zero_grad();
    Tensor predictions = model.forward(inputs);
    checksum += loss.forward(predictions, targets);
    model.backward(loss.backward(predictions, targets));
    optimizer.step();
  }
  const auto end = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
  const double samples = static_cast<double>(batch_size) * iterations;
  std::cout << "NNW training benchmark (" << iterations << " iterations, SIMD=";
#if defined(NNW_ENABLE_SIMD)
  std::cout << "ON";
#else
  std::cout << "OFF";
#endif
  std::cout << ")\n"
            << "backend=cpu operation=dense_train_step batch=" << batch_size
            << " input=" << input_size << " hidden=" << hidden_size
            << " output=" << output_size << " samples_per_second="
            << (samples / (elapsed_ms / 1000.0)) << " time_ms=" << elapsed_ms
            << " checksum=" << checksum << '\n';
}
