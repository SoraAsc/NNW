#include "nn/layers/dense_layer.h"
#include "nn/layers/dropout_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/model_serialization.h"
#include "nn/training/optimizer/sgd_optimizer.h"
#include "nn/training/trainer.h"
#include "test_helpers.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

int test_dropout_eval_and_train() {
  int failures = 0;
  DropoutLayer drop(0.5f);

  Tensor input({1, 200});
  input.fill(2.0f);

  // Default (eval mode): identity pass-through.
  Tensor eval_out = drop.forward(input);
  for (size_t i = 0; i < input.numel(); ++i)
    failures += !check_close(eval_out.data()[i], 2.0f, 1e-6f, "Dropout eval is identity");

  // Training mode: inverted dropout scales kept entries by 1/(1-p) = 2 -> values are 0 or 4.
  drop.set_training(true);
  Tensor train_out = drop.forward(input);
  size_t zeros = 0, scaled = 0;
  for (size_t i = 0; i < train_out.numel(); ++i) {
    if (train_out.data()[i] == 0.0f)
      ++zeros;
    else if (std::fabs(train_out.data()[i] - 4.0f) < 1e-5f)
      ++scaled;
  }
  failures += !check_true(zeros + scaled == input.numel(), "Dropout outputs only 0 or scaled");
  failures += !check_true(zeros > 40 && scaled > 40, "Dropout drops roughly half of activations");

  // Backward applies the exact same mask.
  Tensor dy({1, 200});
  dy.fill(1.0f);
  Tensor dx = drop.backward(dy, true);
  for (size_t i = 0; i < dx.numel(); ++i) {
    const float expected = (train_out.data()[i] == 0.0f) ? 0.0f : 2.0f;
    failures += !check_close(dx.data()[i], expected, 1e-6f, "Dropout backward uses same mask");
  }
  return failures;
}

int test_dropout_serialization_roundtrip() {
  int failures = 0;
  Model original;
  original.add_layer(std::make_unique<DenseLayer>(4, 6, ActivationType::RELU));
  original.add_layer(std::make_unique<DropoutLayer>(0.3f));
  original.add_layer(std::make_unique<DenseLayer>(6, 2, ActivationType::LINEAR));

  Tensor input(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f}, {1, 4});
  Tensor expected = original.forward(input);

  const std::string path = "nnw_dropout_roundtrip.nnw";
  nnw::serialization::save(original, std::vector<size_t>{4}, path);
  std::vector<size_t> shape;
  auto loaded = nnw::serialization::load(path, shape);
  std::remove(path.c_str());

  Tensor actual = loaded->forward(input);
  for (size_t i = 0; i < expected.numel(); ++i)
    failures += !check_close(actual.data()[i], expected.data()[i], 1e-6f,
                             "Dropout serialized predictions match");
  return failures;
}

int test_lr_schedulers() {
  int failures = 0;
  Tensor x(std::vector<float>{0.5f, -0.5f, 1.0f, 0.2f}, {2, 2});
  Tensor y(std::vector<float>{1.0f, 0.0f}, {2, 1});

  // Linear decay: 0.1 -> 0.01 over 5 epochs.
  {
    Model model;
    model.add_layer(std::make_unique<DenseLayer>(2, 1, ActivationType::LINEAR));
    MSELoss loss;
    SGD opt(model, 0.1f);
    TrainerConfig cfg;
    cfg.epochs = 5;
    cfg.batch_size = 2;
    cfg.shuffle = false;
    cfg.lr_schedule = LRScheduleType::LINEAR;
    cfg.min_learning_rate = 0.01f;
    Trainer trainer(&model, &loss, &opt, cfg);
    trainer.train_epochs(x, y);
    failures += !check_close(opt.learning_rate(), 0.01f, 1e-6f, "Linear LR reaches min_lr");
  }

  // Cosine decay: 0.1 -> 0.005 over 5 epochs.
  {
    Model model;
    model.add_layer(std::make_unique<DenseLayer>(2, 1, ActivationType::LINEAR));
    MSELoss loss;
    SGD opt(model, 0.1f);
    TrainerConfig cfg;
    cfg.epochs = 5;
    cfg.batch_size = 2;
    cfg.shuffle = false;
    cfg.lr_schedule = LRScheduleType::COSINE;
    cfg.min_learning_rate = 0.005f;
    Trainer trainer(&model, &loss, &opt, cfg);
    trainer.train_epochs(x, y);
    failures += !check_close(opt.learning_rate(), 0.005f, 1e-6f, "Cosine LR reaches min_lr");
  }
  return failures;
}

} // namespace

int main() {
  int failures = 0;
  failures += test_dropout_eval_and_train();
  failures += test_dropout_serialization_roundtrip();
  failures += test_lr_schedulers();
  return finish_tests(failures);
}
