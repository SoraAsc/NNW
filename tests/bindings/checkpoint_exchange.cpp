#include "api_nn.h"
#include "api_q_learning.h"
#include "nnw/nnw.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  try {
    const std::filesystem::path source(argv[1]), destination(argv[2]);
    std::filesystem::create_directories(destination);
    nnw::Tensor inputs({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
    nnw::Tensor targets({0, 1, 1, 0}, {4, 1});
    for (const std::string name : {"model", "actor", "critic"}) {
      const std::string path = (source / (name + ".nnw")).string();
      auto model = nnw::Model::load(path);
      auto predictions = model.predict(inputs);
      std::unique_ptr<NN_Model, decltype(&nn_free_model)> c_model(nn_load_model(path.c_str()),
                                                                  nn_free_model);
      if (!c_model)
        throw std::runtime_error(nn_get_last_error());
      float c_predictions[4]{};
      nn_predict(c_model.get(), inputs.data(), 4, 2, c_predictions, 1);
      std::ifstream expected(source / (name + "-predictions.txt"));
      for (size_t i = 0; i < 4; ++i) {
        float value;
        if (!(expected >> value) || std::abs(predictions.data()[i] - value) > 1e-6f ||
            std::abs(c_predictions[i] - value) > 1e-6f)
          throw std::runtime_error("C/C++ checkpoint predictions do not match");
      }
      if (name == "model") {
        model.compile(nnw::SGD{0.01f}, nnw::MSE{}, nnw::FitOptions{1, 4, false});
        model.fit(inputs, targets);
      }
      model.save((destination / (name + ".nnw")).string());
      predictions = model.predict(inputs);
      std::ofstream output(destination / (name + "-predictions.txt"));
      output << std::setprecision(9);
      for (size_t i = 0; i < 4; ++i)
        output << predictions.data()[i] << '\n';
    }
    auto cnn = nnw::Model::load((source / "cnn.nnw").string());
    nnw::Tensor pixels(std::vector<float>(72, 1.0f), {2, 1, 6, 6});
    auto prediction = cnn.predict(pixels);
    std::ifstream reference(source / "cnn-predictions.txt");
    for (size_t i = 0; i < 2; ++i) {
      float value;
      if (!(reference >> value) || std::abs(prediction.data()[i] - value) > 1e-6f)
        throw std::runtime_error("CNN checkpoint predictions changed");
    }
    cnn.save((destination / "cnn.nnw").string());
    std::filesystem::copy_file(source / "cnn-predictions.txt", destination / "cnn-predictions.txt");
    std::unique_ptr<RL_Agent, decltype(&rl_free_agent)> agent(
        rl_load_agent((source / "agent.nnw").string().c_str()), rl_free_agent);
    std::unique_ptr<RL_QTable, decltype(&rl_free_qtable)> table(
        rl_qtable_load((source / "table.nnw").string().c_str()), rl_free_qtable);
    if (!agent || !table)
      throw std::runtime_error(rl_get_last_error());
    float values[6]{};
    if (!rl_export_agent_qtable(agent.get(), values, 6) || values[1] != 1 ||
        std::abs(rl_get_agent_epsilon(agent.get()) - 0.7) > 1e-6 ||
        rl_get_qtable(table.get(), 1, 1) != 3.5f)
      throw std::runtime_error("C checkpoint tabular state does not match");
    if (!rl_save_agent(agent.get(), (destination / "agent.nnw").string().c_str()) ||
        !rl_qtable_save(table.get(), (destination / "table.nnw").string().c_str()))
      throw std::runtime_error(rl_get_last_error());
    std::cout << "C/C++: loaded shared checkpoints, continued training and saved checkpoints\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
