#include "rl/tabular/q_learning_agent.h"
#include "rl/tabular/q_table.h"
#include "test_helpers.h"

#include <chrono>
#include <cstdio>
#include <string>

int main() {
  int failures = 0;
  QTable table(3, 2);
  table.set(1, 0, 4.5f);
  failures += !check_close(table.get(1, 0), 4.5f, 1e-6f, "QTable set/get");
  failures += !(table.get_states_num() == 3 && table.get_actions_num() == 2);
  failures += !table.is_valid_index(2, 1);
  failures += table.is_valid_index(3, 0);

  const std::string path =
      "nnw_qtable_test_" +
      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin";
  failures += !table.save(path);
  QTable loaded(1, 1);
  failures += !loaded.load(path);
  failures += !check_close(loaded.get(1, 0), 4.5f, 1e-6f, "QTable serialization");
  std::remove(path.c_str());

  QLearningAgent agent(2, 2, 0.5f, 0.9f);
  agent.set_epsilon(0.0f);
  agent.get_qtable()->set(0, 1, 2.0f);
  failures += !(agent.choose_action(0) == 1);
  agent.update(0, 0, 1.0f, 1, true);
  failures +=
      !check_close(agent.get_qtable()->get(0, 0), 0.5f, 1e-6f, "Q-learning terminal update");

  agent.set_training(false);
  agent.update(0, 0, 100.0f, 1, true);
  failures +=
      !check_close(agent.get_qtable()->get(0, 0), 0.5f, 1e-6f, "Q-learning evaluation mode");
  return finish_tests(failures);
}
