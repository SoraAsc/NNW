#include "api_ppo.h"
#include "test_helpers.h"
#include <cmath>

int main() {
  int failures = 0;

  NN_Model *actor = nn_create_model(4);
  NN_Model *critic = nn_create_model(4);
  failures += !(actor != nullptr && critic != nullptr);
  nn_add_dense(actor, 8, NNW_ACT_TANH);
  nn_add_dense(actor, 2, NNW_ACT_LINEAR);
  nn_add_dense(critic, 8, NNW_ACT_TANH);
  nn_add_dense(critic, 1, NNW_ACT_LINEAR);

  RL_PPOAgent *agent =
      rl_ppo_create_agent(actor, critic, RL_ACTION_DISCRETE, nullptr, 0, NNW_OPT_ADAMW, 2, 4,
                          0.001f, 0.99f, 0.95f, 0.2f, 0.5f, 0.01f, 0.5f, 2, 2);
  failures += !(agent != nullptr);
  failures += !(rl_ppo_get_training(agent) == 1);
  float states[] = {0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
  float actions[2] = {};
  float log_probs[2] = {};
  float values[2] = {};
  rl_ppo_collect_step(agent, states, 2, actions, log_probs, values);
  for (size_t i = 0; i < 2; ++i) {
    failures += !(actions[i] == 0.0f || actions[i] == 1.0f);
    failures += !std::isfinite(log_probs[i]);
    failures += !std::isfinite(values[i]);
  }
  float rewards[] = {1.0f, 0.5f};
  float terminals[] = {0.0f, 1.0f};
  rl_ppo_store_transition(agent, states, 2, actions, log_probs, rewards, terminals, values);
  rl_ppo_store_transition(agent, states, 2, actions, log_probs, rewards, terminals, values);
  float next_values[] = {0.0f, 0.0f};
  float next_terminals[] = {1.0f, 1.0f};
  rl_ppo_train(agent, next_values, 2, next_terminals);
  failures += !(rl_ppo_get_learning_rate(agent) == 0.001f);
  rl_ppo_set_learning_rate(agent, 0.0005f);
  failures += !(rl_ppo_get_learning_rate(agent) == 0.0005f);
  rl_ppo_set_learning_rate(agent, -1.0f); // rejected, the rate stays
  failures += !(rl_ppo_get_learning_rate(agent) == 0.0005f);
  failures += !(rl_ppo_get_last_error() != nullptr && rl_ppo_get_last_error()[0] != '\0');
  rl_ppo_set_training(agent, 0);
  failures += !(rl_ppo_get_training(agent) == 0);
  rl_ppo_free_agent(agent);

  // The PPO agent borrows the models; invalid-configuration checks use a
  // separate pair so this test remains safe if ownership changes later.
  NN_Model *invalid_actor = nn_create_model(4);
  NN_Model *invalid_critic = nn_create_model(4);
  nn_add_dense(invalid_actor, 2, NNW_ACT_LINEAR);
  nn_add_dense(invalid_critic, 1, NNW_ACT_LINEAR);
  RL_PPOAgent *invalid = rl_ppo_create_agent(invalid_actor, invalid_critic, RL_ACTION_DISCRETE,
                                             nullptr, 0, static_cast<NNW_Optimizer>(99), 2, 4,
                                             0.001f, 0.99f, 0.95f, 0.2f, 0.5f, 0.01f, 0.5f, 2, 2);
  failures += !(invalid == nullptr);

  RL_PPOAgent *invalid_sizes =
      rl_ppo_create_agent(invalid_actor, invalid_critic, RL_ACTION_MULTIDISCRETE, nullptr, 0,
                          NNW_OPT_SGD, 2, 4, 0.001f, 0.99f, 0.95f, 0.2f, 0.5f, 0.01f, 0.5f, 2, 2);
  failures += !(invalid_sizes == nullptr);

  rl_ppo_free_agent(nullptr);
  nn_free_model(actor);
  nn_free_model(critic);
  nn_free_model(invalid_actor);
  nn_free_model(invalid_critic);
  return finish_tests(failures);
}
