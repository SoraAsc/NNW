#include "api_ppo.h"

#include "nn/model.h"
#include "nn/tensor.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nn/training/optimizer/optimizer.h"
#include "rl/policy_gradient/ppo/actor_critic_policy.h"
#include "rl/policy_gradient/ppo/ppo_agent.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {
thread_local std::string g_ppo_last_error;
void set_ppo_error(const char *message) {
  g_ppo_last_error = message ? message : "Unknown PPO error";
}
} // namespace

const char *rl_ppo_get_last_error(void) { return g_ppo_last_error.c_str(); }
void rl_ppo_clear_last_error(void) { g_ppo_last_error.clear(); }

struct RL_PPOAgent {
  NN_Model *actor_model = nullptr;
  NN_Model *critic_model = nullptr;
  std::unique_ptr<ActorCriticPolicy> policy;
  std::unique_ptr<Optimizer> actor_optimizer;
  std::unique_ptr<Optimizer> critic_optimizer;
  std::unique_ptr<PPOAgent> impl;
  RL_PPOUpdateCallback callback = nullptr;
  void *callback_user_data = nullptr;

  size_t state_dim = 0;
  size_t actor_output_dim = 0;
  size_t action_dim = 0;
  RL_ActionSpaceType action_space = RL_ACTION_DISCRETE;
  std::vector<size_t> discrete_sizes;
};

namespace {

Tensor make_state_tensor(const float *states, size_t batch_size, size_t state_dim) {
  std::vector<float> values(states, states + batch_size * state_dim);
  return Tensor(values, {batch_size, state_dim});
}

Tensor make_vector_tensor(const float *values, size_t count) {
  std::vector<float> data(values, values + count);
  return Tensor(data, {count});
}

Tensor make_matrix_tensor(const float *values, size_t rows, size_t cols) {
  std::vector<float> data(values, values + rows * cols);
  return Tensor(data, {rows, cols});
}

std::unique_ptr<Optimizer> make_ppo_optimizer(Model &model, NNW_Optimizer optimizer_type,
                                              float learning_rate) {
  // PPO performs better without weight decay shrinking policy/value heads across rollouts.
  if (static_cast<OptimizerType>(optimizer_type) == OptimizerType::ADAMW) {
    return std::make_unique<AdamW>(model, learning_rate, 0.9f, 0.999f, 1e-5f, 0.0f);
  }
  return create_optimizer(model, static_cast<OptimizerType>(optimizer_type), learning_rate);
}

} // namespace

RL_PPOAgent *rl_ppo_create_agent(NN_Model *actor_model, NN_Model *critic_model,
                                 RL_ActionSpaceType action_space, const size_t *action_sizes,
                                 size_t action_sizes_count, NNW_Optimizer optimizer_type,
                                 size_t num_envs, size_t rollout_steps, float learning_rate,
                                 float gamma, float gae_lambda, float clip_range,
                                 float value_loss_coef, float entropy_coef, float max_grad_norm,
                                 size_t epochs, size_t minibatch_size) {
  rl_ppo_clear_last_error();
  if (!actor_model || !critic_model) {
    set_ppo_error("PPO actor and critic models are required");
    return nullptr;
  }
  if (nn_get_input_dim(actor_model) == 0 ||
      nn_get_input_dim(actor_model) != nn_get_input_dim(critic_model) ||
      nn_get_output_dim(actor_model) == 0 || nn_get_output_dim(critic_model) == 0) {
    set_ppo_error("Actor and critic must have matching non-zero input "
                  "dimensions and output layers");
    return nullptr;
  }

  if (num_envs == 0 || rollout_steps == 0 || epochs == 0 || minibatch_size == 0 ||
      minibatch_size > num_envs * rollout_steps) {
    set_ppo_error("PPO environment, rollout, epoch, and minibatch sizes must "
                  "be positive");
    return nullptr;
  }
  if (!std::isfinite(learning_rate) || learning_rate <= 0 || !std::isfinite(gamma) || gamma < 0 ||
      gamma > 1 || !std::isfinite(gae_lambda) || gae_lambda < 0 || gae_lambda > 1 ||
      !std::isfinite(clip_range) || clip_range <= 0 || !std::isfinite(value_loss_coef) ||
      value_loss_coef < 0 || !std::isfinite(entropy_coef) || entropy_coef < 0 ||
      !std::isfinite(max_grad_norm) || max_grad_norm < 0) {
    set_ppo_error("Invalid PPO hyperparameters");
    return nullptr;
  }
  if (action_space < RL_ACTION_DISCRETE || action_space > RL_ACTION_MULTIBINARY) {
    set_ppo_error("Unknown PPO action space");
    return nullptr;
  }

  RL_PPOAgent *agent = nullptr;
  try {
    agent = new RL_PPOAgent();
  } catch (const std::exception &e) {
    set_ppo_error(e.what());
    return nullptr;
  }
  agent->actor_model = actor_model;
  agent->critic_model = critic_model;
  agent->state_dim = nn_get_input_dim(actor_model);
  agent->actor_output_dim = nn_get_output_dim(actor_model);
  agent->action_space = action_space;

  Model *actor_impl = static_cast<Model *>(nn_model_get_internal(actor_model));
  Model *critic_impl = static_cast<Model *>(nn_model_get_internal(critic_model));
  if (!actor_impl || !critic_impl) {
    set_ppo_error("Could not access PPO actor or critic model");
    delete agent;
    return nullptr;
  }

  try {
    agent->actor_optimizer = make_ppo_optimizer(*actor_impl, optimizer_type, learning_rate);
    agent->critic_optimizer = make_ppo_optimizer(*critic_impl, optimizer_type, learning_rate);
  } catch (...) {
    set_ppo_error("Could not create PPO optimizers");
    delete agent;
    return nullptr;
  }

  std::unique_ptr<ActionDistribution> distribution;
  try {
    switch (action_space) {
    case RL_ACTION_CONTINUOUS:
      distribution = make_squashed_gaussian_distribution(agent->actor_output_dim, -1.0f);
      break;
    case RL_ACTION_MULTIDISCRETE:
      if (!action_sizes || action_sizes_count == 0) {
        set_ppo_error("MultiDiscrete action sizes are required");
        delete agent;
        return nullptr;
      }
      agent->discrete_sizes.assign(action_sizes, action_sizes + action_sizes_count);
      if (std::any_of(agent->discrete_sizes.begin(), agent->discrete_sizes.end(),
                      [](size_t n) { return n == 0; })) {
        set_ppo_error("MultiDiscrete action sizes must be positive");
        delete agent;
        return nullptr;
      }
      distribution = make_multi_categorical_distribution(agent->discrete_sizes);
      break;
    case RL_ACTION_MULTIBINARY:
      distribution = make_bernoulli_distribution();
      break;
    default:
    case RL_ACTION_DISCRETE:
      distribution = make_categorical_distribution();
      break;
    }
  } catch (const std::exception &e) {
    set_ppo_error(e.what());
    delete agent;
    return nullptr;
  }

  try {
    agent->policy = std::make_unique<ActorCriticPolicy>(
        *actor_impl, *critic_impl, std::move(distribution), agent->actor_output_dim);
    agent->action_dim = agent->policy->action_dim();
    std::vector<size_t> input_shape(nn_get_input_shape(actor_model, nullptr, 0));
    nn_get_input_shape(actor_model, input_shape.data(), input_shape.size());
    agent->policy->set_input_shape(std::move(input_shape));
  } catch (...) {
    set_ppo_error("Could not create PPO actor-critic policy");
    delete agent;
    return nullptr;
  }

  std::vector<size_t> state_shape{agent->state_dim};
  std::vector<size_t> action_shape{agent->action_dim};

  try {
    agent->impl = std::make_unique<PPOAgent>(
        *agent->policy, *agent->actor_optimizer, *agent->critic_optimizer, num_envs, rollout_steps,
        state_shape, action_shape, gamma, gae_lambda, clip_range, value_loss_coef, entropy_coef,
        max_grad_norm, epochs, minibatch_size);
  } catch (const std::exception &e) {
    set_ppo_error(e.what());
    delete agent;
    return nullptr;
  }

  return agent;
}

void rl_ppo_free_agent(RL_PPOAgent *agent) {
  rl_ppo_clear_last_error();
  delete agent;
}

void rl_ppo_set_training(RL_PPOAgent *agent, int training) {
  rl_ppo_clear_last_error();
  if (!agent || !agent->impl) {
    set_ppo_error("PPO agent is required");
    return;
  }
  if (agent && agent->impl)
    agent->impl->set_training(training != 0);
}

void rl_ppo_set_learning_rate(RL_PPOAgent *agent, float learning_rate) {
  rl_ppo_clear_last_error();
  if (!agent || !agent->actor_optimizer || !agent->critic_optimizer) {
    set_ppo_error("PPO agent is required");
    return;
  }
  if (!std::isfinite(learning_rate) || learning_rate <= 0) {
    set_ppo_error("PPO learning rate must be finite and positive");
    return;
  }
  agent->actor_optimizer->set_learning_rate(learning_rate);
  agent->critic_optimizer->set_learning_rate(learning_rate);
}

float rl_ppo_get_learning_rate(const RL_PPOAgent *agent) {
  return agent && agent->actor_optimizer ? agent->actor_optimizer->learning_rate() : 0.0f;
}

int rl_ppo_get_training(const RL_PPOAgent *agent) {
  return agent && agent->impl && agent->impl->is_training() ? 1 : 0;
}

size_t rl_ppo_get_state_dim(const RL_PPOAgent *agent) { return agent ? agent->state_dim : 0; }
size_t rl_ppo_get_action_dim(const RL_PPOAgent *agent) { return agent ? agent->action_dim : 0; }

void rl_ppo_set_update_callback(RL_PPOAgent *agent, RL_PPOUpdateCallback callback,
                                void *user_data) {
  rl_ppo_clear_last_error();
  if (!agent) {
    set_ppo_error("PPO agent is required");
    return;
  }
  agent->callback = callback;
  agent->callback_user_data = user_data;
  if (!callback) {
    agent->impl->on_update(nullptr, false);
    return;
  }
  // Forward the live model handles without materializing discarded C++ ModelState snapshots.
  agent->impl->on_update(
      [agent](const PPOUpdate &update) {
        if (agent->callback) {
          agent->callback(update.policy_loss, update.value_loss, update.entropy, update.epoch,
                          update.step, agent->actor_model, agent->critic_model,
                          agent->callback_user_data);
        }
      },
      false);
}

void rl_ppo_collect_step(RL_PPOAgent *agent, const float *states, size_t batch_size,
                         float *out_actions, float *out_log_probs, float *out_values) {
  rl_ppo_clear_last_error();
  if (!agent || !states || batch_size == 0) {
    set_ppo_error("PPO agent, states, and positive batch size are required");
    return;
  }
  if (!out_actions || !out_log_probs || !out_values) {
    set_ppo_error("PPO output buffers are required");
    return;
  }

  try {
    Tensor states_t = make_state_tensor(states, batch_size, agent->state_dim);
    StepOutput out = agent->impl->collect_step(states_t);

    const float *act_ptr = out.actions.data();
    const float *lp_ptr = out.log_probs.data();
    const float *val_ptr = out.values.data();
    size_t action_count = out.actions.numel();

    if (out_actions)
      for (size_t i = 0; i < action_count; ++i)
        out_actions[i] = act_ptr[i];

    if (out_log_probs)
      for (size_t i = 0; i < batch_size; ++i)
        out_log_probs[i] = lp_ptr[i];

    if (out_values)
      for (size_t i = 0; i < batch_size; ++i)
        out_values[i] = val_ptr[i];
  } catch (const std::exception &e) {
    set_ppo_error(e.what());
  }
}

void rl_ppo_store_transition(RL_PPOAgent *agent, const float *states, size_t batch_size,
                             const float *actions, const float *log_probs, const float *rewards,
                             const float *terminals, const float *values) {
  rl_ppo_clear_last_error();
  if (!agent || !states || !actions || !log_probs || !rewards || !terminals || !values ||
      batch_size == 0) {
    set_ppo_error("PPO transition buffers and positive batch size are required");
    return;
  }

  try {
    Tensor states_t = make_state_tensor(states, batch_size, agent->state_dim);
    Tensor actions_t = make_matrix_tensor(actions, batch_size, agent->action_dim);
    Tensor log_probs_t = make_vector_tensor(log_probs, batch_size);
    Tensor rewards_t = make_vector_tensor(rewards, batch_size);
    Tensor terminals_t = make_vector_tensor(terminals, batch_size);
    Tensor values_t = make_vector_tensor(values, batch_size);

    agent->impl->store_transition(states_t, actions_t, log_probs_t, rewards_t, terminals_t,
                                  values_t);
  } catch (const std::exception &e) {
    set_ppo_error(e.what());
  }
}

void rl_ppo_train(RL_PPOAgent *agent, const float *next_value, size_t batch_size,
                  const float *next_terminal) {
  rl_ppo_clear_last_error();
  if (!agent || !next_value || !next_terminal || batch_size == 0) {
    set_ppo_error("PPO agent, bootstrap buffers, and positive batch size are required");
    return;
  }
  try {

    Tensor next_value_t = make_vector_tensor(next_value, batch_size);
    Tensor next_terminal_t = make_vector_tensor(next_terminal, batch_size);
    agent->impl->train(next_value_t, next_terminal_t);
  } catch (const std::exception &e) {
    set_ppo_error(e.what());
  }
}
