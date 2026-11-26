#pragma once

#include "actor_critic_policy.h"
#include "rollout_buffer.h"
#include "nn/model_inspector.h"
#include <functional>

class Optimizer;

struct PPOUpdate {
  std::size_t step = 0;
  std::size_t epoch = 0;
  float policy_loss = 0.0f;
  float value_loss = 0.0f;
  float entropy = 0.0f;
  ModelState actor_state;
  ModelState critic_state;
};

using PPOUpdateCallback = std::function<void(const PPOUpdate&)>;

class PPOAgent {
private:
  ActorCriticPolicy& policy;
  RolloutBuffer rollout_buffer;

  Optimizer& actor_optimizer;
  Optimizer& critic_optimizer;

  float gamma;
  float gae_lambda;
  float clip_range;
  float value_loss_coef;
  float entropy_coef;
  float max_grad_norm;

  size_t epochs;
  size_t minibatch_size;
  bool training = true;
  std::size_t update_step = 0;
  PPOUpdateCallback update_callback;
  bool callback_include_state = true;

public:
  PPOAgent(
    ActorCriticPolicy& policy,
    Optimizer& actor_optimizer,
    Optimizer& critic_optimizer,
    size_t max_envs,
    size_t rollout_steps,
    const std::vector<size_t>& state_shape,
    const std::vector<size_t>& action_shape,
    float gamma,
    float gae_lambda,
    float clip_range,
    float value_loss_coef,
    float entropy_coef,
    float max_grad_norm,
    size_t epochs,
    size_t minibatch_size);

  ~PPOAgent() = default;

  [[nodiscard]] StepOutput collect_step(const Tensor& states) const;

  void store_transition(
    const Tensor& states,
    const Tensor& actions,
    const Tensor& log_probs,
    const Tensor& rewards,
    const Tensor& is_terminals,
    const Tensor& values);

  void train(const Tensor& next_value, const Tensor& next_is_terminal);
  void on_update(PPOUpdateCallback callback, bool include_model_state = true);

  void set_training(bool enabled);
  [[nodiscard]] bool is_training() const { return training; }

  [[nodiscard]] RolloutBuffer& get_rollout_buffer() { return rollout_buffer; }
  [[nodiscard]] const RolloutBuffer& get_rollout_buffer() const { return rollout_buffer; }

  [[nodiscard]] ActorCriticPolicy& get_policy() { return policy; }
  [[nodiscard]] const ActorCriticPolicy& get_policy() const { return policy; }
};
