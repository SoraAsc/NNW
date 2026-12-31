#pragma once

#include "api_nn.h"

#include <stddef.h>

#define API

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RL_PPOAgent RL_PPOAgent;
API const char *rl_ppo_get_last_error(void);
API void rl_ppo_clear_last_error(void);

// Called after each PPO minibatch update. Metrics are delivered synchronously
// and are valid for the duration of the callback.
typedef void (*RL_PPOUpdateCallback)(float policy_loss, float value_loss, float entropy,
                                     size_t epoch, size_t step, NN_Model *actor_model,
                                     NN_Model *critic_model, void *user_data);

typedef enum {
  RL_ACTION_DISCRETE = 0,
  RL_ACTION_CONTINUOUS = 1,
  RL_ACTION_MULTIDISCRETE = 2,
  RL_ACTION_MULTIBINARY = 3
} RL_ActionSpaceType;

API RL_PPOAgent *rl_ppo_create_agent(NN_Model *actor_model, NN_Model *critic_model,
                                     RL_ActionSpaceType action_space, const size_t *action_sizes,
                                     size_t action_sizes_count, NNW_Optimizer optimizer_type,
                                     size_t num_envs, size_t rollout_steps, float learning_rate,
                                     float gamma, float gae_lambda, float clip_range,
                                     float value_loss_coef, float entropy_coef, float max_grad_norm,
                                     size_t epochs, size_t minibatch_size);

API void rl_ppo_free_agent(RL_PPOAgent *agent);
/// Changes the optimizers' learning rate between updates, e.g. to decay it during training.
/// The value must be finite and positive.
API void rl_ppo_set_learning_rate(RL_PPOAgent *agent, float learning_rate);
API float rl_ppo_get_learning_rate(const RL_PPOAgent *agent);
API void rl_ppo_set_training(RL_PPOAgent *agent, int training);
API int rl_ppo_get_training(const RL_PPOAgent *agent);
API size_t rl_ppo_get_state_dim(const RL_PPOAgent *agent);
API size_t rl_ppo_get_action_dim(const RL_PPOAgent *agent);
API void rl_ppo_set_update_callback(RL_PPOAgent *agent, RL_PPOUpdateCallback callback,
                                    void *user_data);

API void rl_ppo_collect_step(RL_PPOAgent *agent, const float *states, size_t batch_size,
                             float *out_actions, float *out_log_probs, float *out_values);

API void rl_ppo_store_transition(RL_PPOAgent *agent, const float *states, size_t batch_size,
                                 const float *actions, const float *log_probs, const float *rewards,
                                 const float *terminals, const float *values);

API void rl_ppo_train(RL_PPOAgent *agent, const float *next_value, size_t batch_size,
                      const float *next_terminal);

#ifdef __cplusplus
}
#endif
