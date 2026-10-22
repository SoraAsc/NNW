#pragma once

#include <stddef.h>
#ifndef __cplusplus
#  include <stdbool.h>
#endif

#ifndef API
#  if defined(_WIN32)
#    define API __declspec(dllexport)
#  elif defined(__GNUC__) || defined(__clang__)
#    define API __attribute__((visibility("default")))
#  else
#    define API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif
  // Q-Table API  
  API const char* rl_get_last_error(void);
  API void rl_clear_last_error(void);
  typedef struct RL_QTable RL_QTable;
  
  // Q-Table operations
  API RL_QTable* rl_create_qtable(size_t states_num, size_t actions_num);
  API void rl_free_qtable(RL_QTable* qtable);
  API float rl_get_qtable(RL_QTable* qtable, size_t state, size_t action);
  API void rl_set_qtable(RL_QTable* qtable, size_t state, size_t action, float value);
  API size_t rl_get_qtable_states(const RL_QTable* qtable);
  API size_t rl_get_qtable_actions(const RL_QTable* qtable);

  typedef enum { RL_POLICY_GREEDY = 0, RL_POLICY_EPSILON_GREEDY = 1 } RL_PolicyType;

  // Q-Learning Agent API  
  typedef struct RL_Agent RL_Agent;
  
  API RL_Agent* rl_create_agent(size_t states_num, size_t actions_num,
                            float learning_rate, float discount_factor);
  API void rl_free_agent(RL_Agent* agent);
  
  // Choose action and update
  API size_t rl_choose_agent_action(RL_Agent* agent, size_t state);
  API void rl_update_agent(RL_Agent* agent, size_t state, size_t action,
                       float reward, size_t next_state, int done);
  
  // Policy management
  API RL_PolicyType rl_get_agent_policy(const RL_Agent* agent);
  API void rl_set_agent_policy(RL_Agent* agent, RL_PolicyType policy_type, float epsilon);

  typedef enum { EPS_DECAY_LINEAR = 0, EPS_DECAY_EXPONENTIAL = 1 } EpsilonDecayType;
  typedef struct {
    double start;
    double minimum;
    double rate;
    EpsilonDecayType type;
    int per_step;
  } RL_EpsilonDecayConfig;

  // Epsilon decay / scheduler per-agent
  API bool rl_set_agent_epsilon_decay(RL_Agent* agent, double start, double min, double rate, EpsilonDecayType type, int per_step);
  API bool rl_get_agent_epsilon_decay(const RL_Agent* agent, RL_EpsilonDecayConfig* config);
  API void rl_update_agent_epsilon_step(RL_Agent* agent);
  API void rl_update_agent_epsilon_episode(RL_Agent* agent);
  API double rl_get_agent_epsilon(RL_Agent* agent);
  API void rl_reset_agent_epsilon(RL_Agent* agent);

  // Training / evaluation mode: when training=0 updates are skipped
  API void rl_set_agent_training(RL_Agent* agent, int training);
  API int rl_get_agent_training(RL_Agent* agent);
  
  // Getters/Setters
  API float rl_get_agent_learning_rate(RL_Agent* agent);
  API void rl_set_agent_learning_rate(RL_Agent* agent, float lr);
  API float rl_get_agent_discount_factor(RL_Agent* agent);
  API void rl_set_agent_discount_factor(RL_Agent* agent, float gamma);
  
  // Access internal Q-table
  API RL_QTable* rl_get_agent_qtable(RL_Agent* agent);
  API size_t rl_get_agent_states(const RL_Agent* agent);
  API size_t rl_get_agent_actions(const RL_Agent* agent);
  API bool rl_export_agent_qtable(const RL_Agent* agent, float* out, size_t count);
  API bool rl_import_agent_qtable(RL_Agent* agent, const float* data, size_t count);
  API void rl_clear_agent_qtable(RL_Agent* agent);

  // Save / load Q-table
  // Returns true on success
  API bool rl_qtable_save(RL_QTable* qtable, const char* path);
  API RL_QTable* rl_qtable_load(const char* path);

  // Save / load agent (includes q-table and basic agent params)
  API bool rl_save_agent(RL_Agent* agent, const char* path);
  API RL_Agent* rl_load_agent(const char* path);

  // Reward handling
  API void rl_set_agent_reward_clip(RL_Agent* agent, int enabled, float min_val, float max_val);
  API void rl_set_agent_reward_normalization(RL_Agent* agent, int enabled, float scale);

  API double rl_get_agent_average_reward(RL_Agent* agent);
  API double rl_get_agent_last_reward(RL_Agent* agent);
  API size_t rl_get_agent_episode_count(RL_Agent* agent);
  // Episode length
  API size_t rl_get_agent_last_episode_length(RL_Agent* agent);
  API double rl_get_agent_average_episode_length(RL_Agent* agent);
  // Manually finalize an episode (call if episode ended due to external stop)
  API void rl_notify_agent_episode_end(RL_Agent* agent);

#ifdef __cplusplus
}
#endif
