#include "api_q_learning.h"

#include "nn/layers/dense_layer.h"
#include "nn/model.h"
#include "rl/tabular/policy/epsilon_greedy_policy.h"
#include "rl/tabular/policy/greedy_policy.h"
#include "rl/tabular/q_learning_agent.h"
#include "rl/tabular/q_table.h"
#include "rl/tabular/serialization.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <random>
#include <string>

static thread_local std::string g_rl_last_error;
static void set_rl_error(const char *message) {
  g_rl_last_error = message ? message : "Unknown RL error";
}
const char *rl_get_last_error(void) { return g_rl_last_error.c_str(); }
void rl_clear_last_error(void) { g_rl_last_error.clear(); }

// Helper to clamp values
template <typename T> static T clamp_val(T v, T lo, T hi) { return std::min(hi, std::max(lo, v)); }

// Q-Table Wrapper

struct RL_QTable {
  std::unique_ptr<QTable> impl;

  RL_QTable(size_t states, size_t actions) : impl(std::make_unique<QTable>(states, actions)) {}
};

RL_QTable *rl_create_qtable(size_t states_num, size_t actions_num) {
  rl_clear_last_error();
  if (states_num == 0 || actions_num == 0) {
    set_rl_error("Q-table dimensions must be positive");
    return nullptr;
  }
  try {
    return new RL_QTable(states_num, actions_num);
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return nullptr;
  }
}

void rl_free_qtable(RL_QTable *qtable) { delete qtable; }

float rl_get_qtable(RL_QTable *qtable, size_t state, size_t action) {
  rl_clear_last_error();
  if (!qtable || state >= qtable->impl->get_states_num() ||
      action >= qtable->impl->get_actions_num()) {
    set_rl_error("Q-table or state/action index is invalid");
    return 0.0f;
  }
  try {
    return qtable->impl->get(state, action);
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return 0.0f;
  }
}

void rl_set_qtable(RL_QTable *qtable, size_t state, size_t action, float value) {
  rl_clear_last_error();
  if (!qtable || state >= qtable->impl->get_states_num() ||
      action >= qtable->impl->get_actions_num() || !std::isfinite(value)) {
    set_rl_error("Q-table or state/action/value is invalid");
    return;
  }
  try {
    qtable->impl->set(state, action, value);
  } catch (const std::exception &e) {
    set_rl_error(e.what());
  }
}

size_t rl_get_qtable_states(const RL_QTable *qtable) {
  return qtable ? qtable->impl->get_states_num() : 0;
}

size_t rl_get_qtable_actions(const RL_QTable *qtable) {
  return qtable ? qtable->impl->get_actions_num() : 0;
}

// Q-Learning Agent Wrapper

struct RL_Agent {
  std::unique_ptr<QLearningAgent> impl;

  // Epsilon scheduler state (per-agent)
  double eps_start = 0.1;
  double eps_min = 0.0;
  double eps_rate = 0.0;
  int eps_type = EPS_DECAY_LINEAR;
  bool eps_per_step = true;
  uint64_t eps_steps = 0;
  uint64_t eps_episodes = 0;
  double current_eps = 0.1;
};

RL_Agent *rl_create_agent(size_t states_num, size_t actions_num, float learning_rate,
                          float discount_factor) {
  rl_clear_last_error();
  if (!states_num || !actions_num || !std::isfinite(learning_rate) || learning_rate <= 0 ||
      !std::isfinite(discount_factor) || discount_factor < 0 || discount_factor > 1) {
    set_rl_error("Invalid Q-learning dimensions or hyperparameters");
    return nullptr;
  }
  try {
    RL_Agent *agent = new RL_Agent();
    agent->impl =
        std::make_unique<QLearningAgent>(states_num, actions_num, learning_rate, discount_factor);
    return agent;
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return nullptr;
  }
}

void rl_free_agent(RL_Agent *agent) { delete agent; }

size_t rl_choose_agent_action(RL_Agent *agent, size_t state) {
  rl_clear_last_error();
  if (!agent || state >= agent->impl->get_qtable()->get_states_num()) {
    set_rl_error("Agent or state index is invalid");
    return 0;
  }
  try {
    return agent->impl->choose_action(state);
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return 0;
  }
}

void rl_update_agent(RL_Agent *agent, size_t state, size_t action, float reward, size_t next_state,
                     int done) {
  rl_clear_last_error();
  if (!agent || state >= agent->impl->get_qtable()->get_states_num() ||
      next_state >= agent->impl->get_qtable()->get_states_num() ||
      action >= agent->impl->get_qtable()->get_actions_num() || !std::isfinite(reward)) {
    set_rl_error("Invalid Q-learning transition");
    return;
  }
  try {
    agent->impl->update(state, action, reward, next_state, done != 0);
  } catch (const std::exception &e) {
    set_rl_error(e.what());
  }
}

RL_PolicyType rl_get_agent_policy(const RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return RL_POLICY_GREEDY;
  }
  return static_cast<RL_PolicyType>(agent->impl->get_policy_type());
}

void rl_set_agent_policy(RL_Agent *agent, RL_PolicyType policy_type, float epsilon) {
  rl_clear_last_error();
  if (!agent || (policy_type != RL_POLICY_GREEDY && policy_type != RL_POLICY_EPSILON_GREEDY) ||
      !std::isfinite(epsilon) || epsilon < 0 || epsilon > 1) {
    set_rl_error("Invalid agent policy or epsilon");
    return;
  }
  try {
    std::unique_ptr<Policy> policy;
    if (policy_type == RL_POLICY_GREEDY)
      policy = std::make_unique<GreedyPolicy>();
    else
      policy = std::make_unique<EpsilonGreedyPolicy>(epsilon);
    agent->impl->set_policy(std::move(policy));
    agent->current_eps = clamp_val<double>(epsilon, 0.0, 1.0);
  } catch (const std::exception &e) {
    set_rl_error(e.what());
  }
}

bool rl_set_agent_epsilon_decay(RL_Agent *agent, double start, double min, double rate,
                                EpsilonDecayType type, int per_step) {
  rl_clear_last_error();
  if (!agent || !std::isfinite(start) || !std::isfinite(min) || !std::isfinite(rate) || rate < 0 ||
      (type != EPS_DECAY_LINEAR && type != EPS_DECAY_EXPONENTIAL)) {
    set_rl_error("Invalid epsilon decay configuration");
    return false;
  }
  start = clamp_val<double>(start, 0.0, 1.0);
  min = clamp_val<double>(min, 0.0, 1.0);
  if (min > start)
    std::swap(min, start);
  if (rate < 0.0)
    rate = 0.0;

  agent->eps_start = start;
  agent->eps_min = min;
  agent->eps_rate = rate;
  agent->eps_type = static_cast<int>(type);
  agent->eps_per_step = (per_step != 0);
  agent->eps_steps = 0;
  agent->eps_episodes = 0;
  agent->current_eps = start;
  agent->impl->set_epsilon(static_cast<float>(agent->current_eps));
  return true;
}

bool rl_get_agent_epsilon_decay(const RL_Agent *agent, RL_EpsilonDecayConfig *config) {
  rl_clear_last_error();
  if (!agent || !config) {
    set_rl_error("Agent and epsilon decay output are required");
    return false;
  }
  config->start = agent->eps_start;
  config->minimum = agent->eps_min;
  config->rate = agent->eps_rate;
  config->type = static_cast<EpsilonDecayType>(agent->eps_type);
  config->per_step = agent->eps_per_step ? 1 : 0;
  return true;
}

static double compute_epsilon(double start, double min, double rate, int type, uint64_t t) {
  if (type == EPS_DECAY_LINEAR) {
    double v = start - rate * static_cast<double>(t);
    if (v < min)
      v = min;
    return v;
  } else {
    double v = min + (start - min) * std::exp(-rate * static_cast<double>(t));
    if (v < min)
      v = min;
    return v;
  }
}

void rl_update_agent_epsilon_step(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return;
  }
  if (!agent->eps_per_step)
    return;
  agent->eps_steps++;
  double eps = compute_epsilon(agent->eps_start, agent->eps_min, agent->eps_rate, agent->eps_type,
                               agent->eps_steps);
  agent->current_eps = clamp_val<double>(eps, 0.0, 1.0);
  agent->impl->set_epsilon(static_cast<float>(agent->current_eps));
}

void rl_update_agent_epsilon_episode(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return;
  }
  if (agent->eps_per_step)
    return;
  agent->eps_episodes++;
  double eps = compute_epsilon(agent->eps_start, agent->eps_min, agent->eps_rate, agent->eps_type,
                               agent->eps_episodes);
  agent->current_eps = clamp_val<double>(eps, 0.0, 1.0);
  agent->impl->set_epsilon(static_cast<float>(agent->current_eps));
}

double rl_get_agent_epsilon(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0.0;
  }
  return agent->current_eps;
}

void rl_reset_agent_epsilon(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return;
  }
  agent->eps_steps = 0;
  agent->eps_episodes = 0;
  agent->current_eps = agent->eps_start;
  agent->impl->set_epsilon(static_cast<float>(agent->current_eps));
}

void rl_set_agent_training(RL_Agent *agent, int training) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return;
  }
  agent->impl->set_training(training != 0);
}

int rl_get_agent_training(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0;
  }
  return agent->impl->is_training() ? 1 : 0;
}

float rl_get_agent_learning_rate(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0.0f;
  }
  return agent->impl->get_learning_rate();
}

void rl_set_agent_learning_rate(RL_Agent *agent, float lr) {
  rl_clear_last_error();
  if (!agent || !std::isfinite(lr) || lr <= 0) {
    set_rl_error("Invalid learning rate");
    return;
  }
  agent->impl->set_learning_rate(lr);
}

float rl_get_agent_discount_factor(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0.0f;
  }
  return agent->impl->get_discount_factor();
}

void rl_set_agent_discount_factor(RL_Agent *agent, float gamma) {
  rl_clear_last_error();
  if (!agent || !std::isfinite(gamma) || gamma < 0 || gamma > 1) {
    set_rl_error("Invalid discount factor");
    return;
  }
  agent->impl->set_discount_factor(gamma);
}

RL_QTable *rl_get_agent_qtable(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return nullptr;
  }
  try {
    QTable *original = agent->impl->get_qtable();
    auto qtable =
        std::make_unique<RL_QTable>(original->get_states_num(), original->get_actions_num());
    const auto &data = original->get_data();
    for (size_t i = 0; i < data.size(); ++i) {
      const size_t state = i / original->get_actions_num();
      const size_t action = i % original->get_actions_num();
      qtable->impl->set(state, action, data[i]);
    }
    return qtable.release();
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return nullptr;
  }
}

size_t rl_get_agent_states(const RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0;
  }
  return agent->impl->get_qtable()->get_states_num();
}

size_t rl_get_agent_actions(const RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0;
  }
  return agent->impl->get_qtable()->get_actions_num();
}

bool rl_export_agent_qtable(const RL_Agent *agent, float *out, size_t count) {
  rl_clear_last_error();
  if (!agent || !out) {
    set_rl_error("Agent and output buffer are required");
    return false;
  }
  try {
    const auto &data = agent->impl->get_qtable()->get_data();
    if (count != data.size()) {
      set_rl_error("Q-table output buffer has the wrong size");
      return false;
    }
    std::copy(data.begin(), data.end(), out);
    return true;
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return false;
  } catch (...) {
    set_rl_error("Unknown error while exporting Q-table");
    return false;
  }
}

bool rl_import_agent_qtable(RL_Agent *agent, const float *data, size_t count) {
  rl_clear_last_error();
  if (!agent || !data) {
    set_rl_error("Agent and Q-table input are required");
    return false;
  }
  try {
    QTable *table = agent->impl->get_qtable();
    const size_t actions = table->get_actions_num();
    if (count != table->get_states_num() * actions) {
      set_rl_error("Q-table input has the wrong size");
      return false;
    }
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(data[i])) {
        set_rl_error("Q-table values must be finite");
        return false;
      }
    }
    for (size_t i = 0; i < count; ++i)
      table->set(i / actions, i % actions, data[i]);
    return true;
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return false;
  } catch (...) {
    set_rl_error("Unknown error while importing Q-table");
    return false;
  }
}

void rl_clear_agent_qtable(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return;
  }
  QTable *table = agent->impl->get_qtable();
  for (size_t state = 0; state < table->get_states_num(); ++state)
    for (size_t action = 0; action < table->get_actions_num(); ++action)
      table->set(state, action, 0.0f);
}

void rl_set_agent_reward_clip(RL_Agent *agent, int enabled, float min_val, float max_val) {
  rl_clear_last_error();
  if (!agent || !std::isfinite(min_val) || !std::isfinite(max_val) || min_val > max_val) {
    set_rl_error("Invalid reward clipping configuration");
    return;
  }
  agent->impl->set_reward_clip(enabled != 0, min_val, max_val);
}

void rl_set_agent_reward_normalization(RL_Agent *agent, int enabled, float scale) {
  rl_clear_last_error();
  if (!agent || !std::isfinite(scale) || scale <= 0) {
    set_rl_error("Invalid reward normalization configuration");
    return;
  }
  agent->impl->set_reward_normalization(enabled != 0, scale);
}

double rl_get_agent_average_reward(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0.0;
  }
  return agent->impl->get_average_reward();
}

double rl_get_agent_last_reward(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0.0;
  }
  return agent->impl->get_last_episode_reward();
}

size_t rl_get_agent_episode_count(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0;
  }
  return agent->impl->get_episode_count();
}

size_t rl_get_agent_last_episode_length(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0;
  }
  return agent->impl->get_last_episode_length();
}

double rl_get_agent_average_episode_length(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return 0.0;
  }
  return agent->impl->get_average_episode_length();
}

void rl_notify_agent_episode_end(RL_Agent *agent) {
  rl_clear_last_error();
  if (!agent) {
    set_rl_error("Agent is required");
    return;
  }
  agent->impl->notify_episode_end();
}

// Q-Table save/load
bool rl_qtable_save(RL_QTable *qtable, const char *path) {
  rl_clear_last_error();
  if (!qtable || !path) {
    set_rl_error("Q-table and checkpoint path are required");
    return false;
  }
  try {
    if (!save_q_table(*qtable->impl, std::string(path))) {
      set_rl_error("Could not save Q-table checkpoint");
      return false;
    }
    return true;
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return false;
  } catch (...) {
    set_rl_error("Unknown error while saving agent checkpoint");
    return false;
  }
}

RL_QTable *rl_qtable_load(const char *path) {
  rl_clear_last_error();
  if (!path) {
    set_rl_error("Q-table checkpoint path is required");
    return nullptr;
  }
  try {
    // Create a temporary table and let the checkpoint loader set its
    // dimensions.
    auto qtable = std::make_unique<RL_QTable>(1, 1);
    if (!load_q_table(*qtable->impl, std::string(path))) {
      set_rl_error("Could not load Q-table checkpoint");
      return nullptr;
    }
    return qtable.release();
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return nullptr;
  }
}

// Agent save/load (includes q-table and basic agent params)
bool rl_save_agent(RL_Agent *agent, const char *path) {
  rl_clear_last_error();
  if (!agent || !path) {
    set_rl_error("Agent and checkpoint path are required");
    return false;
  }
  try {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
      set_rl_error("Could not open agent checkpoint for writing");
      return false;
    }

    const char magic[] = "RLAGENTV1";
    const size_t magic_len = std::strlen(magic);
    ofs.write(magic, magic_len);

    QTable *t = agent->impl->get_qtable();
    uint64_t s = static_cast<uint64_t>(t->get_states_num());
    uint64_t a = static_cast<uint64_t>(t->get_actions_num());
    ofs.write(reinterpret_cast<const char *>(&s), sizeof(s));
    ofs.write(reinterpret_cast<const char *>(&a), sizeof(a));

    float lr = agent->impl->get_learning_rate();
    float gamma = agent->impl->get_discount_factor();
    ofs.write(reinterpret_cast<const char *>(&lr), sizeof(lr));
    ofs.write(reinterpret_cast<const char *>(&gamma), sizeof(gamma));

    int training = agent->impl->is_training() ? 1 : 0;
    ofs.write(reinterpret_cast<const char *>(&training), sizeof(training));

    // save epsilon scheduler state from wrapper
    ofs.write(reinterpret_cast<const char *>(&agent->eps_start), sizeof(agent->eps_start));
    ofs.write(reinterpret_cast<const char *>(&agent->eps_min), sizeof(agent->eps_min));
    ofs.write(reinterpret_cast<const char *>(&agent->eps_rate), sizeof(agent->eps_rate));
    ofs.write(reinterpret_cast<const char *>(&agent->eps_type), sizeof(agent->eps_type));
    ofs.write(reinterpret_cast<const char *>(&agent->eps_per_step), sizeof(agent->eps_per_step));
    ofs.write(reinterpret_cast<const char *>(&agent->eps_steps), sizeof(agent->eps_steps));
    ofs.write(reinterpret_cast<const char *>(&agent->eps_episodes), sizeof(agent->eps_episodes));
    ofs.write(reinterpret_cast<const char *>(&agent->current_eps), sizeof(agent->current_eps));

    // save policy type
    int policy_type = agent->impl->get_policy_type();
    ofs.write(reinterpret_cast<const char *>(&policy_type), sizeof(policy_type));

    // save reward clip/normalization
    bool clip_enabled = agent->impl->get_reward_clip_enabled();
    float clip_min = agent->impl->get_reward_clip_min();
    float clip_max = agent->impl->get_reward_clip_max();
    bool norm_enabled = agent->impl->get_reward_normalize_enabled();
    float norm_scale = agent->impl->get_reward_normalize_scale();
    ofs.write(reinterpret_cast<const char *>(&clip_enabled), sizeof(clip_enabled));
    ofs.write(reinterpret_cast<const char *>(&clip_min), sizeof(clip_min));
    ofs.write(reinterpret_cast<const char *>(&clip_max), sizeof(clip_max));
    ofs.write(reinterpret_cast<const char *>(&norm_enabled), sizeof(norm_enabled));
    ofs.write(reinterpret_cast<const char *>(&norm_scale), sizeof(norm_scale));

    const auto &data = t->get_data();
    if (!data.empty())
      ofs.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));

    if (!ofs.good())
      set_rl_error("Could not write agent checkpoint");
    return ofs.good();
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return false;
  }
}

RL_Agent *rl_load_agent(const char *path) {
  rl_clear_last_error();
  if (!path) {
    set_rl_error("Agent checkpoint path is required");
    return nullptr;
  }
  try {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
      set_rl_error("Could not open agent checkpoint");
      return nullptr;
    }

    const char expected[] = "RLAGENTV1";
    const size_t expected_len = std::strlen(expected);
    std::string read_magic(expected_len, '\0');
    ifs.read(&read_magic[0], expected_len);
    if (read_magic != expected) {
      set_rl_error("Invalid agent checkpoint signature");
      return nullptr;
    }

    uint64_t s = 0, a = 0;
    ifs.read(reinterpret_cast<char *>(&s), sizeof(s));
    ifs.read(reinterpret_cast<char *>(&a), sizeof(a));
    if (!ifs || s == 0 || a == 0 || s > SIZE_MAX || a > SIZE_MAX || s > SIZE_MAX / a) {
      set_rl_error("Invalid dimensions in agent checkpoint");
      return nullptr;
    }

    // RLAGENTV1 has a fixed-width 108-byte header followed by float32 Q-values.
    const auto configuration_start = ifs.tellg();
    ifs.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(ifs.tellg());
    constexpr uint64_t header_size = 108;
    if (file_size < header_size || a > (file_size - header_size) / sizeof(float) ||
        s > (file_size - header_size) / (a * sizeof(float)) ||
        s * a * sizeof(float) != file_size - header_size) {
      set_rl_error("Agent checkpoint has an invalid Q-table payload");
      return nullptr;
    }
    ifs.seekg(configuration_start);

    float lr = 0.0f, gamma = 0.0f;
    ifs.read(reinterpret_cast<char *>(&lr), sizeof(lr));
    ifs.read(reinterpret_cast<char *>(&gamma), sizeof(gamma));
    if (!ifs || !std::isfinite(lr) || lr <= 0 || !std::isfinite(gamma) || gamma < 0 || gamma > 1) {
      set_rl_error("Invalid hyperparameters in agent checkpoint");
      return nullptr;
    }

    int training = 1;
    ifs.read(reinterpret_cast<char *>(&training), sizeof(training));
    if (!ifs) {
      set_rl_error("Truncated agent checkpoint");
      return nullptr;
    }

    std::unique_ptr<RL_Agent> agent_owner(
        rl_create_agent(static_cast<size_t>(s), static_cast<size_t>(a), lr, gamma));
    RL_Agent *agent = agent_owner.get();
    if (!agent)
      return nullptr;

    agent->impl->set_training(training != 0);

    // read epsilon scheduler fields into wrapper
    ifs.read(reinterpret_cast<char *>(&agent->eps_start), sizeof(agent->eps_start));
    ifs.read(reinterpret_cast<char *>(&agent->eps_min), sizeof(agent->eps_min));
    ifs.read(reinterpret_cast<char *>(&agent->eps_rate), sizeof(agent->eps_rate));
    ifs.read(reinterpret_cast<char *>(&agent->eps_type), sizeof(agent->eps_type));
    ifs.read(reinterpret_cast<char *>(&agent->eps_per_step), sizeof(agent->eps_per_step));
    ifs.read(reinterpret_cast<char *>(&agent->eps_steps), sizeof(agent->eps_steps));
    ifs.read(reinterpret_cast<char *>(&agent->eps_episodes), sizeof(agent->eps_episodes));
    ifs.read(reinterpret_cast<char *>(&agent->current_eps), sizeof(agent->current_eps));

    // read policy type
    int policy_type = RL_POLICY_EPSILON_GREEDY;
    ifs.read(reinterpret_cast<char *>(&policy_type), sizeof(policy_type));

    // read reward clip/normalization
    bool clip_enabled = false;
    float clip_min = 0.0f, clip_max = 0.0f;
    bool norm_enabled = false;
    float norm_scale = 1.0f;
    ifs.read(reinterpret_cast<char *>(&clip_enabled), sizeof(clip_enabled));
    ifs.read(reinterpret_cast<char *>(&clip_min), sizeof(clip_min));
    ifs.read(reinterpret_cast<char *>(&clip_max), sizeof(clip_max));
    ifs.read(reinterpret_cast<char *>(&norm_enabled), sizeof(norm_enabled));
    ifs.read(reinterpret_cast<char *>(&norm_scale), sizeof(norm_scale));
    if (!ifs || !std::isfinite(agent->eps_start) || !std::isfinite(agent->eps_min) ||
        !std::isfinite(agent->eps_rate) || agent->eps_rate < 0 ||
        !std::isfinite(agent->current_eps) || agent->current_eps < 0 || agent->current_eps > 1 ||
        (agent->eps_type != EPS_DECAY_LINEAR && agent->eps_type != EPS_DECAY_EXPONENTIAL) ||
        (policy_type != RL_POLICY_GREEDY && policy_type != RL_POLICY_EPSILON_GREEDY) ||
        !std::isfinite(clip_min) || !std::isfinite(clip_max) || clip_min > clip_max ||
        !std::isfinite(norm_scale) || norm_scale <= 0) {
      agent_owner.reset();
      set_rl_error("Invalid configuration in agent checkpoint");
      return nullptr;
    }

    // Restore the policy without resetting the scheduler's progress.
    const double saved_epsilon = agent->current_eps;
    rl_clear_last_error();
    rl_set_agent_policy(agent, static_cast<RL_PolicyType>(policy_type),
                        static_cast<float>(agent->current_eps));
    if (!g_rl_last_error.empty()) {
      agent_owner.reset();
      return nullptr;
    }
    agent->current_eps = saved_epsilon;
    agent->impl->set_epsilon(static_cast<float>(saved_epsilon));

    // apply reward clip/normalization
    rl_set_agent_reward_clip(agent, clip_enabled ? 1 : 0, clip_min, clip_max);
    if (!g_rl_last_error.empty()) {
      agent_owner.reset();
      return nullptr;
    }
    rl_set_agent_reward_normalization(agent, norm_enabled ? 1 : 0, norm_scale);
    if (!g_rl_last_error.empty()) {
      agent_owner.reset();
      return nullptr;
    }

    // read qtable data
    QTable *t = agent->impl->get_qtable();
    size_t total = t->get_states_num() * t->get_actions_num();
    std::vector<float> data(total);
    if (total > 0) {
      ifs.read(reinterpret_cast<char *>(data.data()), total * sizeof(float));
      if (!ifs) {
        set_rl_error("Truncated Q-table in agent checkpoint");
        return nullptr;
      }
      for (size_t i = 0; i < total; ++i) {
        size_t state = i / t->get_actions_num();
        size_t action = i % t->get_actions_num();
        t->set(state, action, data[i]);
      }
    }

    return agent_owner.release();
  } catch (const std::exception &e) {
    set_rl_error(e.what());
    return nullptr;
  } catch (...) {
    set_rl_error("Unknown error while loading agent checkpoint");
    return nullptr;
  }
}
