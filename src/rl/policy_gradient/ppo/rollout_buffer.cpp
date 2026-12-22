#include "rl/policy_gradient/ppo/rollout_buffer.h"
#include "nn/tensor.h"

#include <stdexcept>
#include <numeric>
#include <algorithm>
#include <random>
#include <cmath>

namespace {

std::vector<size_t> prepend(size_t d0, size_t d1, const std::vector<size_t>& tail) {
  std::vector<size_t> s = {d0, d1};
  s.insert(s.end(), tail.begin(), tail.end());
  return s;
}

// Normalise the live region [0, steps*envs) of a [max_steps, max_envs] buffer.
void normalise_advantages(Tensor& buf, size_t steps, size_t envs) {
  size_t N = steps * envs;
  if (N == 0) return;   // nothing to normalise
  float* ptr = buf.data();

  float sum = 0.0f;
  for (size_t i = 0; i < N; ++i) sum += ptr[i];
  float m = sum / static_cast<float>(N);

  float sq = 0.0f;
  for (size_t i = 0; i < N; ++i) { float d = ptr[i] - m; sq += d * d; }
  float s = std::sqrt(sq / static_cast<float>(N)) + 1e-8f;

  for (size_t i = 0; i < N; ++i) ptr[i] = (ptr[i] - m) / s;
}

}

RolloutBuffer::RolloutBuffer(size_t max_envs,
                             size_t steps,
                             const std::vector<size_t>& state_shape_,
                             const std::vector<size_t>& action_shape_)
  : max_environments(max_envs),
    max_steps(steps),
    num_environments(max_envs),
    state_shape(state_shape_),
    action_shape(action_shape_)
{
  states = Tensor::zeros(prepend(max_steps, max_envs, state_shape_));
  actions = Tensor::zeros(prepend(max_steps, max_envs, action_shape_));
  log_probs = Tensor::zeros({max_steps, max_envs});
  rewards = Tensor::zeros({max_steps, max_envs});
  is_terminals = Tensor::zeros({max_steps, max_envs});
  values = Tensor::zeros({max_steps, max_envs});
  returns = Tensor::zeros({max_steps, max_envs});
  advantages = Tensor::zeros({max_steps, max_envs});
}

void RolloutBuffer::set_num_environments(size_t num_envs) {
  if (num_envs > max_environments) throw std::invalid_argument("set_num_environments: exceeds max_environments");
  num_environments = num_envs;
}

void RolloutBuffer::insert(const Tensor& new_states,
                           const Tensor& new_actions,
                           const Tensor& new_log_probs,
                           const Tensor& new_rewards,
                           const Tensor& new_is_terminals,
                           const Tensor& new_values)
{
  if (is_full()) throw std::runtime_error("RolloutBuffer::insert — buffer full, call clear()");

  states.set_row(current_step, new_states);
  actions.set_row(current_step, new_actions);
  log_probs.set_row(current_step, new_log_probs);
  rewards.set_row(current_step, new_rewards);
  is_terminals.set_row(current_step, new_is_terminals);
  values.set_row(current_step, new_values);

  ++current_step;
}


void RolloutBuffer::compute_returns_and_advantages(
    const Tensor& next_value,
    const Tensor& next_is_terminal,
    float gamma,
    float gae_lambda)
{
  if (next_value.numel() < num_environments || next_is_terminal.numel() < num_environments)
    throw std::invalid_argument("compute_returns_and_advantages: bootstrap tensors too small");

  const float* next_done = next_is_terminal.data();

  // Per-environment carry state
  std::vector<float> last_adv(num_environments, 0.0f);
  std::vector<float> last_val(next_value.data(), next_value.data() + num_environments);

  for (int t = static_cast<int>(current_step) - 1; t >= 0; --t) {
    TensorView V_row = values.row_view(t);
    TensorView r_row = rewards.row_view(t);
    TensorView done_row = is_terminals.row_view(t);

    const float* V = V_row.data();
    const float* r = r_row.data();
    const float* done = done_row.data();

    std::vector<float> adv_row(num_environments);
    std::vector<float> ret_row(num_environments);

    for (size_t e = 0; e < num_environments; ++e)
    {
      bool is_last = (t == static_cast<int>(current_step) - 1);

      // A terminal stored at the final step must also stop the bootstrap: next_value then
      // belongs to the episode that started after the reset.
      float non_terminal = 1.0f - done[e];
      if (is_last) non_terminal *= 1.0f - next_done[e];
      float delta = r[e] + gamma * non_terminal * last_val[e] - V[e];

      float adv = delta + gamma * gae_lambda * non_terminal * last_adv[e];

      adv_row[e] = adv;
      ret_row[e] = adv + V[e];

      last_adv[e] = adv;
      last_val[e] = V[e];
    }

    advantages.set_row(t, Tensor(adv_row, {num_environments}));
    returns.set_row(t, Tensor(ret_row, {num_environments}));
  }

  normalise_advantages(advantages, current_step, num_environments);
}


std::vector<size_t> RolloutBuffer::shuffled_indices() const {
  std::vector<size_t> indices(current_step * num_environments);
  std::iota(indices.begin(), indices.end(), 0);
  std::mt19937 rng(std::random_device{}());
  std::shuffle(indices.begin(), indices.end(), rng);
  return indices;
}

TransitionBatch RolloutBuffer::gather(const size_t* indices, size_t count) const {
  // index -> step = index / num_environments, env = index % num_environments. Rows are stored
  // contiguously as [step, env, ...] with room for max_environments per step.
  const auto copy_rows = [&](const Tensor& source, const std::vector<size_t>& element_shape) {
    std::vector<size_t> shape = element_shape;
    shape.insert(shape.begin(), count);
    Tensor out(shape);
    const size_t width = source.numel() / (max_steps * max_environments);
    for (size_t i = 0; i < count; ++i) {
      const size_t row =
          (indices[i] / num_environments) * max_environments + indices[i] % num_environments;
      std::copy_n(source.data() + row * width, width, out.data() + i * width);
    }
    return out;
  };

  TransitionBatch batch;
  batch.states = copy_rows(states, state_shape);
  batch.actions = copy_rows(actions, action_shape);
  batch.log_probs = copy_rows(log_probs, {});
  batch.returns = copy_rows(returns, {});
  batch.advantages = copy_rows(advantages, {});
  batch.values = copy_rows(values, {});
  return batch;
}

void RolloutBuffer::clear()
{
  current_step = 0;
  states.zero(); actions.zero(); log_probs.zero();
  rewards.zero(); is_terminals.zero(); values.zero();
  returns.zero(); advantages.zero();
}
