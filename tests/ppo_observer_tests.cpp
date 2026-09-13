#include "nn/layers/dense_layer.h"
#include "nn/loss/mse_loss.h"
#include "nn/model.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "rl/policy_gradient/ppo/action_distribution.h"
#include "rl/policy_gradient/ppo/actor_critic_policy.h"
#include "rl/policy_gradient/ppo/ppo_agent.h"
#include "test_helpers.h"

#include <memory>
#include <cmath>

int main() {
  Model actor;
  actor.add_layer(std::make_unique<DenseLayer>(2, 4, ActivationType::TANH));
  actor.add_layer(std::make_unique<DenseLayer>(4, 2, ActivationType::LINEAR));
  Model critic;
  critic.add_layer(std::make_unique<DenseLayer>(2, 4, ActivationType::TANH));
  critic.add_layer(std::make_unique<DenseLayer>(4, 1, ActivationType::LINEAR));

  ActorCriticPolicy policy(actor, critic, make_categorical_distribution(), 2);
  AdamW actor_optimizer(actor, 0.001f);
  AdamW critic_optimizer(critic, 0.001f);
  PPOAgent agent(policy, actor_optimizer, critic_optimizer, 2, 2,
                 {2}, {1}, 0.99f, 0.95f, 0.2f, 0.5f, 0.01f,
                 0.5f, 2, 2);

  std::size_t callbacks = 0;
  std::size_t last_step = 0;
  bool valid_state = true;
  agent.on_update([&](const PPOUpdate& update) {
    ++callbacks;
    last_step = update.step;
    valid_state = valid_state && !update.actor_state.layers.empty() &&
                  !update.critic_state.layers.empty() &&
                  std::isfinite(update.policy_loss) &&
                  std::isfinite(update.value_loss) &&
                  std::isfinite(update.entropy);
  });

  Tensor states(std::vector<float>{0.0f, 0.0f, 1.0f, 1.0f}, {2, 2});
  for (int i = 0; i < 2; ++i) {
    StepOutput step = agent.collect_step(states);
    Tensor rewards(std::vector<float>{1.0f, 0.5f}, {2});
    Tensor terminals(std::vector<float>{0.0f, 0.0f}, {2});
    agent.store_transition(states, step.actions, step.log_probs, rewards,
                           terminals, step.values);
  }
  agent.train(Tensor(std::vector<float>{0.0f, 0.0f}, {2}),
              Tensor(std::vector<float>{1.0f, 1.0f}, {2}));

  int failures = 0;
  failures += callbacks != 4;
  failures += last_step != callbacks;
  failures += !valid_state;
  return finish_tests(failures);
}
