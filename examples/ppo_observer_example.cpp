#include "nn/layers/dense_layer.h"
#include "nn/model.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "rl/policy_gradient/ppo/action_distribution.h"
#include "rl/policy_gradient/ppo/actor_critic_policy.h"
#include "rl/policy_gradient/ppo/ppo_agent.h"

#include <iostream>
#include <memory>

int main() {
  Model actor;
  actor.add_layer(std::make_unique<DenseLayer>(2, 8, ActivationType::TANH));
  actor.add_layer(std::make_unique<DenseLayer>(8, 2, ActivationType::LINEAR));

  Model critic;
  critic.add_layer(std::make_unique<DenseLayer>(2, 8, ActivationType::TANH));
  critic.add_layer(std::make_unique<DenseLayer>(8, 1, ActivationType::LINEAR));

  ActorCriticPolicy policy(actor, critic, make_categorical_distribution(), 2);
  AdamW actor_optimizer(actor, 0.001f);
  AdamW critic_optimizer(critic, 0.001f);
  PPOAgent agent(policy, actor_optimizer, critic_optimizer,
                 2, 4, {2}, {1}, 0.99f, 0.95f, 0.2f,
                 0.5f, 0.01f, 0.5f, 2, 2);

  agent.on_update([](const PPOUpdate& update) {
    std::cout << "step=" << update.step
              << " epoch=" << update.epoch
              << " policy_loss=" << update.policy_loss
              << " value_loss=" << update.value_loss
              << " entropy=" << update.entropy
              << " actor_layers=" << update.actor_state.layers.size()
              << " critic_layers=" << update.critic_state.layers.size()
              << '\n';
  });

  Tensor states(std::vector<float>{0.0f, 0.0f, 1.0f, 1.0f}, {2, 2});
  Tensor rewards(std::vector<float>{1.0f, 0.5f}, {2});
  Tensor terminals(std::vector<float>{0.0f, 0.0f}, {2});

  for (std::size_t step = 0; step < 4; ++step) {
    StepOutput output = agent.collect_step(states);
    agent.store_transition(states, output.actions, output.log_probs,
                           rewards, terminals, output.values);
  }

  agent.train(Tensor(std::vector<float>{0.0f, 0.0f}, {2}),
              Tensor(std::vector<float>{1.0f, 1.0f}, {2}));
  return 0;
}
