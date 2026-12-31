#include "nn/layers/dense_layer.h"
#include "nn/model.h"
#include "nn/training/optimizer/adamw_optimizer.h"
#include "nnw/nnw.h"
#include "rl/policy_gradient/ppo/action_distribution.h"
#include "rl/policy_gradient/ppo/actor_critic_policy.h"
#include "rl/policy_gradient/ppo/ppo_agent.h"
#include "rl/tabular/policy/epsilon_greedy_policy.h"
#include "rl/tabular/policy/greedy_policy.h"
#include "rl/tabular/q_learning_agent.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

static void run_xor() {
  auto model = nnw::sequential()
                   .input(2)
                   .dense(4, nnw::ActivationType::TANH)
                   .dense(1, nnw::ActivationType::SIGMOID)
                   .build();
  model.compile(nnw::AdamW{0.03f}, nnw::BinaryCrossEntropy{}, nnw::FitOptions{2000, 4, true});
  model.on_update([](const TrainingUpdate &update) {
    if ((update.epoch + 1) % 500 == 0)
      std::cout << "epoch=" << update.epoch + 1 << " loss=" << update.loss << '\n';
  });

  nnw::Tensor inputs({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
  nnw::Tensor targets({0, 1, 1, 0}, {4, 1});
  model.fit(inputs, targets);
  const auto predictions = model.predict(inputs);
  for (std::size_t i = 0; i < predictions.numel(); ++i)
    std::cout << inputs.data()[i * 2] << " XOR " << inputs.data()[i * 2 + 1] << " -> "
              << predictions.data()[i] << " (expected " << targets.data()[i] << ")\n";
}

static void run_q_learning() {
  constexpr int width = 5;
  constexpr int height = 5;
  constexpr std::size_t goal = 24;
  const bool walls[height][width] = {
      {false, false, true, false, false},  {true, false, true, false, true},
      {false, false, false, false, true},  {false, true, true, false, false},
      {false, false, false, false, false},
  };
  QLearningAgent agent(width * height, 4, 0.2f, 0.95f);
  constexpr float epsilon_min = 0.03f;
  float epsilon = 1.0f;
  for (std::size_t episode = 0; episode < 300; ++episode) {
    agent.set_policy(std::make_unique<EpsilonGreedyPolicy>(epsilon));
    std::size_t state = 0;
    bool done = false;
    for (std::size_t step = 0; step < 40 && !done; ++step) {
      const std::size_t action = agent.choose_action(state);
      const int x = static_cast<int>(state % width);
      const int y = static_cast<int>(state / width);
      const int next_x = x + (action == 3) - (action == 2);
      const int next_y = y + (action == 1) - (action == 0);
      std::size_t next = state;
      if (next_x >= 0 && next_x < width && next_y >= 0 && next_y < height && !walls[next_y][next_x])
        next = static_cast<std::size_t>(next_y * width + next_x);
      done = next == goal;
      agent.update(state, action, done ? 1.0f : (next == state ? -0.1f : -0.04f), next, done);
      state = next;
    }
    if (!done) agent.notify_episode_end();
    epsilon = epsilon_min + (epsilon - epsilon_min) * std::exp(-0.02f);
    if ((episode + 1) % 100 == 0)
      std::cout << "episode=" << agent.get_episode_count()
                << " reward=" << agent.get_last_episode_reward()
                << " average=" << agent.get_average_reward() << " epsilon=" << epsilon << '\n';
  }

  agent.set_training(false);
  agent.set_policy(std::make_unique<GreedyPolicy>());
  std::size_t state = 0;
  const auto render = [&](std::size_t step) {
    std::cout << "\nstep " << step << "\n";
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const std::size_t cell = static_cast<std::size_t>(y * width + x);
        std::cout << (cell == state ? 'A' : cell == goal ? 'G' : walls[y][x] ? '#' : '.') << ' ';
      }
      std::cout << '\n';
    }
  };
  render(0);
  for (std::size_t step = 1; step <= 40 && state != goal; ++step) {
    const auto action = agent.choose_action(state);
    const int x = static_cast<int>(state % width);
    const int y = static_cast<int>(state / width);
    const int next_x = x + (action == 3) - (action == 2);
    const int next_y = y + (action == 1) - (action == 0);
    if (next_x >= 0 && next_x < width && next_y >= 0 && next_y < height && !walls[next_y][next_x])
      state = static_cast<std::size_t>(next_y * width + next_x);
    render(step);
  }
  std::cout << (state == goal ? "Maze solved.\n" : "Maze run ended before reaching the goal.\n");
}

struct CartPoleState {
  float x, x_dot, angle, angle_dot;
};

static CartPoleState cartpole_reset() {
  static std::mt19937 random(42);
  static std::uniform_real_distribution<float> initial_state(-0.05f, 0.05f);
  return {initial_state(random), initial_state(random), initial_state(random),
          initial_state(random)};
}

static bool cartpole_step(CartPoleState &s, std::size_t action) {
  constexpr float gravity = 9.8f, cart_mass = 1.0f, pole_mass = 0.1f;
  constexpr float total_mass = cart_mass + pole_mass, half_pole = 0.5f;
  constexpr float pole_mass_length = pole_mass * half_pole, force_magnitude = 10.0f;
  constexpr float tau = 0.02f;
  const float force = action == 1 ? force_magnitude : -force_magnitude;
  const float cosine = std::cos(s.angle), sine = std::sin(s.angle);
  const float temp = (force + pole_mass_length * s.angle_dot * s.angle_dot * sine) / total_mass;
  const float angle_acc = (gravity * sine - cosine * temp) /
                          (half_pole * (4.0f / 3.0f - pole_mass * cosine * cosine / total_mass));
  const float x_acc = temp - pole_mass_length * angle_acc * cosine / total_mass;
  s.x += tau * s.x_dot;
  s.x_dot += tau * x_acc;
  s.angle += tau * s.angle_dot;
  s.angle_dot += tau * angle_acc;
  return std::abs(s.x) > 2.4f || std::abs(s.angle) > 0.20943952f;
}

static void run_ppo() {
  Model actor;
  actor.add_layer(std::make_unique<DenseLayer>(4, 64, ActivationType::TANH));
  actor.add_layer(std::make_unique<DenseLayer>(64, 2, ActivationType::LINEAR));
  Model critic;
  critic.add_layer(std::make_unique<DenseLayer>(4, 64, ActivationType::TANH));
  critic.add_layer(std::make_unique<DenseLayer>(64, 1, ActivationType::LINEAR));

  ActorCriticPolicy policy(actor, critic, make_categorical_distribution(), 2);
  AdamW actor_optimizer(actor, 0.0003f);
  AdamW critic_optimizer(critic, 0.0003f);
  constexpr std::size_t rollout_steps = 128;
  PPOAgent agent(policy, actor_optimizer, critic_optimizer, 1, rollout_steps, {4}, {1}, 0.99f,
                 0.95f, 0.2f, 0.5f, 0.01f, 0.5f, 4, 32);
  CartPoleState environment = cartpole_reset();
  float episode_reward = 0;
  std::size_t episodes = 0;
  for (std::size_t update = 0; update < 40; ++update) {
    for (std::size_t step = 0; step < rollout_steps; ++step) {
      Tensor states({environment.x, environment.x_dot, environment.angle, environment.angle_dot},
                    {1, 4});
      StepOutput output = agent.collect_step(states);
      const bool done =
          cartpole_step(environment, static_cast<std::size_t>(output.actions.data()[0]));
      episode_reward += 1.0f;
      Tensor rewards({1.0f}, {1});
      Tensor terminals({done ? 1.0f : 0.0f}, {1});
      agent.store_transition(states, output.actions, output.log_probs, rewards, terminals,
                             output.values);
      if (done) {
        ++episodes;
        if (episodes % 10 == 0)
          std::cout << "episode=" << episodes << " reward=" << episode_reward << '\n';
        episode_reward = 0;
        environment = cartpole_reset();
      }
    }
    Tensor next_state({environment.x, environment.x_dot, environment.angle, environment.angle_dot},
                      {1, 4});
    const Tensor next_values = critic.forward(next_state);
    agent.train(next_values, Tensor({0.0f}, {1}));
    if ((update + 1) % 10 == 0)
      std::cout << "training updates=" << update + 1 << " episodes=" << episodes << '\n';
    if ((update + 1) % 5 == 0)
      std::cout << "training updates=" << update + 1 << " episodes=" << episodes << '\n';
  }
}

int main(int argc, char **argv) {
  if (argc > 2) {
    std::cerr << "Usage: nnw_cpp_examples [xor|q-learning|ppo|1|2|3]\n";
    return 2;
  }
  std::string choice = argc > 1 ? argv[1] : "";
  if (choice.empty()) {
    std::cout << "Choose an NNW example:\n"
              << "  1. XOR supervised learning\n"
              << "  2. Q-learning maze\n"
              << "  3. PPO on CartPole\n"
              << "Example [1-3]: ";
    std::getline(std::cin, choice);
  }
  if (choice == "1" || choice == "xor") run_xor();
  else if (choice == "2" || choice == "q-learning") run_q_learning();
  else if (choice == "3" || choice == "ppo") run_ppo();
  else {
    std::cerr << "Choose 1 (xor), 2 (q-learning), or 3 (ppo).\n";
    return 2;
  }
  return 0;
}
