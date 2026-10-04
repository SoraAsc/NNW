#include "api_nn.h"
#include "api_ppo.h"
#include "api_q_learning.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void report_training_update(float loss, size_t epoch, size_t step,
                                   NN_Model* model, void* user_data) {
  (void)step;
  (void)model;
  (void)user_data;
  if ((epoch + 1) % 500 == 0) printf("epoch=%zu loss=%.5f\n", epoch + 1, loss);
}

static int run_xor(void) {
  const float inputs[] = {0, 0, 0, 1, 1, 0, 1, 1};
  const float targets[] = {0, 1, 1, 0};
  float predictions[4];
  NN_Model* model = nn_create_model(2);
  if (!model) return 1;

  nn_add_dense(model, 4, NNW_ACT_TANH);
  nn_add_dense(model, 1, NNW_ACT_SIGMOID);
  NN_TrainerConfig config = {2000, 4, 1, 0.03f};
  NN_Trainer* trainer = nn_create_trainer(
      model, NNW_OPT_ADAMW, NNW_LOSS_BINARY_CROSS_ENTROPY, &config);
  if (!trainer) {
    nn_free_model(model);
    return 1;
  }

  nn_trainer_set_callback(trainer, report_training_update, NULL);
  nn_train_fit(trainer, inputs, 4, 2, targets, 1);
  nn_predict(model, inputs, 4, 2, predictions, 1);
  for (size_t i = 0; i < 4; ++i)
    printf("%.0f XOR %.0f -> %.3f (expected %.0f)\n",
           inputs[i * 2], inputs[i * 2 + 1], predictions[i], targets[i]);

  nn_free_trainer(trainer);
  nn_free_model(model);
  return 0;
}

static int run_q_learning(void) {
  const size_t width = 5, height = 5, goal = 24;
  const int walls[25] = {
      0, 0, 1, 0, 0,
      1, 0, 1, 0, 1,
      0, 0, 0, 0, 1,
      0, 1, 1, 0, 0,
      0, 0, 0, 0, 0,
  };
  RL_Agent* agent = rl_create_agent(width * height, 4, 0.2f, 0.95f);
  if (!agent) return 1;
  rl_set_agent_policy(agent, RL_POLICY_EPSILON_GREEDY, 1.0f);
  rl_set_agent_epsilon_decay(agent, 1.0, 0.03, 0.02,
                             EPS_DECAY_EXPONENTIAL, 0);

  for (size_t episode = 0; episode < 300; ++episode) {
    rl_set_agent_policy(agent, RL_POLICY_EPSILON_GREEDY, rl_get_agent_epsilon(agent));
    size_t state = 0;
    int done = 0;
    for (size_t step = 0; step < 40 && !done; ++step) {
      size_t action = rl_choose_agent_action(agent, state);
      int x = (int)(state % width), y = (int)(state / width);
      int next_x = x + (action == 3) - (action == 2);
      int next_y = y + (action == 1) - (action == 0);
      size_t next_state = state;
      if (next_x >= 0 && next_x < (int)width && next_y >= 0 && next_y < (int)height &&
          !walls[next_y * (int)width + next_x])
        next_state = (size_t)(next_y * (int)width + next_x);
      done = next_state == goal;
      float reward = done ? 1.0f : (next_state == state ? -0.1f : -0.04f);
      rl_update_agent(agent, state, action, reward,
                      next_state, done);
      state = next_state;
    }
    if (!done) rl_notify_agent_episode_end(agent);
    if ((episode + 1) % 100 == 0) {
      printf("episode=%zu reward=%.2f average=%.2f epsilon=%.3f\n",
             episode + 1, rl_get_agent_last_reward(agent),
             rl_get_agent_average_reward(agent), rl_get_agent_epsilon(agent));
    }
  }

  rl_set_agent_training(agent, 0);
  rl_set_agent_policy(agent, RL_POLICY_GREEDY, 0.0f);
  size_t state = 0;
  printf("\nstep=0\n");
  for (size_t y = 0; y < height; ++y) {
    for (size_t x = 0; x < width; ++x) {
      size_t cell = y * width + x;
      printf("%c ", cell == state ? 'A' : cell == goal ? 'G' : walls[cell] ? '#' : '.');
    }
    printf("\n");
  }
  size_t step = 0;
  while (step < 40 && state != goal) {
    ++step;
    size_t action = rl_choose_agent_action(agent, state);
    int x = (int)(state % width), y = (int)(state / width);
    int next_x = x + (action == 3) - (action == 2);
    int next_y = y + (action == 1) - (action == 0);
    if (next_x >= 0 && next_x < (int)width && next_y >= 0 && next_y < (int)height &&
        !walls[next_y * (int)width + next_x])
      state = (size_t)(next_y * (int)width + next_x);

    printf("\nstep=%zu\n", step);
    for (size_t y = 0; y < height; ++y) {
      for (size_t x = 0; x < width; ++x) {
        size_t cell = y * width + x;
        printf("%c ", cell == state ? 'A' : cell == goal ? 'G' : walls[cell] ? '#' : '.');
      }
      printf("\n");
    }
  }
  printf("%s\n", state == goal ? "Maze solved." : "Maze run ended before reaching the goal.");
  rl_free_agent(agent);
  return 0;
}

typedef struct { float x, x_dot, angle, angle_dot; } CartPoleState;

static CartPoleState cartpole_reset(void) {
  const float scale = 0.1f / (float)RAND_MAX;
  return (CartPoleState){(float)rand() * scale - 0.05f,
                         (float)rand() * scale - 0.05f,
                         (float)rand() * scale - 0.05f,
                         (float)rand() * scale - 0.05f};
}

static int cartpole_step(CartPoleState* s, size_t action) {
  const float gravity = 9.8f, cart_mass = 1.0f, pole_mass = 0.1f;
  const float total_mass = cart_mass + pole_mass, half_pole = 0.5f;
  const float pole_mass_length = pole_mass * half_pole, force_magnitude = 10.0f;
  const float tau = 0.02f;
  const float force = action == 1 ? force_magnitude : -force_magnitude;
  const float cosine = cosf(s->angle), sine = sinf(s->angle);
  const float temp = (force + pole_mass_length * s->angle_dot * s->angle_dot * sine) / total_mass;
  const float angle_acc = (gravity * sine - cosine * temp) /
      (half_pole * (4.0f / 3.0f - pole_mass * cosine * cosine / total_mass));
  const float x_acc = temp - pole_mass_length * angle_acc * cosine / total_mass;
  s->x += tau * s->x_dot; s->x_dot += tau * x_acc;
  s->angle += tau * s->angle_dot; s->angle_dot += tau * angle_acc;
  return fabsf(s->x) > 2.4f || fabsf(s->angle) > 0.20943952f;
}

static int run_ppo(void) {
  srand(42);
  NN_Model* actor = nn_create_model(4);
  NN_Model* critic = nn_create_model(4);
  if (!actor || !critic) {
    nn_free_model(actor);
    nn_free_model(critic);
    return 1;
  }
  nn_add_dense(actor, 64, NNW_ACT_TANH);
  nn_add_dense(actor, 64, NNW_ACT_TANH);
  nn_add_dense(actor, 2, NNW_ACT_LINEAR);
  nn_add_dense(critic, 64, NNW_ACT_TANH);
  nn_add_dense(critic, 64, NNW_ACT_TANH);
  nn_add_dense(critic, 1, NNW_ACT_LINEAR);

  RL_PPOAgent* agent = rl_ppo_create_agent(
      actor, critic, RL_ACTION_DISCRETE, NULL, 0, NNW_OPT_ADAMW,
      1, 128, 0.0003f, 0.99f, 0.95f, 0.2f, 0.5f, 0.01f, 0.5f, 4, 32);
  if (!agent) {
    nn_free_model(actor);
    nn_free_model(critic);
    return 1;
  }

  CartPoleState environment = cartpole_reset();
  float episode_reward = 0.0f;
  size_t episodes = 0;
  for (size_t update = 0; update < 40; ++update) {
    for (size_t step = 0; step < 128; ++step) {
      const float observation[] = {environment.x, environment.x_dot,
                                   environment.angle, environment.angle_dot};
      float action[1], log_prob[1], value[1];
      float reward[] = {1.0f}, terminal[1];
      rl_ppo_collect_step(agent, observation, 1, action, log_prob, value);
      int done = cartpole_step(&environment, (size_t)action[0]);
      terminal[0] = done ? 1.0f : 0.0f;
      episode_reward += reward[0];
      rl_ppo_store_transition(agent, observation, 1, action, log_prob, reward, terminal, value);
      if (done) {
        ++episodes;
        printf("episode=%zu reward=%.0f\n", episodes, episode_reward);
        episode_reward = 0.0f;
        environment = cartpole_reset();
      }
    }
    const float next_state[] = {environment.x, environment.x_dot,
                                environment.angle, environment.angle_dot};
    float next_value[1], next_terminal[] = {0.0f};
    nn_predict(critic, next_state, 1, 4, next_value, 1);
    rl_ppo_train(agent, next_value, 1, next_terminal);
    if ((update + 1) % 10 == 0)
      printf("training updates=%zu episodes=%zu\n", update + 1, episodes);
  }

  rl_ppo_free_agent(agent);
  nn_free_model(actor);
  nn_free_model(critic);
  return 0;
}

int main(int argc, char** argv) {
  const char* choice = argc > 1 ? argv[1] : "";
  if (argc > 2) {
    fprintf(stderr, "Usage: nnw_c_examples [xor|q-learning|ppo|1|2|3]\n");
    return 2;
  }
  if (choice[0] == '\0') {
    printf("Choose an NNW example:\n  1. XOR supervised learning\n"
           "  2. Q-learning maze\n  3. PPO on CartPole\n");
    printf("Example [1-3]: ");
    char input[32];
    if (!fgets(input, sizeof(input), stdin)) return 2;
    input[strcspn(input, "\r\n")] = '\0';
    choice = input;
    if (strcmp(choice, "1") == 0) return run_xor();
    if (strcmp(choice, "2") == 0) return run_q_learning();
    if (strcmp(choice, "3") == 0) return run_ppo();
  }
  if (strcmp(choice, "xor") == 0 || strcmp(choice, "1") == 0) return run_xor();
  if (strcmp(choice, "q-learning") == 0 || strcmp(choice, "2") == 0) return run_q_learning();
  if (strcmp(choice, "ppo") == 0 || strcmp(choice, "3") == 0) return run_ppo();
  fprintf(stderr, "Choose 1 (xor), 2 (q-learning), or 3 (ppo).\n");
  return 2;
}
