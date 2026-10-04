"""Run one of the canonical NNW examples: xor, q-learning, or ppo."""

import sys

import numpy as np
import nnw


def run_xor() -> None:
    inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    targets = np.array([[0], [1], [1], [0]], dtype=np.float32)
    model = (nnw.sequential(2).dense(4, "tanh").dense(1, "sigmoid")
             .compile(optimizer=nnw.AdamW(learning_rate=0.03),
                      loss=nnw.BinaryCrossEntropy(), epochs=2000, batch_size=4))
    try:
        model.fit(inputs, targets, callback=lambda update: print(
            f"epoch={update.epoch + 1} loss={update.loss:.5f}"
        ) if (update.epoch + 1) % 500 == 0 else None)
        for values, prediction, target in zip(inputs, model.predict(inputs), targets):
            print(f"{values[0]:.0f} XOR {values[1]:.0f} -> {prediction[0]:.3f} (expected {target[0]:.0f})")
    finally:
        model.close()


def run_q_learning() -> None:
    width, height = 5, 5
    goal = 24
    walls = {(2, 0), (0, 1), (2, 1), (4, 1), (4, 2), (1, 3), (2, 3)}
    with nnw.QLearningAgent(width * height, 4, learning_rate=0.2, discount_factor=0.95) as agent:
        agent.set_epsilon_decay(1.0, 0.03, 0.02, nnw.EpsilonDecay.EXPONENTIAL,
                                per_step=False)
        for episode in range(300):
            state = 0
            done = False
            for _ in range(40):
                action = agent.choose_action(state)
                x, y = state % width, state // width
                next_x = x + (action == 3) - (action == 2)
                next_y = y + (action == 1) - (action == 0)
                next_state = state
                if (0 <= next_x < width and 0 <= next_y < height
                        and (next_x, next_y) not in walls):
                    next_state = next_y * width + next_x
                done = next_state == goal
                reward = 1.0 if done else (-0.1 if next_state == state else -0.04)
                agent.update(state, action, reward, next_state, done)
                state = next_state
                if done:
                    break
            if not done:
                agent.notify_episode_end()
            if (episode + 1) % 100 == 0:
                stats = agent.telemetry
                print(f"episode={stats.episode_count} reward={stats.last_reward:.2f} "
                      f"average={stats.average_reward:.2f} epsilon={agent.epsilon:.3f}")

        agent.training = False
        state = 0
        def draw(step: int) -> None:
            print(f"\nstep {step}")
            for y in range(height):
                row = []
                for x in range(width):
                    cell = y * width + x
                    row.append("A" if cell == state else "G" if cell == goal
                               else "#" if (x, y) in walls else ".")
                print(" ".join(row))

        draw(0)
        for step in range(1, 41):
            if state == goal:
                break
            action = agent.choose_action(state)
            x, y = state % width, state // width
            next_x = x + (action == 3) - (action == 2)
            next_y = y + (action == 1) - (action == 0)
            if (0 <= next_x < width and 0 <= next_y < height
                    and (next_x, next_y) not in walls):
                state = next_y * width + next_x
            draw(step)
        print("Maze solved." if state == goal else "Maze run ended before reaching the goal.")


class CartPole:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(42)
        self.reset()

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(-0.05, 0.05, size=4).astype(np.float32)
        return self.state.copy()

    def step(self, action: int) -> tuple[np.ndarray, bool]:
        x, x_dot, angle, angle_dot = (float(value) for value in self.state)
        gravity, cart_mass, pole_mass = 9.8, 1.0, 0.1
        total_mass, half_pole = cart_mass + pole_mass, 0.5
        pole_mass_length, force_mag, tau = pole_mass * half_pole, 10.0, 0.02
        force = force_mag if action == 1 else -force_mag
        cosine, sine = np.cos(angle), np.sin(angle)
        temp = (force + pole_mass_length * angle_dot * angle_dot * sine) / total_mass
        angle_acc = (gravity * sine - cosine * temp) / (
            half_pole * (4.0 / 3.0 - pole_mass * cosine * cosine / total_mass))
        x_acc = temp - pole_mass_length * angle_acc * cosine / total_mass
        x += tau * x_dot
        x_dot += tau * x_acc
        angle += tau * angle_dot
        angle_dot += tau * angle_acc
        self.state = np.array([x, x_dot, angle, angle_dot], dtype=np.float32)
        done = abs(x) > 2.4 or abs(angle) > np.deg2rad(12.0)
        return self.state.copy(), done


def run_ppo() -> None:
    actor = (nnw.sequential(4).dense(64, "tanh").dense(64, "tanh").dense(2, "linear")
             .compile(optimizer=nnw.AdamW(learning_rate=3e-4), loss=nnw.MSE()))
    critic = (nnw.sequential(4).dense(64, "tanh").dense(64, "tanh").dense(1, "linear")
              .compile(optimizer=nnw.AdamW(learning_rate=3e-4), loss=nnw.MSE()))
    try:
        with nnw.PPOAgent(actor, critic, action_space=nnw.ActionSpace.DISCRETE,
                          num_envs=1, rollout_steps=128, minibatch_size=32, epochs=4) as agent:
            environment = CartPole()
            observation = environment.reset()
            episode_reward = 0
            completed_episodes = 0
            for update in range(40):
                for _ in range(128):
                    state = observation.reshape(1, 4)
                    actions, log_probs, values = agent.collect_step(state)
                    next_observation, done = environment.step(int(actions[0, 0]))
                    episode_reward += 1
                    agent.store_transition(state, actions, log_probs,
                                           np.array([1.0], dtype=np.float32),
                                           np.array([float(done)], dtype=np.float32), values)
                    if done:
                        completed_episodes += 1
                        print(f"episode={completed_episodes} reward={episode_reward}")
                        episode_reward = 0
                        observation = environment.reset()
                    else:
                        observation = next_observation
                bootstrap_state = observation.reshape(1, 4)
                next_values = critic.predict(bootstrap_state).reshape(-1)
                agent.train(next_values, np.array([0.0], dtype=np.float32))
                if (update + 1) % 10 == 0:
                    print(f"training updates={update + 1} episodes={completed_episodes}")
    finally:
        actor.close()
        critic.close()


def main() -> None:
    scenarios = {"1": ("XOR supervised learning", run_xor),
                 "2": ("Q-learning maze", run_q_learning),
                 "3": ("PPO on CartPole", run_ppo)}
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if not choice:
        print("Choose an NNW example:")
        for key, (label, _) in scenarios.items():
            print(f"  {key}. {label}")
        choice = input("Example [1-3]: ").strip()
    aliases = {"xor": "1", "q-learning": "2", "qlearning": "2", "ppo": "3"}
    choice = aliases.get(choice.lower(), choice)
    selected = scenarios.get(choice)
    if selected is None:
        raise SystemExit("Choose 1 (xor), 2 (q-learning), or 3 (ppo).")
    print(f"Running {selected[0]}...\n")
    selected[1]()


if __name__ == "__main__":
    main()
