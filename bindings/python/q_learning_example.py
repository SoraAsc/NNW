"""Tabular Q-learning on a small one-dimensional world."""

import nnw


def main() -> None:
    goal = 4
    with nnw.QLearningAgent(5, 2, learning_rate=0.2, discount_factor=0.95) as agent:
        agent.set_epsilon_decay(1.0, 0.03, 0.02, nnw.EpsilonDecay.EXPONENTIAL,
                                per_step=False)
        for episode in range(250):
            state = 0
            while state != goal:
                action = agent.choose_action(state)
                next_state = min(goal, state + 1) if action == 1 else max(0, state - 1)
                done = next_state == goal
                agent.update(state, action, 1.0 if done else -0.02, next_state, done)
                state = next_state
            stats = agent.telemetry
            if (episode + 1) % 50 == 0:
                print(f"episode={stats.episode_count} reward={stats.last_reward:.2f} "
                      f"average={stats.average_reward:.2f} "
                      f"length={stats.last_episode_length} epsilon={agent.epsilon:.3f}")

        agent.training = False
        state = 0
        actions = []
        while state != goal:
            action = agent.choose_action(state)
            actions.append(action)
            state = min(goal, state + 1) if action == 1 else max(0, state - 1)
        print("greedy evaluation actions:", actions)


if __name__ == "__main__":
    main()
