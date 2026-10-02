"""Collect rollouts and train a small discrete PPO policy."""

import numpy as np
import nnw


def main() -> None:
    actor = (nnw.sequential(2).dense(16, "tanh").dense(2, "linear")
             .compile(optimizer=nnw.AdamW(learning_rate=3e-4), loss=nnw.MSE()))
    critic = (nnw.sequential(2).dense(16, "tanh").dense(1, "linear")
              .compile(optimizer=nnw.AdamW(learning_rate=3e-4), loss=nnw.MSE()))
    try:
        with nnw.PPOAgent(actor, critic, action_space=nnw.ActionSpace.DISCRETE,
                          num_envs=1, rollout_steps=16, minibatch_size=8,
                          epochs=2) as agent:
            def report(update: nnw.PPOUpdate) -> None:
                print(f"update={update.step} policy={update.policy_loss:.4f} "
                      f"value={update.value_loss:.4f} entropy={update.entropy:.4f} "
                      f"actor_layers={len(update.actor_state.layers)}")

            agent.set_update_callback(report)
            state_id = 0
            for rollout in range(20):
                for _ in range(16):
                    # The observation identifies which of the two actions earns reward.
                    target_action = state_id % 2
                    observation = np.array([[1.0, 0.0] if target_action == 0
                                            else [0.0, 1.0]], dtype=np.float32)
                    actions, log_probs, values = agent.collect_step(observation)
                    action = int(actions[0, 0])
                    reward = 1.0 if action == target_action else -1.0
                    done = np.array([1.0 if state_id % 8 == 7 else 0.0], dtype=np.float32)
                    agent.store_transition(observation, actions, log_probs,
                                           np.array([reward], dtype=np.float32),
                                           done, values)
                    state_id += 1
                next_observation = np.array([[1.0, 0.0] if state_id % 2 == 0
                                             else [0.0, 1.0]], dtype=np.float32)
                next_value = critic.predict(next_observation).reshape(-1)
                agent.train(next_value, np.array([0.0], dtype=np.float32))
                print(f"rollout={rollout + 1} complete")
    finally:
        actor.close()
        critic.close()


if __name__ == "__main__":
    main()
