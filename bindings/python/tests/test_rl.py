import unittest
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import nnw


class RLBindingTests(unittest.TestCase):
    def test_qlearning_checkpoint_and_independent_table(self):
        with nnw.QLearningAgent(3, 2, learning_rate=0.5) as agent:
            agent.update(0, 1, 2.0, 1, True)
            self.assertEqual(agent.export_qtable()[0, 1], 1.0)
            with TemporaryDirectory() as directory:
                path = Path(directory) / 'agent.nnw'
                agent.save(path)
                with nnw.QLearningAgent.load(path) as restored:
                    self.assertEqual((restored.states, restored.actions), (3, 2))
                    np.testing.assert_array_equal(restored.export_qtable(), agent.export_qtable())
        with nnw.QTable(3, 2) as table:
            table.set(1, 1, 3.5)
            with TemporaryDirectory() as directory:
                path = Path(directory) / 'table.nnw'
                table.save(path)
                with nnw.QTable.load(path) as restored:
                    self.assertEqual(restored.get(1, 1), 3.5)

    def test_saved_exploration_continues_from_the_same_step(self):
        with TemporaryDirectory() as directory, nnw.QLearningAgent(3, 2) as agent:
            agent.set_epsilon_decay(0.8, 0.1, 0.1, nnw.EpsilonDecay.LINEAR)
            agent.update(0, 1, 1, 1, True)
            path = Path(directory) / "agent.nnw"
            agent.save(path)
            with nnw.QLearningAgent.load(path) as restored:
                self.assertEqual(restored.policy, nnw.PolicyType.EPSILON_GREEDY)
                self.assertAlmostEqual(restored.epsilon, 0.7)
                restored.update(0, 1, 1, 1)
                self.assertAlmostEqual(restored.epsilon, 0.6)

    def test_invalid_checkpoint_dimensions_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.nnw"
            for header, load in ((b"QTABLEV1", nnw.QTable.load),
                                 (b"RLAGENTV1", nnw.QLearningAgent.load)):
                path.write_bytes(header + struct.pack("<QQ", 2**63, 2**63))
                with self.assertRaises(nnw.NNError):
                    load(path)

    def test_ppo_all_action_spaces_and_callbacks(self):
        for space, outputs, sizes, action_dim in (
            (nnw.ActionSpace.DISCRETE, 2, (), 1),
            (nnw.ActionSpace.CONTINUOUS, 2, (), 2),
            (nnw.ActionSpace.MULTI_DISCRETE, 5, (2, 3), 2),
            (nnw.ActionSpace.MULTI_BINARY, 2, (), 2),
        ):
            with self.subTest(space=space), nnw.sequential(2).dense(outputs) as actor, \
                    nnw.sequential(2).dense(1) as critic, \
                    nnw.PPOAgent(actor, critic, action_space=space, num_envs=1,
                                 rollout_steps=2, minibatch_size=2, epochs=1,
                                 multi_discrete_sizes=sizes) as agent:
                updates = []
                agent.set_update_callback(updates.append)
                states = [[0.1, 0.2]]
                for _ in range(2):
                    actions, log_probs, values = agent.collect_step(states)
                    self.assertEqual(actions.shape, (1, action_dim))
                    agent.store_transition(states, actions, log_probs, [1], [0], values)
                agent.train([0], [0])
                self.assertEqual(len(updates), 1)
                self.assertTrue(np.isfinite(updates[0].policy_loss))
                self.assertIsNotNone(updates[0].actor_state.layers[0].parameters[0].stats)
                updates.clear()
                agent.set_update_callback(updates.append, include_state=False)
                for _ in range(2):
                    actions, log_probs, values = agent.collect_step(states)
                    agent.store_transition(states, actions, log_probs, [1], [0], values)
                agent.train([0], [0])
                self.assertEqual(len(updates), 1)
                self.assertTrue(np.isfinite(updates[0].policy_loss))
                self.assertIsNone(updates[0].actor_state)
                self.assertIsNone(updates[0].critic_state)
                agent.set_update_callback(None)
                agent.training = False
                np.testing.assert_array_equal(agent.collect_step(states)[0], agent.collect_step(states)[0])
