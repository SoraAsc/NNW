"""Reinforcement-learning agents backed by the native NNW implementation."""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
from enum import IntEnum
from pathlib import Path
from typing import Callable
import weakref

import numpy as np
from numpy.typing import ArrayLike

from . import _ffi, enums
from .core import ModelState, NNError, Sequential, _ptr


class PolicyType(IntEnum):
    GREEDY = 0
    EPSILON_GREEDY = 1


class EpsilonDecay(IntEnum):
    LINEAR = 0
    EXPONENTIAL = 1


class ActionSpace(IntEnum):
    DISCRETE = 0
    CONTINUOUS = 1
    MULTI_DISCRETE = 2
    MULTI_BINARY = 3


@dataclass(frozen=True)
class QLearningTelemetry:
    episode_count: int
    last_reward: float
    average_reward: float
    last_episode_length: int
    average_episode_length: float


@dataclass(frozen=True)
class PPOUpdate:
    policy_loss: float
    value_loss: float
    entropy: float
    epoch: int
    step: int
    actor_state: ModelState | None
    critic_state: ModelState | None


def _positive_int(value: int, name: str) -> int:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _float_array(value: ArrayLike, name: str) -> np.ndarray:
    data = np.asarray(value, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(data)


def _check_ppo_error(operation: str) -> None:
    message = _ffi.lib.rl_ppo_get_last_error()
    if message:
        _ffi.lib.rl_ppo_clear_last_error()
        raise NNError(f"{operation}: {message.decode('utf-8')}")


def _check_rl_error(operation: str) -> None:
    message = _ffi.lib.rl_get_last_error()
    if message:
        _ffi.lib.rl_clear_last_error()
        raise NNError(f"{operation}: {message.decode('utf-8')}")


class QTable:
    """Owned native Q-table with explicit close/context-manager lifetime."""

    def __init__(self, states: int, actions: int):
        self.states = _positive_int(states, "states")
        self.actions = _positive_int(actions, "actions")
        self._handle = _ffi.lib.rl_create_qtable(states, actions)
        if not self._handle:
            _check_rl_error("Could not create Q-table")
            raise NNError("Could not create Q-table")
        self._finalizer = weakref.finalize(self, _ffi.lib.rl_free_qtable, self._handle)

    @classmethod
    def _from_owned(cls, handle: int) -> QTable:
        table = cls.__new__(cls)
        table._handle = handle
        table.states = int(_ffi.lib.rl_get_qtable_states(handle))
        table.actions = int(_ffi.lib.rl_get_qtable_actions(handle))
        table._finalizer = weakref.finalize(table, _ffi.lib.rl_free_qtable, handle)
        return table

    def get(self, state: int, action: int) -> float:
        self._check(state, action)
        _ffi.lib.rl_clear_last_error()
        value = float(_ffi.lib.rl_get_qtable(self._handle, state, action))
        _check_rl_error("Could not read Q-table")
        return value

    def set(self, state: int, action: int, value: float) -> None:
        self._check(state, action)
        if not np.isfinite(value):
            raise ValueError("value must be finite")
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_qtable(self._handle, state, action, value)
        _check_rl_error("Could not update Q-table")

    def _check(self, state: int, action: int) -> None:
        if not self._handle:
            raise RuntimeError("QTable is closed")
        if not isinstance(state, int) or not 0 <= state < self.states:
            raise IndexError(f"state must be in [0, {self.states})")
        if not isinstance(action, int) or not 0 <= action < self.actions:
            raise IndexError(f"action must be in [0, {self.actions})")

    def save(self, path: str | Path) -> None:
        _ffi.lib.rl_clear_last_error()
        if not _ffi.lib.rl_qtable_save(self._handle, str(path).encode()):
            _check_rl_error("Could not save Q-table")
            raise NNError("Could not save Q-table")

    @classmethod
    def load(cls, path: str | Path) -> QTable:
        _ffi.lib.rl_clear_last_error()
        handle = _ffi.lib.rl_qtable_load(str(path).encode())
        if not handle:
            _check_rl_error("Could not load Q-table")
            raise NNError("Could not load Q-table")
        return cls._from_owned(handle)

    def close(self) -> None:
        if self._finalizer.alive:
            self._finalizer()
            self._handle = None

    def __enter__(self) -> QTable:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class QLearningAgent:
    def __init__(self, states: int, actions: int, *, learning_rate: float = 0.1,
                 discount_factor: float = 0.99, epsilon: float = 0.1):
        self.states = _positive_int(states, "states")
        self.actions = _positive_int(actions, "actions")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between zero and one")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(discount_factor) or not 0 <= discount_factor <= 1:
            raise ValueError("discount_factor must be between zero and one")
        self._handle = _ffi.lib.rl_create_agent(states, actions, learning_rate, discount_factor)
        if not self._handle:
            _check_rl_error("Could not create Q-learning agent")
            raise NNError("Could not create Q-learning agent")
        self._finalizer = weakref.finalize(self, _ffi.lib.rl_free_agent, self._handle)
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_agent_policy(self._handle, int(PolicyType.EPSILON_GREEDY), epsilon)
        _check_rl_error("Could not configure agent policy")
        self._epsilon_config = (epsilon, 0.0, 0.0, EpsilonDecay.LINEAR, True)

    @classmethod
    def _from_owned(cls, handle: int) -> QLearningAgent:
        agent = cls.__new__(cls)
        agent._handle = handle
        agent._finalizer = weakref.finalize(agent, _ffi.lib.rl_free_agent, handle)
        _ffi.lib.rl_clear_last_error()
        table = _ffi.lib.rl_get_agent_qtable(handle)
        if not table:
            _check_rl_error("Could not access loaded agent Q-table")
            raise NNError("Could not access loaded agent Q-table")
        agent.states = int(_ffi.lib.rl_get_qtable_states(table))
        agent.actions = int(_ffi.lib.rl_get_qtable_actions(table))
        _ffi.lib.rl_free_qtable(table)
        config = _ffi.RL_EpsilonDecayConfig()
        if _ffi.lib.rl_get_agent_epsilon_decay(handle, ctypes.byref(config)):
            agent._epsilon_config = (config.start, config.minimum, config.rate,
                                     EpsilonDecay(config.type), bool(config.per_step))
        else:
            agent._epsilon_config = (float(_ffi.lib.rl_get_agent_epsilon(handle)), 0.0, 0.0,
                                     EpsilonDecay.LINEAR, True)
        return agent

    def choose_action(self, state: int) -> int:
        self._check_state(state)
        _ffi.lib.rl_clear_last_error()
        action = int(_ffi.lib.rl_choose_agent_action(self._handle, state))
        _check_rl_error("Could not choose action")
        return action

    def get_qvalue(self, state: int, action: int) -> float:
        self._check_state(state)
        if not isinstance(action, int) or not 0 <= action < self.actions:
            raise IndexError(f"action must be in [0, {self.actions})")
        _ffi.lib.rl_clear_last_error()
        values = np.empty(self.states * self.actions, dtype=np.float32)
        if not _ffi.lib.rl_export_agent_qtable(self._handle, _ptr(values), values.size):
            _check_rl_error("Could not export Q-table")
            raise NNError("Could not export Q-table")
        return float(values.reshape(self.states, self.actions)[state, action])

    def set_qvalue(self, state: int, action: int, value: float) -> None:
        self._check_state(state)
        if not isinstance(action, int) or not 0 <= action < self.actions:
            raise IndexError(f"action must be in [0, {self.actions})")
        if not np.isfinite(value):
            raise ValueError("value must be finite")
        values = self.export_qtable()
        values[state, action] = value
        self.import_qtable(values)

    def update(self, state: int, action: int, reward: float, next_state: int,
               done: bool = False) -> None:
        self._check_state(state)
        self._check_state(next_state)
        if not isinstance(action, int) or not 0 <= action < self.actions:
            raise IndexError(f"action must be in [0, {self.actions})")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_update_agent(self._handle, state, action, reward, next_state, int(done))
        _check_rl_error("Could not update Q-learning agent")
        if self.training:
            if self._epsilon_config[4]:
                _ffi.lib.rl_update_agent_epsilon_step(self._handle)
            elif done:
                _ffi.lib.rl_update_agent_epsilon_episode(self._handle)

    @property
    def policy(self) -> PolicyType:
        if not self._handle:
            raise RuntimeError("QLearningAgent is closed")
        policy = _ffi.lib.rl_get_agent_policy(self._handle)
        _check_rl_error("Could not read agent policy")
        return PolicyType(policy)

    def set_policy(self, policy: PolicyType, epsilon: float = 0.1) -> None:
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between zero and one")
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_agent_policy(self._handle, int(policy), epsilon)
        _check_rl_error("Could not set agent policy")

    def set_epsilon_decay(self, start: float, minimum: float, rate: float,
                          decay: EpsilonDecay = EpsilonDecay.LINEAR,
                          *, per_step: bool = True) -> None:
        if not all(np.isfinite(v) for v in (start, minimum, rate)) or rate < 0:
            raise ValueError("epsilon decay values must be finite and rate non-negative")
        if not 0 <= minimum <= start <= 1:
            raise ValueError("epsilon values must satisfy 0 <= minimum <= start <= 1")
        _ffi.lib.rl_clear_last_error()
        ok = _ffi.lib.rl_set_agent_epsilon_decay(
            self._handle, start, minimum, rate, int(decay), int(per_step))
        if not ok:
            _check_rl_error("Could not configure epsilon decay")
            raise ValueError("Invalid epsilon decay configuration")
        self._epsilon_config = (start, minimum, rate, decay, per_step)

    @property
    def epsilon(self) -> float:
        self._check_state(0)
        _ffi.lib.rl_clear_last_error()
        value = float(_ffi.lib.rl_get_agent_epsilon(self._handle))
        _check_rl_error("Could not read epsilon")
        return value

    @property
    def training(self) -> bool:
        self._check_state(0)
        _ffi.lib.rl_clear_last_error()
        value = bool(_ffi.lib.rl_get_agent_training(self._handle))
        _check_rl_error("Could not read training mode")
        return value

    @training.setter
    def training(self, value: bool) -> None:
        self._check_state(0)
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_agent_training(self._handle, int(value))
        _check_rl_error("Could not set training mode")

    @property
    def learning_rate(self) -> float:
        self._check_state(0)
        _ffi.lib.rl_clear_last_error()
        value = float(_ffi.lib.rl_get_agent_learning_rate(self._handle))
        _check_rl_error("Could not read learning rate")
        return value

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        if not np.isfinite(value) or value <= 0:
            raise ValueError("learning_rate must be finite and positive")
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_agent_learning_rate(self._handle, value)
        _check_rl_error("Could not set learning rate")

    @property
    def discount_factor(self) -> float:
        self._check_state(0)
        _ffi.lib.rl_clear_last_error()
        value = float(_ffi.lib.rl_get_agent_discount_factor(self._handle))
        _check_rl_error("Could not read discount factor")
        return value

    @discount_factor.setter
    def discount_factor(self, value: float) -> None:
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("discount_factor must be between zero and one")
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_agent_discount_factor(self._handle, value)
        _check_rl_error("Could not set discount factor")

    @property
    def telemetry(self) -> QLearningTelemetry:
        self._check_state(0)
        h = self._handle
        _ffi.lib.rl_clear_last_error()
        result = QLearningTelemetry(
            int(_ffi.lib.rl_get_agent_episode_count(h)),
            float(_ffi.lib.rl_get_agent_last_reward(h)),
            float(_ffi.lib.rl_get_agent_average_reward(h)),
            int(_ffi.lib.rl_get_agent_last_episode_length(h)),
            float(_ffi.lib.rl_get_agent_average_episode_length(h)),
        )
        _check_rl_error("Could not read Q-learning telemetry")
        return result

    def notify_episode_end(self) -> None:
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_notify_agent_episode_end(self._handle)
        _check_rl_error("Could not finalize episode")

    def set_reward_clip(self, enabled: bool, minimum: float, maximum: float) -> None:
        if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum > maximum:
            raise ValueError("minimum cannot exceed maximum")
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_agent_reward_clip(self._handle, int(enabled), minimum, maximum)
        _check_rl_error("Could not configure reward clipping")

    def set_reward_normalization(self, enabled: bool, scale: float) -> None:
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError("scale must be finite and positive")
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_set_agent_reward_normalization(self._handle, int(enabled), scale)
        _check_rl_error("Could not configure reward normalization")

    def export_qtable(self) -> np.ndarray:
        size = self.states * self.actions
        values = np.empty(size, dtype=np.float32)
        _ffi.lib.rl_clear_last_error()
        if not _ffi.lib.rl_export_agent_qtable(self._handle, _ptr(values), size):
            _check_rl_error("Could not export Q-table")
            raise NNError("Could not export Q-table")
        return values.reshape(self.states, self.actions)

    def import_qtable(self, values: ArrayLike) -> None:
        array = np.ascontiguousarray(values, dtype=np.float32)
        if array.size != self.states * self.actions:
            raise ValueError("Q-table dimensions do not match the agent")
        _ffi.lib.rl_clear_last_error()
        if not _ffi.lib.rl_import_agent_qtable(self._handle, _ptr(array), array.size):
            _check_rl_error("Could not import Q-table")
            raise NNError("Could not import Q-table")

    def reset(self) -> None:
        _ffi.lib.rl_clear_last_error()
        _ffi.lib.rl_clear_agent_qtable(self._handle)
        _check_rl_error("Could not clear Q-table")
        _ffi.lib.rl_reset_agent_epsilon(self._handle)
        _check_rl_error("Could not reset epsilon")

    def save(self, path: str | Path) -> None:
        _ffi.lib.rl_clear_last_error()
        if not _ffi.lib.rl_save_agent(self._handle, str(path).encode()):
            _check_rl_error("Could not save Q-learning agent")
            raise NNError("Could not save Q-learning agent")

    @classmethod
    def load(cls, path: str | Path) -> QLearningAgent:
        _ffi.lib.rl_clear_last_error()
        handle = _ffi.lib.rl_load_agent(str(path).encode())
        if not handle:
            _check_rl_error("Could not load Q-learning agent")
            raise NNError("Could not load Q-learning agent")
        return cls._from_owned(handle)

    def _check_state(self, state: int) -> None:
        if not self._handle:
            raise RuntimeError("QLearningAgent is closed")
        if not isinstance(state, int) or not 0 <= state < self.states:
            raise IndexError(f"state must be in [0, {self.states})")

    def close(self) -> None:
        if self._finalizer.alive:
            self._finalizer()
            self._handle = None

    def __enter__(self) -> QLearningAgent:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class PPOAgent:
    """PPO agent over two NNW models. Action/state arrays are batched."""

    def __init__(self, actor: Sequential, critic: Sequential, *, action_space: ActionSpace,
                 num_envs: int, rollout_steps: int, minibatch_size: int,
                 multi_discrete_sizes: tuple[int, ...] | list[int] = (),
                 optimizer: enums.Optimizer = enums.Optimizer.ADAMW,
                 learning_rate: float = 3e-4, gamma: float = 0.99,
                 gae_lambda: float = 0.95, clip_range: float = 0.2,
                 value_loss_coef: float = 0.5, entropy_coef: float = 0.01,
                 max_grad_norm: float = 0.5, epochs: int = 4):
        if not actor._handle or not critic._handle:
            raise ValueError("PPO actor and critic must be open")
        if actor.input_dim != critic.input_dim or actor.input_dim <= 0:
            raise ValueError("PPO actor and critic must have matching state dimensions")
        for name, value in (("num_envs", num_envs), ("rollout_steps", rollout_steps),
                            ("minibatch_size", minibatch_size), ("epochs", epochs)):
            _positive_int(value, name)
        self.actor, self.critic = actor, critic
        self.num_envs, self.state_dim = num_envs, actor.input_dim
        self.action_space = ActionSpace(action_space)
        sizes = tuple(int(size) for size in multi_discrete_sizes)
        if self.action_space == ActionSpace.DISCRETE:
            self.action_dim = 1
        elif self.action_space == ActionSpace.MULTI_DISCRETE:
            if not sizes or any(size < 2 for size in sizes) or sum(sizes) != actor.output_dim:
                raise ValueError("multi-discrete sizes must sum to actor output_dim")
            self.action_dim = len(sizes)
        else:
            self.action_dim = actor.output_dim
        if self.action_dim == 0:
            raise ValueError("PPO actor must have an output layer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(gamma) or not np.isfinite(gae_lambda) or not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be between zero and one")
        if not np.isfinite(clip_range) or clip_range <= 0:
            raise ValueError("clip_range must be finite and positive")
        size_array = (ctypes.c_size_t * len(sizes))(*sizes) if sizes else None
        self._handle = _ffi.lib.rl_ppo_create_agent(
            actor._handle, critic._handle, int(self.action_space), size_array, len(sizes),
            int(optimizer), num_envs, rollout_steps, learning_rate, gamma, gae_lambda,
            clip_range, value_loss_coef, entropy_coef, max_grad_norm, epochs, minibatch_size)
        if not self._handle:
            _check_ppo_error("Could not create PPO agent")
            raise NNError("Could not create PPO agent; check models and configuration")
        self._finalizer = weakref.finalize(self, _ffi.lib.rl_ppo_free_agent, self._handle)
        self._callback = None
        self._callback_errors: list[BaseException] = []

    @property
    def learning_rate(self) -> float:
        """The optimizers' learning rate; assign to it between updates to decay it."""
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        return float(_ffi.lib.rl_ppo_get_learning_rate(self._handle))

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        if not np.isfinite(value) or value <= 0:
            raise ValueError("learning_rate must be finite and positive")
        _ffi.lib.rl_ppo_set_learning_rate(self._handle, float(value))
        _check_ppo_error("Could not set learning rate")

    @property
    def training(self) -> bool:
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        return bool(_ffi.lib.rl_ppo_get_training(self._handle))

    @training.setter
    def training(self, enabled: bool) -> None:
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        _ffi.lib.rl_ppo_set_training(self._handle, int(enabled))

    def set_update_callback(self, callback: Callable[[PPOUpdate], None] | None,
                            *, include_state: bool = True) -> None:
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")
        if callback is None:
            self._callback = None
            self._callback_errors = []
            _ffi.lib.rl_ppo_set_update_callback(self._handle, _ffi.PPOUpdateCallback(), None)
            return
        self._callback_errors.clear()

        def dispatch(policy_loss, value_loss, entropy, epoch, step,
                     actor_handle, critic_handle, _user_data):
            try:
                actor_state = self.actor.inspect() if include_state else None
                critic_state = self.critic.inspect() if include_state else None
                callback(PPOUpdate(float(policy_loss), float(value_loss), float(entropy),
                                   int(epoch), int(step), actor_state, critic_state))
            except BaseException as exc:
                self._callback_errors.append(exc)

        self._callback = _ffi.PPOUpdateCallback(dispatch)
        _ffi.lib.rl_ppo_set_update_callback(self._handle, self._callback, None)

    def collect_step(self, states: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        state_array = _float_array(states, "states")
        if state_array.shape != (self.num_envs, self.state_dim):
            raise ValueError(f"states must have shape ({self.num_envs}, {self.state_dim})")
        actions = np.empty((self.num_envs, self.action_dim), dtype=np.float32)
        log_probs = np.empty((self.num_envs,), dtype=np.float32)
        values = np.empty((self.num_envs,), dtype=np.float32)
        _ffi.lib.rl_ppo_clear_last_error()
        _ffi.lib.rl_ppo_collect_step(self._handle, _ptr(state_array), self.num_envs,
                                     _ptr(actions), _ptr(log_probs), _ptr(values))
        _check_ppo_error("Could not collect PPO step")
        return actions, log_probs, values

    def store_transition(self, states: ArrayLike, actions: ArrayLike, log_probs: ArrayLike,
                         rewards: ArrayLike, terminals: ArrayLike, values: ArrayLike) -> None:
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        state_array = _float_array(states, "states")
        action_array = _float_array(actions, "actions")
        arrays = [_float_array(v, name) for v, name in ((log_probs, "log_probs"),
                  (rewards, "rewards"), (terminals, "terminals"), (values, "values"))]
        if state_array.shape != (self.num_envs, self.state_dim):
            raise ValueError("states dimensions do not match PPO agent")
        if action_array.size != self.num_envs * self.action_dim or any(a.size != self.num_envs for a in arrays):
            raise ValueError("transition dimensions do not match PPO agent")
        action_array = np.ascontiguousarray(action_array.reshape(self.num_envs, self.action_dim))
        flat = [np.ascontiguousarray(a.reshape(-1)) for a in arrays]
        _ffi.lib.rl_ppo_clear_last_error()
        _ffi.lib.rl_ppo_store_transition(self._handle, _ptr(state_array), self.num_envs,
                                         _ptr(action_array), *(_ptr(a) for a in flat))
        _check_ppo_error("Could not store PPO transition")

    def train(self, next_values: ArrayLike, next_terminals: ArrayLike) -> None:
        if not self._handle:
            raise RuntimeError("PPOAgent is closed")
        next_values = _float_array(next_values, "next_values").reshape(-1)
        next_terminals = _float_array(next_terminals, "next_terminals").reshape(-1)
        if next_values.size != self.num_envs or next_terminals.size != self.num_envs:
            raise ValueError("bootstrap arrays must have one value per environment")
        _ffi.lib.rl_ppo_clear_last_error()
        _ffi.lib.rl_ppo_train(self._handle, _ptr(next_values), self.num_envs,
                              _ptr(next_terminals))
        _check_ppo_error("Could not train PPO agent")
        if self._callback_errors:
            error = self._callback_errors.pop(0)
            self._callback_errors.clear()
            raise error

    def close(self) -> None:
        if self._finalizer.alive:
            self._finalizer()
            self._handle = None
            self._callback = None

    def __enter__(self) -> PPOAgent:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
