using System;
using NNW.Interop;

namespace NNW.Core.RL
{
    public readonly record struct QLearningTelemetry(ulong EpisodeCount, double LastReward,
                                                     double AverageReward, ulong LastEpisodeLength,
                                                     double AverageEpisodeLength);

    public sealed class QLearningAgent : IDisposable
    {
        private NativeQLearningAgentHandle _handle;
        private bool _disposed;
        private bool _decayPerStep = true;

        public uint NumStates { get; private set; }
        public uint NumActions { get; private set; }

        private QLearningAgent(NativeQLearningAgentHandle handle, uint numStates, uint numActions,
                               bool configureDefaultPolicy = true)
        {
            _handle = handle ?? throw new ArgumentNullException(nameof(handle));
            NumStates = numStates;
            NumActions = numActions;
            if (configureDefaultPolicy)
                SetPolicy(PolicyType.EpsilonGreedy, 0.1f);
        }

        public static QLearningAgent Create(uint numStates, uint numActions, float learningRate = 0.1f,
                                            float discountFactor = 0.99f)
        {
            if (numStates == 0 || numActions == 0)
                throw new ArgumentOutOfRangeException("Q-learning dimensions must be positive");
            if (float.IsNaN(learningRate) || float.IsInfinity(learningRate) || learningRate <= 0 ||
                float.IsNaN(discountFactor) || float.IsInfinity(discountFactor) || discountFactor < 0 ||
                discountFactor > 1)
                throw new ArgumentException("Invalid Q-learning hyperparameters");
            RLInterop.ClearError();
            IntPtr ptr = RLInterop.rl_create_agent(new UIntPtr(numStates), new UIntPtr(numActions),
                                                   learningRate, discountFactor);

            if (ptr == IntPtr.Zero)
            {
                RLInterop.ThrowIfError("Failed to create Q-learning agent");
                throw new InvalidOperationException("Failed to create native QLearningAgent.");
            }
            return new QLearningAgent(new NativeQLearningAgentHandle(ptr), numStates, numActions);
        }

        public uint ChooseAction(uint state)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(QLearningAgent));
            if (state >= NumStates)
                throw new ArgumentOutOfRangeException(nameof(state));

            RLInterop.ClearError();
            UIntPtr result =
                RLInterop.rl_choose_agent_action(_handle.DangerousGetHandle(), new UIntPtr(state));
            RLInterop.ThrowIfError("Could not choose action");

            return checked((uint)result.ToUInt64());
        }

        public void Update(uint state, uint action, float reward, uint next_state, bool done = false)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            if (state >= NumStates || next_state >= NumStates || action >= NumActions)
                throw new ArgumentOutOfRangeException("state",
                                                      "State or action is outside the agent dimensions");
            if (float.IsNaN(reward) || float.IsInfinity(reward))
                throw new ArgumentOutOfRangeException(nameof(reward));
            RLInterop.ClearError();
            RLInterop.rl_update_agent(_handle.DangerousGetHandle(), new UIntPtr(state), new UIntPtr(action),
                                      reward, new UIntPtr(next_state), done ? 1 : 0);
            RLInterop.ThrowIfError("Could not update Q-learning agent");
            RLInterop.ClearError();
            bool training = RLInterop.rl_get_agent_training(_handle.DangerousGetHandle()) != 0;
            RLInterop.ThrowIfError("Could not read training mode");
            if (training)
            {
                if (_decayPerStep)
                    RLInterop.rl_update_agent_epsilon_step(_handle.DangerousGetHandle());
                else if (done)
                    RLInterop.rl_update_agent_epsilon_episode(_handle.DangerousGetHandle());
            }
        }

        public PolicyType GetPolicy()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(QLearningAgent));
            var policy = RLInterop.rl_get_agent_policy(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read agent policy");
            return policy;
        }

        public void SetPolicy(PolicyType type, float epsilon = 0.1f)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            if (type != PolicyType.Greedy && type != PolicyType.EpsilonGreedy)
                throw new ArgumentOutOfRangeException(nameof(type));
            if (float.IsNaN(epsilon) || float.IsInfinity(epsilon) || epsilon < 0 || epsilon > 1)
                throw new ArgumentOutOfRangeException(nameof(epsilon));
            RLInterop.ClearError();
            RLInterop.rl_set_agent_policy(_handle.DangerousGetHandle(), type, epsilon);
            RLInterop.ThrowIfError("Could not set agent policy");
        }

        public void SetRewardClip(bool enabled, float minVal, float maxVal)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            if (float.IsNaN(minVal) || float.IsInfinity(minVal) || float.IsNaN(maxVal) ||
                float.IsInfinity(maxVal) || minVal > maxVal)
                throw new ArgumentException("Invalid reward clipping range");
            RLInterop.ClearError();
            RLInterop.rl_set_agent_reward_clip(_handle.DangerousGetHandle(), enabled ? 1 : 0, minVal, maxVal);
            RLInterop.ThrowIfError("Could not configure reward clipping");
        }

        public void SetRewardNormalization(bool enabled, float scale)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            if (float.IsNaN(scale) || float.IsInfinity(scale) || scale <= 0)
                throw new ArgumentOutOfRangeException(nameof(scale));
            RLInterop.ClearError();
            RLInterop.rl_set_agent_reward_normalization(_handle.DangerousGetHandle(), enabled ? 1 : 0, scale);
            RLInterop.ThrowIfError("Could not configure reward normalization");
        }

        public double GetAverageReward()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            double value = RLInterop.rl_get_agent_average_reward(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read average reward");
            return value;
        }

        public double GetLastEpisodeReward()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            double value = RLInterop.rl_get_agent_last_reward(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read last reward");
            return value;
        }

        public ulong GetEpisodeCount()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            UIntPtr v = RLInterop.rl_get_agent_episode_count(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read episode count");
            return v.ToUInt64();
        }

        public ulong GetLastEpisodeLength()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            UIntPtr v = RLInterop.rl_get_agent_last_episode_length(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read episode length");
            return v.ToUInt64();
        }

        public double GetAverageEpisodeLength()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            double value = RLInterop.rl_get_agent_average_episode_length(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read average episode length");
            return value;
        }

        public QLearningTelemetry Telemetry =>
            new(GetEpisodeCount(), GetLastEpisodeReward(), GetAverageReward(), GetLastEpisodeLength(),
                GetAverageEpisodeLength());

        public void NotifyEpisodeEnd()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            RLInterop.rl_notify_agent_episode_end(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not end episode");
        }

        public bool SetEpsilonDecay(double start, double min, double rate, EpsilonDecayType type,
                                    bool perStep = true)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            if (double.IsNaN(start) || double.IsInfinity(start) || double.IsNaN(min) ||
                double.IsInfinity(min) || double.IsNaN(rate) || double.IsInfinity(rate) || min < 0 ||
                min > start || start > 1 || rate < 0)
                throw new ArgumentException("Invalid epsilon decay configuration");
            RLInterop.ClearError();
            bool configured = RLInterop.rl_set_agent_epsilon_decay(_handle.DangerousGetHandle(), start, min,
                                                                   rate, (int)type, perStep ? 1 : 0);
            RLInterop.ThrowIfError("Could not configure epsilon decay");
            if (configured)
                _decayPerStep = perStep;
            return configured;
        }

        public void UpdateEpsilonStep()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            RLInterop.rl_update_agent_epsilon_step(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not decay epsilon by step");
        }

        public void UpdateEpsilonEpisode()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            RLInterop.rl_update_agent_epsilon_episode(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not decay epsilon by episode");
        }

        public double GetEpsilon()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            double value = RLInterop.rl_get_agent_epsilon(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read epsilon");
            return value;
        }

        public void ResetEpsilon()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            RLInterop.rl_reset_agent_epsilon(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not reset epsilon");
        }

        public void Reset()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(QLearningAgent));
            IntPtr agent = _handle.DangerousGetHandle();
            RLInterop.ClearError();
            RLInterop.rl_clear_agent_qtable(agent);
            RLInterop.ThrowIfError("Could not clear Q-table");
            RLInterop.ClearError();
            RLInterop.rl_reset_agent_epsilon(agent);
            RLInterop.ThrowIfError("Could not reset epsilon");
        }

        public void SetTraining(bool training)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            RLInterop.rl_set_agent_training(_handle.DangerousGetHandle(), training ? 1 : 0);
            RLInterop.ThrowIfError("Could not set training mode");
        }

        public bool IsTraining()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            bool value = RLInterop.rl_get_agent_training(_handle.DangerousGetHandle()) != 0;
            RLInterop.ThrowIfError("Could not read training mode");
            return value;
        }

        public float GetLearningRate()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            float result = RLInterop.rl_get_agent_learning_rate(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read learning rate");
            return result;
        }

        public void SetLearningRate(float lr)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            if (float.IsNaN(lr) || float.IsInfinity(lr) || lr <= 0)
                throw new ArgumentOutOfRangeException(nameof(lr));
            RLInterop.ClearError();
            RLInterop.rl_set_agent_learning_rate(_handle.DangerousGetHandle(), lr);
            RLInterop.ThrowIfError("Could not set learning rate");
        }

        public float GetDiscountFactor()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            float result = RLInterop.rl_get_agent_discount_factor(_handle.DangerousGetHandle());
            RLInterop.ThrowIfError("Could not read discount factor");
            return result;
        }

        public void SetDiscountFactor(float gamma)
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            if (float.IsNaN(gamma) || float.IsInfinity(gamma) || gamma < 0 || gamma > 1)
                throw new ArgumentOutOfRangeException(nameof(gamma));
            RLInterop.ClearError();
            RLInterop.rl_set_agent_discount_factor(_handle.DangerousGetHandle(), gamma);
            RLInterop.ThrowIfError("Could not set discount factor");
        }

        public QTable GetQTable()
        {
            if (_disposed)
                throw new ObjectDisposedException("QLearningAgent");
            RLInterop.ClearError();
            var copy = new QTable(NumStates, NumActions);
            float[,] values = ExportQTable();
            for (uint state = 0; state < NumStates; ++state)
                for (uint action = 0; action < NumActions; ++action)
                    copy.Set(state, action, values[state, action]);
            return copy;
        }

        public float[,] ExportQTable()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(QLearningAgent));
            var flat = new float[checked((int)(NumStates * NumActions))];
            RLInterop.ClearError();
            if (!RLInterop.rl_export_agent_qtable(_handle.DangerousGetHandle(), flat,
                                                  new UIntPtr((uint)flat.Length)))
            {
                RLInterop.ThrowIfError("Could not export Q-table");
                throw new InvalidOperationException("Failed to export Q-table");
            }
            var table = new float[checked((int)NumStates), checked((int)NumActions)];
            for (int s = 0; s < NumStates; s++)
                for (int a = 0; a < NumActions; a++)
                    table[s, a] = flat[s * NumActions + a];
            return table;
        }

        public void ImportQTable(float[,] table)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(QLearningAgent));
            if (table.GetLength(0) != NumStates || table.GetLength(1) != NumActions)
                throw new ArgumentException("Q-table dimensions do not match the agent", nameof(table));
            var flat = new float[checked((int)(NumStates * NumActions))];
            for (int s = 0; s < NumStates; s++)
                for (int a = 0; a < NumActions; a++)
                    flat[s * NumActions + a] = table[s, a];
            RLInterop.ClearError();
            if (!RLInterop.rl_import_agent_qtable(_handle.DangerousGetHandle(), flat,
                                                  new UIntPtr((uint)flat.Length)))
            {
                RLInterop.ThrowIfError("Could not import Q-table");
                throw new InvalidOperationException("Failed to import Q-table");
            }
        }

        internal NativeQLearningAgentHandle NativeHandle => _handle;

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(QLearningAgent));
        }

        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            _handle?.Dispose();
            _handle = null!;
            GC.SuppressFinalize(this);
        }

        public bool Save(string path)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(QLearningAgent));
            RLInterop.ClearError();
            bool success = RLInterop.rl_save_agent(_handle.DangerousGetHandle(), path);
            if (!success)
                RLInterop.ThrowIfError("Could not save Q-learning agent");
            return success;
        }

        public static QLearningAgent Load(string path)
        {
            RLInterop.ClearError();
            IntPtr ptr = RLInterop.rl_load_agent(path);
            if (ptr == IntPtr.Zero)
            {
                RLInterop.ThrowIfError("Could not load Q-learning agent");
                throw new InvalidOperationException("Failed to load QLearningAgent from path.");
            }

            UIntPtr states = RLInterop.rl_get_agent_states(ptr);
            UIntPtr actions = RLInterop.rl_get_agent_actions(ptr);
            RLInterop.ThrowIfError("Could not read loaded agent dimensions");

            var result =
                new QLearningAgent(new NativeQLearningAgentHandle(ptr), checked((uint)states.ToUInt64()),
                                   checked((uint)actions.ToUInt64()), false);
            if (RLInterop.rl_get_agent_epsilon_decay(ptr, out var decay))
                result._decayPerStep = decay.per_step != 0;
            return result;
        }
    }
}
