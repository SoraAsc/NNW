using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using NNW.Core.NN;
using NNW.Interop;

namespace NNW.Core.RL
{
    public sealed record PPOUpdate(float PolicyLoss, float ValueLoss, float Entropy, ulong Epoch, ulong Step,
                                   ModelState Actor, ModelState Critic);

    public sealed class PPOAgent : IDisposable
    {
        private readonly Model _actor;
        private readonly Model _critic;
        private readonly IntPtr _actorPtr, _criticPtr;
        private bool _actorRef, _criticRef, _disposed;
        private readonly List<Exception> _callbackErrors = new();
        private RL_PPOUpdateCallback? _nativeCallback;
        private NativePPOAgentHandle _handle = null!;
        private Action<PPOUpdate>? _callback;
        public uint NumEnvs { get; }
        public uint StateDim { get; }
        public uint ActionDim { get; }

        private PPOAgent(Model actor, Model critic, uint numEnvs, uint actionDim)
        {
            _actor = actor;
            _critic = critic;
            NumEnvs = numEnvs;
            StateDim = actor.GetInputDim();
            ActionDim = actionDim;
            actor.NativeHandle.DangerousAddRef(ref _actorRef);
            critic.NativeHandle.DangerousAddRef(ref _criticRef);
            _actorPtr = actor.NativeHandle.DangerousGetHandle();
            _criticPtr = critic.NativeHandle.DangerousGetHandle();
        }

        public static PPOAgent Create(Model actor, Model critic, ActionSpace actionSpace, uint numEnvs,
                                      uint rolloutSteps, uint minibatchSize, uint epochs = 4,
                                      Optimizer optimizer = Optimizer.ADAMW, float learningRate = 3e-4f,
                                      float gamma = 0.99f, float gaeLambda = 0.95f, float clipRange = 0.2f,
                                      float valueLossCoef = 0.5f, float entropyCoef = 0.01f,
                                      float maxGradNorm = 0.5f, ulong[]? multiDiscreteSizes = null)
        {
            ArgumentNullException.ThrowIfNull(actor);
            ArgumentNullException.ThrowIfNull(critic);
            if (actor.GetInputDim() != critic.GetInputDim())
                throw new ArgumentException("Actor and critic input dimensions must match");
            if (numEnvs == 0 || rolloutSteps == 0 || minibatchSize == 0 || epochs == 0)
                throw new ArgumentOutOfRangeException(nameof(numEnvs));
            multiDiscreteSizes ??= Array.Empty<ulong>();
            uint actionDim = actionSpace switch
            {
                ActionSpace.Discrete => 1,
                ActionSpace.MultiDiscrete => checked((uint)multiDiscreteSizes.Length),
                _ => actor.GetOutputDim(),
            };
            if (actionDim == 0)
                throw new ArgumentException("Actor must have an output layer");
            IntPtr sizesPtr = IntPtr.Zero;
            if (multiDiscreteSizes.Length > 0)
            {
                sizesPtr = Marshal.AllocHGlobal(checked(multiDiscreteSizes.Length * IntPtr.Size));
                for (int i = 0; i < multiDiscreteSizes.Length; i++)
                    Marshal.WriteIntPtr(sizesPtr, i * IntPtr.Size,
                                        new IntPtr(checked((long)multiDiscreteSizes[i])));
            }
            var result = new PPOAgent(actor, critic, numEnvs, actionDim);
            try
            {
                IntPtr ptr = RLInterop.rl_ppo_create_agent(
                    result._actorPtr, result._criticPtr, actionSpace, sizesPtr,
                    new UIntPtr((uint)multiDiscreteSizes.Length), optimizer, new UIntPtr(numEnvs),
                    new UIntPtr(rolloutSteps), learningRate, gamma, gaeLambda, clipRange, valueLossCoef,
                    entropyCoef, maxGradNorm, new UIntPtr(epochs), new UIntPtr(minibatchSize));
                if (ptr == IntPtr.Zero)
                    throw NativeError("Could not create native PPO agent");
                result._handle = new NativePPOAgentHandle(ptr);
                return result;
            }
            catch
            {
                result.ReleaseModelRefs();
                throw;
            }
            finally
            {
                if (sizesPtr != IntPtr.Zero)
                    Marshal.FreeHGlobal(sizesPtr);
            }
        }

        public bool Training
        {
            get
            {
                ThrowIfDisposed();
                RLInterop.rl_ppo_clear_last_error();
                bool result = RLInterop.rl_ppo_get_training(_handle.DangerousGetHandle()) != 0;
                CheckNativeError("Could not read PPO training mode");
                return result;
            }
            set
            {
                ThrowIfDisposed();
                RLInterop.rl_ppo_clear_last_error();
                RLInterop.rl_ppo_set_training(_handle.DangerousGetHandle(), value ? 1 : 0);
                CheckNativeError("Could not set PPO training mode");
            }
        }

        public void SetUpdateCallback(Action<PPOUpdate>? callback)
        {
            ThrowIfDisposed();
            _callback = callback;
            _callbackErrors.Clear();
            if (callback == null)
            {
                _nativeCallback = null;
                RLInterop.rl_ppo_clear_last_error();
                RLInterop.rl_ppo_set_update_callback(_handle.DangerousGetHandle(), null, IntPtr.Zero);
                CheckNativeError("Could not clear PPO callback");
                return;
            }

            _nativeCallback = (policy, value, entropy, epoch, step, actor, critic, _) =>
            {
                try
                {
                    callback(new PPOUpdate(policy, value, entropy, epoch.ToUInt64(), step.ToUInt64(),
                                           _actor.Inspect(), _critic.Inspect()));
                }
                catch (Exception ex)
                {
                    _callbackErrors.Add(ex);
                }
            };
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_set_update_callback(_handle.DangerousGetHandle(), _nativeCallback, IntPtr.Zero);
            CheckNativeError("Could not set PPO callback");
        }

        public (float[] Actions, float[] LogProbs, float[] Values) CollectStep(float[] states)
        {
            ThrowIfDisposed();
            ValidateLength(states, checked((int)(NumEnvs * StateDim)), nameof(states));
            var actions = new float[checked((int)(NumEnvs * ActionDim))];
            var logProbs = new float[checked((int)NumEnvs)];
            var values = new float[checked((int)NumEnvs)];
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_collect_step(_handle.DangerousGetHandle(), states, new UIntPtr(NumEnvs), actions,
                                          logProbs, values);
            CheckNativeError("Could not collect PPO step");
            return (actions, logProbs, values);
        }

        public void StoreTransition(float[] states, float[] actions, float[] logProbs, float[] rewards,
                                    float[] terminals, float[] values)
        {
            ThrowIfDisposed();
            ValidateLength(states, checked((int)(NumEnvs * StateDim)), nameof(states));
            ValidateLength(actions, checked((int)(NumEnvs * ActionDim)), nameof(actions));
            ValidateLength(logProbs, checked((int)NumEnvs), nameof(logProbs));
            ValidateLength(rewards, checked((int)NumEnvs), nameof(rewards));
            ValidateLength(terminals, checked((int)NumEnvs), nameof(terminals));
            ValidateLength(values, checked((int)NumEnvs), nameof(values));
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_store_transition(_handle.DangerousGetHandle(), states, new UIntPtr(NumEnvs),
                                              actions, logProbs, rewards, terminals, values);
            CheckNativeError("Could not store PPO transition");
        }

        public void Train(float[] nextValues, float[] nextTerminals)
        {
            ThrowIfDisposed();
            ValidateLength(nextValues, checked((int)NumEnvs), nameof(nextValues));
            ValidateLength(nextTerminals, checked((int)NumEnvs), nameof(nextTerminals));
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_train(_handle.DangerousGetHandle(), nextValues, new UIntPtr(NumEnvs),
                                   nextTerminals);
            CheckNativeError("Could not train PPO agent");

            if (_callbackErrors.Count > 0)
            {
                var ex = _callbackErrors[0];
                _callbackErrors.Clear();
                throw new InvalidOperationException("PPO update callback failed", ex);
            }
        }

        private static void ValidateLength(float[] values, int expected, string name)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.Length != expected)
                throw new ArgumentException($"Expected {expected} values", name);
        }

        private static Exception NativeError(string prefix)
        {
            IntPtr ptr = RLInterop.rl_ppo_get_last_error();
            string message = Marshal.PtrToStringAnsi(ptr) ?? "unknown native error";
            RLInterop.rl_ppo_clear_last_error();
            return new InvalidOperationException(prefix + ": " + message);
        }

        private static void CheckNativeError(string prefix)
        {
            IntPtr error = RLInterop.rl_ppo_get_last_error();
            if (error != IntPtr.Zero && Marshal.ReadByte(error) != 0)
                throw NativeError(prefix);
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(PPOAgent));
        }

        private void ReleaseModelRefs()
        {
            if (_actorRef)
            {
                _actor.NativeHandle.DangerousRelease();
                _actorRef = false;
            }
            if (_criticRef)
            {
                _critic.NativeHandle.DangerousRelease();
                _criticRef = false;
            }
        }

        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            _handle?.Dispose();
            _nativeCallback = null;
            _callback = null;
            ReleaseModelRefs();
            GC.SuppressFinalize(this);
        }
    }
}
