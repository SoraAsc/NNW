using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using AOT;
using NNW.Core.NN;
using NNW.Interop;

namespace NNW.Core.RL
{
    public sealed class PPOUpdate
    {
        public float PolicyLoss { get; private set; }
        public float ValueLoss { get; private set; }
        public float Entropy { get; private set; }
        public ulong Epoch { get; private set; }
        public ulong Step { get; private set; }
        public ModelState Actor { get; private set; }
        public ModelState Critic { get; private set; }
        public PPOUpdate(float policy, float value, float entropy, ulong epoch, ulong step, ModelState actor,
                         ModelState critic)
        {
            PolicyLoss = policy;
            ValueLoss = value;
            Entropy = entropy;
            Epoch = epoch;
            Step = step;
            Actor = actor;
            Critic = critic;
        }
    }

    public sealed class PPOAgentConfig
    {
        public ActionSpace ActionSpace = ActionSpace.Discrete;
        public ulong[] MultiDiscreteSizes = new ulong[0];
        public uint NumEnvs = 1, RolloutSteps = 128, MinibatchSize = 64, Epochs = 4;
        public Optimizer Optimizer = Optimizer.ADAMW;
        public float LearningRate = 3e-4f, Gamma = 0.99f, GaeLambda = 0.95f;
        public float ClipRange = 0.2f, ValueLossCoef = 0.5f, EntropyCoef = 0.01f, MaxGradNorm = 0.5f;
    }

    public sealed class PPOAgent : IDisposable
    {
        private sealed class CallbackContext
        {
            public PPOAgent Owner;
            public Action<PPOUpdate> Callback;
        }

        private static readonly RL_PPOUpdateCallback NativeCallback = OnNativeUpdate;
        private readonly Model actor, critic;
        private readonly IntPtr actorPtr, criticPtr;
        private bool actorRef, criticRef, disposed;
        private NativePPOAgentHandle handle;
        private GCHandle callbackContext;
        private readonly List<Exception> callbackErrors = new List<Exception>();
        public uint NumEnvs { get; private set; }
        public uint StateDim { get; private set; }
        public uint ActionDim { get; private set; }

        private PPOAgent(Model actorModel, Model criticModel, uint numEnvs, uint actionDim)
        {
            actor = actorModel;
            critic = criticModel;
            NumEnvs = numEnvs;
            ActionDim = actionDim;
            StateDim = actor.GetInputDim();
            actor.NativeHandle.DangerousAddRef(ref actorRef);
            critic.NativeHandle.DangerousAddRef(ref criticRef);
            actorPtr = actor.NativeHandle.DangerousGetHandle();
            criticPtr = critic.NativeHandle.DangerousGetHandle();
        }

        public static PPOAgent Create(Model actor, Model critic, PPOAgentConfig config)
        {
            if (actor == null || critic == null || config == null)
                throw new ArgumentNullException();
            if (actor.GetInputDim() != critic.GetInputDim())
                throw new ArgumentException("Actor and critic input dimensions must match");
            if (config.NumEnvs == 0 || config.RolloutSteps == 0 || config.MinibatchSize == 0 ||
                config.Epochs == 0)
                throw new ArgumentOutOfRangeException("PPO dimensions must be positive");
            if (config.MultiDiscreteSizes == null)
                config.MultiDiscreteSizes = new ulong[0];
            uint actionDim = config.ActionSpace == ActionSpace.Discrete ? 1u
                             : config.ActionSpace == ActionSpace.MultiDiscrete
                                 ? (uint)config.MultiDiscreteSizes.Length
                                 : actor.GetOutputDim();
            if (actionDim == 0)
                throw new ArgumentException("Actor must have an output layer");
            IntPtr sizes = IntPtr.Zero;
            if (config.MultiDiscreteSizes.Length > 0)
            {
                sizes = Marshal.AllocHGlobal(config.MultiDiscreteSizes.Length * IntPtr.Size);
                for (int i = 0; i < config.MultiDiscreteSizes.Length; ++i)
                    Marshal.WriteIntPtr(sizes, i * IntPtr.Size,
                                        new IntPtr((long)config.MultiDiscreteSizes[i]));
            }
            PPOAgent result = new PPOAgent(actor, critic, config.NumEnvs, actionDim);
            try
            {
                IntPtr ptr = RLInterop.rl_ppo_create_agent(
                    result.actorPtr, result.criticPtr, config.ActionSpace, sizes,
                    new UIntPtr((uint)config.MultiDiscreteSizes.Length), config.Optimizer,
                    new UIntPtr(config.NumEnvs), new UIntPtr(config.RolloutSteps), config.LearningRate,
                    config.Gamma, config.GaeLambda, config.ClipRange, config.ValueLossCoef,
                    config.EntropyCoef, config.MaxGradNorm, new UIntPtr(config.Epochs),
                    new UIntPtr(config.MinibatchSize));
                if (ptr == IntPtr.Zero)
                    throw NativeError("Failed to create PPO agent");
                result.handle = new NativePPOAgentHandle(ptr);
                return result;
            }
            catch
            {
                result.ReleaseModelRefs();
                throw;
            }
            finally
            {
                if (sizes != IntPtr.Zero)
                    Marshal.FreeHGlobal(sizes);
            }
        }

        public bool Training
        {
            get
            {
                ThrowIfDisposed();
                RLInterop.rl_ppo_clear_last_error();
                bool result = RLInterop.rl_ppo_get_training(handle.DangerousGetHandle()) != 0;
                CheckNativeError("Could not read PPO training mode");
                return result;
            }
            set
            {
                ThrowIfDisposed();
                RLInterop.rl_ppo_clear_last_error();
                RLInterop.rl_ppo_set_training(handle.DangerousGetHandle(), value ? 1 : 0);
                CheckNativeError("Could not set PPO training mode");
            }
        }

        public void SetUpdateCallback(Action<PPOUpdate> callback)
        {
            ThrowIfDisposed();
            callbackErrors.Clear();
            ClearUpdateCallback();
            if (callback == null)
                return;
            callbackContext = GCHandle.Alloc(new CallbackContext { Owner = this, Callback = callback });
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_set_update_callback(handle.DangerousGetHandle(), NativeCallback,
                                                 GCHandle.ToIntPtr(callbackContext));
            CheckNativeError("Could not set PPO callback");
        }

        [MonoPInvokeCallback(typeof(RL_PPOUpdateCallback))]
        private static void OnNativeUpdate(float policy, float value, float entropy, UIntPtr epoch,
                                           UIntPtr step, IntPtr actorHandle, IntPtr criticHandle,
                                           IntPtr userData)
        {
            if (userData == IntPtr.Zero)
                return;
            var context = (CallbackContext)GCHandle.FromIntPtr(userData).Target;
            try
            {
                context.Callback(new PPOUpdate(policy, value, entropy, epoch.ToUInt64(), step.ToUInt64(),
                                               context.Owner.actor.Inspect(),
                                               context.Owner.critic.Inspect()));
            }
            catch (Exception ex)
            {
                context.Owner.callbackErrors.Add(ex);
            }
        }

        private void ClearUpdateCallback()
        {
            if (handle == null)
                return;
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_set_update_callback(handle.DangerousGetHandle(), null, IntPtr.Zero);
            CheckNativeError("Could not clear PPO callback");
            if (callbackContext.IsAllocated)
                callbackContext.Free();
        }

        public void CollectStep(float[] states, float[] actions, float[] logProbs, float[] values)
        {
            ThrowIfDisposed();
            Check(states, (int)(NumEnvs * StateDim), "states");
            Check(actions, (int)(NumEnvs * ActionDim), "actions");
            Check(logProbs, (int)NumEnvs, "logProbs");
            Check(values, (int)NumEnvs, "values");
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_collect_step(handle.DangerousGetHandle(), states, new UIntPtr(NumEnvs), actions,
                                          logProbs, values);
            CheckNativeError("Failed to collect PPO step");
        }

        public void StoreTransition(float[] states, float[] actions, float[] logProbs, float[] rewards,
                                    float[] terminals, float[] values)
        {
            ThrowIfDisposed();
            Check(states, (int)(NumEnvs * StateDim), "states");
            Check(actions, (int)(NumEnvs * ActionDim), "actions");
            Check(logProbs, (int)NumEnvs, "logProbs");
            Check(rewards, (int)NumEnvs, "rewards");
            Check(terminals, (int)NumEnvs, "terminals");
            Check(values, (int)NumEnvs, "values");
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_store_transition(handle.DangerousGetHandle(), states, new UIntPtr(NumEnvs),
                                              actions, logProbs, rewards, terminals, values);
            CheckNativeError("Failed to store PPO transition");
        }

        public void Train(float[] nextValues, float[] nextTerminals)
        {
            ThrowIfDisposed();
            Check(nextValues, (int)NumEnvs, "nextValues");
            Check(nextTerminals, (int)NumEnvs, "nextTerminals");
            RLInterop.rl_ppo_clear_last_error();
            RLInterop.rl_ppo_train(handle.DangerousGetHandle(), nextValues, new UIntPtr(NumEnvs),
                                   nextTerminals);
            CheckNativeError("Failed to train PPO agent");
            if (callbackErrors.Count > 0)
            {
                Exception ex = callbackErrors[0];
                callbackErrors.Clear();
                throw new InvalidOperationException("PPO callback failed", ex);
            }
        }

        private static void Check(float[] values, int length, string name)
        {
            if (values == null || values.Length != length)
                throw new ArgumentException("Invalid buffer length", name);
        }
        private static Exception NativeError(string prefix)
        {
            string message =
                Marshal.PtrToStringAnsi(RLInterop.rl_ppo_get_last_error()) ?? "unknown native error";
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
            if (disposed)
                throw new ObjectDisposedException("PPOAgent");
        }
        private void ReleaseModelRefs()
        {
            if (actorRef)
            {
                actor.NativeHandle.DangerousRelease();
                actorRef = false;
            }
            if (criticRef)
            {
                critic.NativeHandle.DangerousRelease();
                criticRef = false;
            }
        }
        public void Dispose()
        {
            if (disposed)
                return;
            ClearUpdateCallback();
            disposed = true;
            if (handle != null)
                handle.Dispose();
            ReleaseModelRefs();
            GC.SuppressFinalize(this);
        }
    }
}
