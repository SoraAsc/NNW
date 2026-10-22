using System;
using System.Runtime.InteropServices;
using NNW.Core.RL;

namespace NNW.Interop
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void RL_PPOUpdateCallback(float policyLoss, float valueLoss,
        float entropy, UIntPtr epoch, UIntPtr step, IntPtr actor, IntPtr critic, IntPtr userData);

    [StructLayout(LayoutKind.Sequential)]
    internal struct RL_EpsilonDecayConfig
    {
        public double start, minimum, rate;
        public int type, per_step;
    }

    internal static class RLInterop
    {
        private const string LIB_NAME = "nn";

        static RLInterop()
        {
            NativeNNResolver.EnsureLoaded();
        }

        public static void ClearError() { rl_clear_last_error(); rl_ppo_clear_last_error(); }
        public static void ThrowIfError(string operation)
        {
            IntPtr ptr = rl_get_last_error();
            bool ppoError = false;
            if (ptr == IntPtr.Zero || Marshal.ReadByte(ptr) == 0)
            {
                ptr = rl_ppo_get_last_error_for_error_check();
                ppoError = ptr != IntPtr.Zero && Marshal.ReadByte(ptr) != 0;
            }
            if (ptr == IntPtr.Zero || Marshal.ReadByte(ptr) == 0) return;
            string message = Marshal.PtrToStringAnsi(ptr) ?? "Unknown RL error";
            if (ppoError) rl_ppo_clear_last_error_for_error_check(); else rl_clear_last_error();
            throw new InvalidOperationException(operation + ": " + message);
        }
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr rl_get_last_error();
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        private static extern void rl_clear_last_error();
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl, EntryPoint = "rl_ppo_get_last_error")]
        private static extern IntPtr rl_ppo_get_last_error_for_error_check();
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl, EntryPoint = "rl_ppo_clear_last_error")]
        private static extern void rl_ppo_clear_last_error_for_error_check();

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr rl_create_qtable(UIntPtr states_num, UIntPtr actions_num);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_free_qtable(IntPtr qtable);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern float rl_get_qtable(IntPtr qtable, UIntPtr state, UIntPtr action);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_set_qtable(IntPtr qtable, UIntPtr state, UIntPtr action, float value);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_get_qtable_states(IntPtr qtable);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_get_qtable_actions(IntPtr qtable);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool rl_qtable_save(IntPtr qtable, [MarshalAs(UnmanagedType.LPStr)] string path);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr rl_qtable_load([MarshalAs(UnmanagedType.LPStr)] string path);


        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr rl_create_agent(UIntPtr states_num, UIntPtr actions_num,
                                                     float learning_rate, float discount_factor);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_free_agent(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_choose_agent_action(IntPtr agent, UIntPtr state);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_update_agent(IntPtr agent, UIntPtr state, UIntPtr action,
                                                   float reward, UIntPtr next_state, int done);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern PolicyType rl_get_agent_policy(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_set_agent_policy(IntPtr agent, PolicyType policy_type, float epsilon);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern float rl_get_agent_learning_rate(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_set_agent_learning_rate(IntPtr agent, float lr);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern float rl_get_agent_discount_factor(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_set_agent_discount_factor(IntPtr agent, float gamma);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr rl_get_agent_qtable(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_get_agent_states(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_get_agent_actions(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool rl_export_agent_qtable(IntPtr agent, [Out] float[] output, UIntPtr count);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool rl_import_agent_qtable(IntPtr agent, float[] values, UIntPtr count);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_clear_agent_qtable(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_set_agent_reward_clip(IntPtr agent, int enabled, float min_val, float max_val);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_set_agent_reward_normalization(IntPtr agent, int enabled, float scale);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern double rl_get_agent_average_reward(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern double rl_get_agent_last_reward(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_get_agent_episode_count(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_get_agent_last_episode_length(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern double rl_get_agent_average_episode_length(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_notify_agent_episode_end(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool rl_set_agent_epsilon_decay(IntPtr agent, double start, double min, double rate, int type, int per_step);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool rl_get_agent_epsilon_decay(IntPtr agent, out RL_EpsilonDecayConfig config);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_update_agent_epsilon_step(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_update_agent_epsilon_episode(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern double rl_get_agent_epsilon(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_reset_agent_epsilon(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_set_agent_training(IntPtr agent, int training);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int rl_get_agent_training(IntPtr agent);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.I1)]
        public static extern bool rl_save_agent(IntPtr agent, [MarshalAs(UnmanagedType.LPStr)] string path);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr rl_load_agent([MarshalAs(UnmanagedType.LPStr)] string path);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr rl_ppo_create_agent(IntPtr actor, IntPtr critic, ActionSpace actionSpace,
            IntPtr actionSizes, UIntPtr actionSizesCount, NNW.Core.NN.Optimizer optimizer,
            UIntPtr numEnvs, UIntPtr rolloutSteps, float learningRate, float gamma, float gaeLambda,
            float clipRange, float valueLossCoef, float entropyCoef, float maxGradNorm,
            UIntPtr epochs, UIntPtr minibatchSize);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_ppo_free_agent(IntPtr agent);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr rl_ppo_get_last_error();
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_ppo_clear_last_error();
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_ppo_set_training(IntPtr agent, int training);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int rl_ppo_get_training(IntPtr agent);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_ppo_get_state_dim(IntPtr agent);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr rl_ppo_get_action_dim(IntPtr agent);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_ppo_set_update_callback(IntPtr agent, RL_PPOUpdateCallback? callback, IntPtr userData);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_ppo_collect_step(IntPtr agent, float[] states, UIntPtr batchSize,
            [Out] float[] actions, [Out] float[] logProbs, [Out] float[] values);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_ppo_store_transition(IntPtr agent, float[] states, UIntPtr batchSize,
            float[] actions, float[] logProbs, float[] rewards, float[] terminals, float[] values);
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void rl_ppo_train(IntPtr agent, float[] nextValues, UIntPtr batchSize, float[] nextTerminals);
    }
}
