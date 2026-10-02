using System;
using NNW.Interop;

namespace NNW.Core.RL
{
    public sealed class QTable : IDisposable
    {
        private NativeQTableHandle _handle;
        private bool _disposed;

        public uint NumStates { get; private set; }
        public uint NumActions { get; private set; }

        internal QTable(NativeQTableHandle handle, uint numStates, uint numActions)
        {
            _handle = handle ?? throw new ArgumentNullException(nameof(handle));
            NumStates = numStates;
            NumActions = numActions;
        }

        internal static QTable FromNative(IntPtr ptr, uint statesNum, uint actionsNum, bool ownsHandle = true)
        {
            if (ptr == IntPtr.Zero) throw new ArgumentNullException(nameof(ptr));
            return new QTable(new NativeQTableHandle(ptr, ownsHandle), statesNum, actionsNum);
        }

        public QTable(uint numStates, uint numActions)
        {
            NumStates = numStates;
            NumActions = numActions;
            IntPtr ptr = RLInterop.rl_create_qtable(new UIntPtr(numStates), new UIntPtr(numActions));
            if (ptr == IntPtr.Zero)
            {
                RLInterop.ThrowIfError("Could not create Q-table");
                throw new InvalidOperationException("Could not create Q-table");
            }
            _handle = new NativeQTableHandle(ptr);
        }

        public float Get(uint state, uint action)
        {
            if (_disposed) throw new ObjectDisposedException("QTable");
            RLInterop.ClearError();
            float value = RLInterop.rl_get_qtable(_handle.DangerousGetHandle(), new UIntPtr(state), new UIntPtr(action));
            RLInterop.ThrowIfError("Could not read Q-table");
            return value;
        }
        
        public void Set(uint state, uint action, float value)
        {
            if (_disposed) throw new ObjectDisposedException("QTable");
            RLInterop.ClearError();
            RLInterop.rl_set_qtable(_handle.DangerousGetHandle(), new UIntPtr(state), new UIntPtr(action), value);
            RLInterop.ThrowIfError("Could not update Q-table");
        }

        internal NativeQTableHandle NativeHandle => _handle;

        public bool Save(string path)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(QTable));
            RLInterop.ClearError();
            bool success = RLInterop.rl_qtable_save(_handle.DangerousGetHandle(), path);
            if (!success) RLInterop.ThrowIfError("Could not save Q-table");
            return success;
        }

        public static QTable Load(string path)
        {
            RLInterop.ClearError();
            IntPtr ptr = RLInterop.rl_qtable_load(path);
            if (ptr == IntPtr.Zero) throw new InvalidOperationException("Failed to load QTable from path.");

            UIntPtr s = RLInterop.rl_get_qtable_states(ptr);
            UIntPtr a = RLInterop.rl_get_qtable_actions(ptr);
            return FromNative(ptr, (uint)s.ToUInt64(), (uint)a.ToUInt64());
        }

        private void ThrowIfDisposed()
        {
            if (_disposed) throw new ObjectDisposedException(nameof(QTable));
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _handle?.Dispose();
            _handle = null!;
            GC.SuppressFinalize(this);
        }
    }
}
