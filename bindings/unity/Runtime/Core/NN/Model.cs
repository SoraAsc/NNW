using System;
using NNW.Interop;

namespace NNW.Core.NN
{
    public sealed class Model : IDisposable
    {
        private NativeModelHandle _handle;
        private bool _disposed;

        private Model(NativeModelHandle handle)
        {
            _handle = handle ?? throw new ArgumentNullException(nameof(handle));
        }

        public static Model Create(uint inputDim)
        {
            if (inputDim == 0) throw new ArgumentOutOfRangeException("inputDim");
            NNInterop.ClearError();
            IntPtr ptr = NNInterop.nn_create_model(new UIntPtr(inputDim));
            if (ptr == IntPtr.Zero)
            {
                NNInterop.ThrowIfError("Could not create model");
                throw new InvalidOperationException("Failed to create native model.");
            }

            return new Model(new NativeModelHandle(ptr));
        }

        public void AddDense(uint units, Activation activation)
        {
            ThrowIfDisposed();
            if (units == 0) throw new ArgumentOutOfRangeException("units");
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                NNInterop.nn_add_dense(_handle.DangerousGetHandle(), new UIntPtr(units), activation);
                NNInterop.ThrowIfError("Could not add dense layer");
            }
            finally
            {
                if (added) _handle.DangerousRelease();
            }
        }

        public float[,] Predict(float[,] X)
        {
            ThrowIfDisposed();

            uint nSamples = (uint)X.GetLength(0);
            uint xDim = (uint)X.GetLength(1);
            uint yDim = GetOutputDim();

            float[] flatX = new float[nSamples * xDim];
            Buffer.BlockCopy(X, 0, flatX, 0, flatX.Length * sizeof(float));

            float[] outBuf = new float[nSamples * yDim];

            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                NNInterop.ClearError();
                NNInterop.nn_predict(_handle.DangerousGetHandle(),
                    flatX, new UIntPtr(nSamples), new UIntPtr(xDim),
                    outBuf, new UIntPtr(yDim));
                NNInterop.ThrowIfError("Could not predict");
            }
            finally
            {
                if (added) _handle.DangerousRelease();
            }

            float[,] result = new float[nSamples, yDim];
            Buffer.BlockCopy(outBuf, 0, result, 0, outBuf.Length * sizeof(float));
            return result;
        }

        public uint GetOutputDim()
        {
            ThrowIfDisposed();
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                return NNInterop.nn_get_output_dim(_handle.DangerousGetHandle()).ToUInt32();
            }
            finally
            {
                if (added) _handle.DangerousRelease();
            }
        }

        public uint GetInputDim()
        {
            ThrowIfDisposed();
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try { return NNInterop.nn_get_input_dim(_handle.DangerousGetHandle()).ToUInt32(); }
            finally { if (added) _handle.DangerousRelease(); }
        }

        public float[] ExportParameters()
        {
            ThrowIfDisposed();
            int count = checked((int)NNInterop.nn_get_parameter_count(_handle.DangerousGetHandle()).ToUInt64());
            var values = new float[count];
            NNInterop.ClearError();
            if (!NNInterop.nn_export_parameters(_handle.DangerousGetHandle(), values, new UIntPtr((uint)count)))
            {
                NNInterop.ThrowIfError("Could not export parameters");
                throw new InvalidOperationException("Failed to export model parameters");
            }
            return values;
        }

        public void ImportParameters(float[] values)
        {
            ThrowIfDisposed();
            if (values == null) throw new ArgumentNullException(nameof(values));
            int expected = checked((int)NNInterop.nn_get_parameter_count(_handle.DangerousGetHandle()).ToUInt64());
            if (values.Length != expected) throw new ArgumentException($"Expected {expected} parameters", nameof(values));
            NNInterop.ClearError();
            if (!NNInterop.nn_import_parameters(_handle.DangerousGetHandle(), values, new UIntPtr((uint)values.Length)))
            {
                NNInterop.ThrowIfError("Could not import parameters");
                throw new InvalidOperationException("Failed to import model parameters");
            }
        }

        public void ResetParameters()
        {
            ThrowIfDisposed();
            NNInterop.ClearError();
            NNInterop.nn_reset_parameters(_handle.DangerousGetHandle());
            NNInterop.ThrowIfError("Could not reset parameters");
        }

        internal NativeModelHandle NativeHandle => _handle;

        private void ThrowIfDisposed()
        {
            if (_disposed) throw new ObjectDisposedException(nameof(Model));
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _handle?.Dispose();
            _handle = null;
            GC.SuppressFinalize(this);
        }
    }
}
