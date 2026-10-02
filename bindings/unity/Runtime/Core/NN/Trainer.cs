using System;
using NNW.Interop;

namespace NNW.Core.NN
{
    public sealed class TrainingUpdate
    {
        public float Loss { get; private set; }
        public ulong Epoch { get; private set; }
        public ulong Step { get; private set; }
        public float[] Parameters { get; private set; }
        public TrainingUpdate(float loss, ulong epoch, ulong step, float[] parameters)
        { Loss = loss; Epoch = epoch; Step = step; Parameters = parameters; }
    }

    public sealed class Trainer : IDisposable
    {
        private NativeTrainerHandle _handle;
        private readonly Model _model;
        private bool _modelRef;
        private bool _disposed;
        private NNTrainCallback _callback;
        private Exception _callbackError;

        private Trainer(NativeTrainerHandle handle, Model model)
        {
            _handle = handle ?? throw new ArgumentNullException(nameof(handle));
            _model = model;
            model.NativeHandle.DangerousAddRef(ref _modelRef);
        }

        public static Trainer Create(Model model, Optimizer opt, Loss loss, TrainerConfig cfg)
        {
            if (model == null) throw new ArgumentNullException("model");
            NNInterop.ClearError();
            var nativeCfg = cfg.ToNative();

            bool added = false;
            model.NativeHandle.DangerousAddRef(ref added);
            try
            {
                IntPtr trainerPtr = NNInterop.nn_create_trainer(
                    model.NativeHandle.DangerousGetHandle(),
                    opt, loss, ref nativeCfg);

                if (trainerPtr == IntPtr.Zero)
                {
                    NNInterop.ThrowIfError("Failed to create trainer");
                    throw new InvalidOperationException("Failed to create native trainer.");
                }

                return new Trainer(new NativeTrainerHandle(trainerPtr), model);
            }
            finally
            {
                if (added) model.NativeHandle.DangerousRelease();
            }
        }

        public float Fit(float[,] X, float[,] Y, Action<TrainingUpdate> callback = null)
        {
            ThrowIfDisposed();

            uint nSamples = (uint)X.GetLength(0);
            uint xDim = (uint)X.GetLength(1);
            uint yDim = (uint)Y.GetLength(1);

            float[] flatX = new float[nSamples * xDim];
            float[] flatY = new float[nSamples * yDim];

            Buffer.BlockCopy(X, 0, flatX, 0, flatX.Length * sizeof(float));
            Buffer.BlockCopy(Y, 0, flatY, 0, flatY.Length * sizeof(float));

            return Fit(flatX, nSamples, xDim, flatY, yDim, callback);
        }

        private float Fit(float[] x, uint nSamples, uint xDim, float[] y, uint yDim,
                          Action<TrainingUpdate> callback)
        {
            _callbackError = null;
            NNInterop.ClearError();
#if UNITY_WEBGL && !UNITY_EDITOR
            if (callback != null) throw new NotSupportedException("Training callbacks are not available in Unity WebGL yet");
#endif
            if (callback == null)
            {
                _callback = null;
#if !UNITY_WEBGL || UNITY_EDITOR
                NNInterop.nn_trainer_set_callback(_handle.DangerousGetHandle(), null, IntPtr.Zero);
#endif
            }
            else
            {
                _callback = (loss, epoch, step, model, _) =>
                {
                    try { callback(new TrainingUpdate(loss, epoch.ToUInt64(), step.ToUInt64(), _model.ExportParameters())); }
                    catch (Exception ex) { _callbackError = ex; }
                };
#if !UNITY_WEBGL || UNITY_EDITOR
                NNInterop.nn_trainer_set_callback(_handle.DangerousGetHandle(), _callback, IntPtr.Zero);
#endif
            }
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                NNInterop.ClearError();
                float loss = NNInterop.nn_train_fit(
                    _handle.DangerousGetHandle(),
                    x, new UIntPtr(nSamples), new UIntPtr(xDim),
                    y, new UIntPtr(yDim)
                );
                if (_callbackError != null) throw new InvalidOperationException("Training callback failed", _callbackError);
                NNInterop.ThrowIfError("Could not train model");
                return loss;
            }
            finally
            {
                if (added) _handle.DangerousRelease();
            }
        }

        private void ThrowIfDisposed()
        {
            if (_disposed) throw new ObjectDisposedException(nameof(Trainer));
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _handle?.Dispose();
            _handle = null;
            _callback = null;
            if (_modelRef) { _model.NativeHandle.DangerousRelease(); _modelRef = false; }
            GC.SuppressFinalize(this);
        }
    }
}
