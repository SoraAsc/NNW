using System;
using System.Runtime.InteropServices;
using AOT;
using NNW.Interop;

namespace NNW.Core.NN
{
    public sealed class TrainingUpdate
    {
        public float Loss { get; private set; }
        public ulong Epoch { get; private set; }
        public ulong Step { get; private set; }
        public ModelState State { get; private set; }
        public TrainingUpdate(float loss, ulong epoch, ulong step, ModelState state)
        {
            Loss = loss;
            Epoch = epoch;
            Step = step;
            State = state;
        }
    }

    public sealed class Trainer : IDisposable
    {
        private NativeTrainerHandle _handle;
        private readonly Model _model;
        private bool _modelRef;
        private bool _disposed;
        private sealed class CallbackContext
        {
            public Trainer Owner;
            public Action<TrainingUpdate> Callback;
        }

        private static readonly NNTrainCallback NativeCallback = OnNativeUpdate;
        private GCHandle _callbackContext;
        private Exception _callbackError;

        private Trainer(NativeTrainerHandle handle, Model model)
        {
            _handle = handle ?? throw new ArgumentNullException(nameof(handle));
            _model = model;
            model.NativeHandle.DangerousAddRef(ref _modelRef);
        }

        public static Trainer Create(Model model, Optimizer opt, Loss loss, TrainerConfig cfg)
        {
            if (model == null)
                throw new ArgumentNullException("model");
            NNInterop.ClearError();
            var nativeCfg = cfg.ToNative();

            bool added = false;
            model.NativeHandle.DangerousAddRef(ref added);
            try
            {
                IntPtr trainerPtr = NNInterop.nn_create_trainer(model.NativeHandle.DangerousGetHandle(), opt,
                                                                loss, ref nativeCfg);

                if (trainerPtr == IntPtr.Zero)
                {
                    NNInterop.ThrowIfError("Failed to create trainer");
                    throw new InvalidOperationException("Failed to create native trainer.");
                }

                return new Trainer(new NativeTrainerHandle(trainerPtr), model);
            }
            finally
            {
                if (added)
                    model.NativeHandle.DangerousRelease();
            }
        }

        public void SetLrSchedule(int schedule, float minLearningRate = 0f)
        {
            ThrowIfDisposed();
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                NNInterop.nn_trainer_set_lr_schedule(_handle.DangerousGetHandle(), schedule, minLearningRate);
                NNInterop.ThrowIfError("Failed to set LR schedule");
            }
            finally
            {
                if (added) _handle.DangerousRelease();
            }
        }

        public float Fit(float[,] X, float[,] Y, Action<TrainingUpdate> callback = null)
        {
            ThrowIfDisposed();
            if (X == null)
                throw new ArgumentNullException(nameof(X));
            if (Y == null)
                throw new ArgumentNullException(nameof(Y));
            if (X.GetLength(0) != Y.GetLength(0))
                throw new ArgumentException("Inputs and targets must have the same number of samples",
                                            nameof(Y));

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
            if (callback == null)
            {
                NNInterop.nn_trainer_set_callback(_handle.DangerousGetHandle(), null, IntPtr.Zero);
            }
            else
            {
                var context = new CallbackContext { Owner = this, Callback = callback };
                _callbackContext = GCHandle.Alloc(context);
                NNInterop.nn_trainer_set_callback(_handle.DangerousGetHandle(), NativeCallback,
                                                  GCHandle.ToIntPtr(_callbackContext));
            }
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                NNInterop.ClearError();
                float loss = NNInterop.nn_train_fit(_handle.DangerousGetHandle(), x, new UIntPtr(nSamples),
                                                    new UIntPtr(xDim), y, new UIntPtr(yDim));
                if (_callbackError != null)
                    throw new InvalidOperationException("Training callback failed", _callbackError);
                NNInterop.ThrowIfError("Could not train model");
                return loss;
            }
            finally
            {
                NNInterop.nn_trainer_set_callback(_handle.DangerousGetHandle(), null, IntPtr.Zero);
                if (_callbackContext.IsAllocated)
                    _callbackContext.Free();
                if (added)
                    _handle.DangerousRelease();
            }
        }

        [MonoPInvokeCallback(typeof(NNTrainCallback))]
        private static void OnNativeUpdate(float loss, UIntPtr epoch, UIntPtr step, IntPtr model,
                                           IntPtr userData)
        {
            if (userData == IntPtr.Zero)
                return;
            var context = (CallbackContext)GCHandle.FromIntPtr(userData).Target;
            try
            {
                context.Callback(new TrainingUpdate(loss, epoch.ToUInt64(), step.ToUInt64(),
                                                    context.Owner._model.Inspect()));
            }
            catch (Exception ex)
            {
                context.Owner._callbackError = ex;
            }
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(Trainer));
        }

        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            _handle?.Dispose();
            _handle = null;
            if (_callbackContext.IsAllocated)
                _callbackContext.Free();
            if (_modelRef)
            {
                _model.NativeHandle.DangerousRelease();
                _modelRef = false;
            }
            GC.SuppressFinalize(this);
        }
    }
}
