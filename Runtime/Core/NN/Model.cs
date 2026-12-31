using System;
using System.Runtime.InteropServices;
using System.Text;
using NNW.Interop;

namespace NNW.Core.NN
{
    public sealed class TensorStats
    {
        public ulong Count { get; private set; }
        public float Min { get; private set; }
        public float Max { get; private set; }
        public float Mean { get; private set; }
        public float StdDev { get; private set; }
        public TensorStats(ulong count, float min, float max, float mean, float stdDev)
        {
            Count = count;
            Min = min;
            Max = max;
            Mean = mean;
            StdDev = stdDev;
        }
    }

    public sealed class TensorState
    {
        public float[] Data { get; private set; }
        public ulong[] Shape { get; private set; }
        public TensorState(float[] data, ulong[] shape)
        {
            Data = data;
            Shape = shape;
        }
    }

    public sealed class ParameterState
    {
        public string Name { get; private set; }
        public string GradientName { get; private set; }
        public TensorState Value { get; private set; }
        public TensorState Gradient { get; private set; }
        public TensorStats Stats { get; private set; }
        public TensorStats GradientStats { get; private set; }
        public ParameterState(string name, string gradientName, TensorState value, TensorState gradient,
                              TensorStats stats, TensorStats gradientStats)
        {
            Name = name;
            GradientName = gradientName;
            Value = value;
            Gradient = gradient;
            Stats = stats;
            GradientStats = gradientStats;
        }
    }

    public sealed class LayerState
    {
        public string Name { get; private set; }
        public string Description { get; private set; }
        public ParameterState[] Parameters { get; private set; }
        public TensorState Input { get; private set; }
        public TensorState Output { get; private set; }
        public TensorStats InputStats { get; private set; }
        public TensorStats OutputStats { get; private set; }
        public LayerState(string name, string description, ParameterState[] parameters, TensorState input,
                          TensorState output, TensorStats inputStats, TensorStats outputStats)
        {
            Name = name;
            Description = description;
            Parameters = parameters;
            Input = input;
            Output = output;
            InputStats = inputStats;
            OutputStats = outputStats;
        }
    }

    public sealed class ModelState
    {
        public LayerState[] Layers { get; private set; }
        public ulong TotalParameters { get; private set; }
        public ModelState(LayerState[] layers, ulong totalParameters)
        {
            Layers = layers;
            TotalParameters = totalParameters;
        }
    }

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
            if (inputDim == 0)
                throw new ArgumentOutOfRangeException("inputDim");
            NNInterop.ClearError();
            IntPtr ptr = NNInterop.nn_create_model(new UIntPtr(inputDim));
            if (ptr == IntPtr.Zero)
            {
                NNInterop.ThrowIfError("Could not create model");
                throw new InvalidOperationException("Failed to create native model.");
            }

            return new Model(new NativeModelHandle(ptr));
        }

        /// <summary>Creates a model with [channels, height, width] spatial input.</summary>
        public static Model Create(uint channels, uint height, uint width)
        {
            if (channels == 0 || height == 0 || width == 0)
                throw new ArgumentOutOfRangeException(nameof(channels), "Input dimensions must be positive.");
            NNInterop.ClearError();
            UIntPtr[] shape = { new UIntPtr(channels), new UIntPtr(height), new UIntPtr(width) };
            IntPtr ptr = NNInterop.nn_create_model_with_shape(shape, new UIntPtr(3));
            NNInterop.ThrowIfError("Could not create spatial model");
            if (ptr == IntPtr.Zero) throw new InvalidOperationException("Failed to create native model.");
            return new Model(new NativeModelHandle(ptr));
        }

        private void AddNativeLayer(Action<IntPtr> append)
        {
            ThrowIfDisposed();
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                NNInterop.ClearError();
                append(_handle.DangerousGetHandle());
                NNInterop.ThrowIfError("Could not add layer");
            }
            finally
            {
                if (added) _handle.DangerousRelease();
            }
        }

        public void AddConv2D(uint filters, uint kernelHeight, uint kernelWidth,
                              Activation activation = Activation.LINEAR,
                              uint strideHeight = 1, uint strideWidth = 1,
                              uint paddingHeight = 0, uint paddingWidth = 0)
        {
            if (filters == 0 || kernelHeight == 0 || kernelWidth == 0 || strideHeight == 0 || strideWidth == 0)
                throw new ArgumentOutOfRangeException(nameof(filters), "Convolution dimensions must be positive.");
            AddNativeLayer(ptr => NNInterop.nn_add_conv2d(ptr, new UIntPtr(filters),
                new UIntPtr(kernelHeight), new UIntPtr(kernelWidth), new UIntPtr(strideHeight),
                new UIntPtr(strideWidth), new UIntPtr(paddingHeight), new UIntPtr(paddingWidth), activation));
        }

        public void AddMaxPool2D(uint kernelSize = 2)
        {
            AddMaxPool2D(kernelSize, kernelSize, kernelSize, kernelSize);
        }

        public void AddMaxPool2D(uint kernelHeight, uint kernelWidth, uint strideHeight, uint strideWidth)
        {
            if (kernelHeight == 0 || kernelWidth == 0 || strideHeight == 0 || strideWidth == 0)
                throw new ArgumentOutOfRangeException(nameof(kernelHeight), "Pooling dimensions must be positive.");
            AddNativeLayer(ptr => NNInterop.nn_add_max_pool2d(ptr, new UIntPtr(kernelHeight),
                new UIntPtr(kernelWidth), new UIntPtr(strideHeight), new UIntPtr(strideWidth)));
        }

        public void AddFlatten()
        {
            AddNativeLayer(NNInterop.nn_add_flatten);
        }

        public void AddLayerNorm(float epsilon = 1e-5f)
        {
            AddNativeLayer(ptr => NNInterop.nn_add_layer_norm(ptr, epsilon));
        }

        public void AddDropout(float rate = 0.5f)
        {
            AddNativeLayer(ptr => NNInterop.nn_add_dropout(ptr, rate));
        }

        public void AddDense(uint units, Activation activation)
        {
            ThrowIfDisposed();
            if (units == 0)
                throw new ArgumentOutOfRangeException("units");
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                NNInterop.nn_add_dense(_handle.DangerousGetHandle(), new UIntPtr(units), activation);
                NNInterop.ThrowIfError("Could not add dense layer");
            }
            finally
            {
                if (added)
                    _handle.DangerousRelease();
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
                NNInterop.nn_predict(_handle.DangerousGetHandle(), flatX, new UIntPtr(nSamples),
                                     new UIntPtr(xDim), outBuf, new UIntPtr(yDim));
                NNInterop.ThrowIfError("Could not predict");
            }
            finally
            {
                if (added)
                    _handle.DangerousRelease();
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
                if (added)
                    _handle.DangerousRelease();
            }
        }

        public uint GetInputDim()
        {
            ThrowIfDisposed();
            bool added = false;
            _handle.DangerousAddRef(ref added);
            try
            {
                return NNInterop.nn_get_input_dim(_handle.DangerousGetHandle()).ToUInt32();
            }
            finally
            {
                if (added)
                    _handle.DangerousRelease();
            }
        }

        public float[] ExportParameters()
        {
            ThrowIfDisposed();
            int count =
                checked((int)NNInterop.nn_get_parameter_count(_handle.DangerousGetHandle()).ToUInt64());
            var values = new float[count];
            NNInterop.ClearError();
            if (!NNInterop.nn_export_parameters(_handle.DangerousGetHandle(), values,
                                                new UIntPtr((uint)count)))
            {
                NNInterop.ThrowIfError("Could not export parameters");
                throw new InvalidOperationException("Failed to export model parameters");
            }
            return values;
        }

        public void ImportParameters(float[] values)
        {
            ThrowIfDisposed();
            if (values == null)
                throw new ArgumentNullException(nameof(values));
            int expected =
                checked((int)NNInterop.nn_get_parameter_count(_handle.DangerousGetHandle()).ToUInt64());
            if (values.Length != expected)
                throw new ArgumentException($"Expected {expected} parameters", nameof(values));
            NNInterop.ClearError();
            if (!NNInterop.nn_import_parameters(_handle.DangerousGetHandle(), values,
                                                new UIntPtr((uint)values.Length)))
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

        public ModelState Inspect()
        {
            ThrowIfDisposed();
            IntPtr model = _handle.DangerousGetHandle();
            int layerCount = checked((int)NNInterop.nn_get_layer_count(model).ToUInt64());
            var layers = new LayerState[layerCount];
            ulong totalParameters = 0;
            for (int layerIndex = 0; layerIndex < layerCount; layerIndex++)
            {
                UIntPtr layer = new UIntPtr((uint)layerIndex);
                int parameterCount =
                    checked((int)NNInterop.nn_get_layer_tensor_count(model, layer).ToUInt64());
                var parameters = new ParameterState[parameterCount];
                for (int parameterIndex = 0; parameterIndex < parameterCount; parameterIndex++)
                {
                    UIntPtr parameter = new UIntPtr((uint)parameterIndex);
                    TensorState value =
                        ReadTensor((out UIntPtr count, UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank) =>
                                       NNInterop.nn_get_layer_parameter_data(
                                           model, layer, parameter, out count, shape, capacity, out rank));
                    TensorState gradient =
                        ReadTensor((out UIntPtr count, UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank) =>
                                       NNInterop.nn_get_layer_gradient_data(
                                           model, layer, parameter, out count, shape, capacity, out rank));
                    parameters[parameterIndex] = new ParameterState(
                        ReadName((output, capacity) => NNInterop.nn_get_layer_parameter_name(
                                     model, layer, parameter, output, capacity)),
                        ReadName((output, capacity) => NNInterop.nn_get_layer_gradient_name(
                                     model, layer, parameter, output, capacity)),
                        value, gradient,
                        ReadStats((out float min, out float max, out float mean, out float stdDev) =>
                                      NNInterop.nn_get_layer_parameter_stats(model, layer, parameter, out min,
                                                                             out max, out mean, out stdDev),
                                  value.Data.Length),
                        ReadStats((out float min, out float max, out float mean, out float stdDev) =>
                                      NNInterop.nn_get_layer_gradient_stats(model, layer, parameter, out min,
                                                                            out max, out mean, out stdDev),
                                  gradient.Data.Length));
                    totalParameters += (ulong)value.Data.Length;
                }
                layers[layerIndex] = new LayerState(
                    ReadName((output, capacity) =>
                                 NNInterop.nn_get_layer_name(model, layer, output, capacity)),
                    ReadName((output, capacity) =>
                                 NNInterop.nn_get_layer_description(model, layer, output, capacity)),
                    parameters,
                    ReadTensor((out UIntPtr count, UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank) =>
                                   NNInterop.nn_get_layer_input_data(model, layer, out count, shape, capacity,
                                                                     out rank)),
                    ReadTensor((out UIntPtr count, UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank) =>
                                   NNInterop.nn_get_layer_output_data(model, layer, out count, shape,
                                                                      capacity, out rank)),
                    ReadStats((out float min, out float max, out float mean, out float stdDev) =>
                                  NNInterop.nn_get_layer_input_stats(model, layer, out min, out max, out mean,
                                                                     out stdDev)),
                    ReadStats((out float min, out float max, out float mean, out float stdDev) =>
                                  NNInterop.nn_get_layer_output_stats(model, layer, out min, out max,
                                                                      out mean, out stdDev)));
            }
            return new ModelState(layers, totalParameters);
        }

        public bool Save(string path)
        {
            ThrowIfDisposed();
            NNInterop.ClearError();
            bool saved = NNInterop.nn_save_model(_handle.DangerousGetHandle(), path);
            if (!saved)
                NNInterop.ThrowIfError("Could not save model");
            return saved;
        }

        public static Model Load(string path)
        {
            NNInterop.ClearError();
            IntPtr ptr = NNInterop.nn_load_model(path);
            if (ptr == IntPtr.Zero)
            {
                NNInterop.ThrowIfError("Could not load model");
                throw new InvalidOperationException("Could not load model");
            }
            return new Model(new NativeModelHandle(ptr));
        }

        private delegate UIntPtr NameReader(byte[] output, UIntPtr capacity);
        private delegate IntPtr TensorReader(out UIntPtr count, UIntPtr[] shape, UIntPtr capacity,
                                             out UIntPtr rank);
        private delegate int StatsReader(out float min, out float max, out float mean, out float stdDev);

        private static string ReadName(NameReader read)
        {
            ulong size = read(null, UIntPtr.Zero).ToUInt64();
            if (size == 0)
                return string.Empty;
            var bytes = new byte[checked((int)size)];
            read(bytes, new UIntPtr(size));
            int length = Array.IndexOf(bytes, (byte)0);
            return Encoding.UTF8.GetString(bytes, 0, length < 0 ? bytes.Length : length);
        }

        private static TensorState ReadTensor(TensorReader read)
        {
            var shape = new UIntPtr[8];
            IntPtr data = read(out UIntPtr count, shape, new UIntPtr((uint)shape.Length), out UIntPtr rank);
            if (data == IntPtr.Zero)
                return null;
            int length = checked((int)count.ToUInt64());
            var values = new float[length];
            Marshal.Copy(data, values, 0, length);
            var dimensions = new ulong[checked((int)rank.ToUInt64())];
            for (int i = 0; i < dimensions.Length; i++)
                dimensions[i] = shape[i].ToUInt64();
            return new TensorState(values, dimensions);
        }

        private static TensorStats ReadStats(StatsReader read, int count = 0)
        {
            if (read(out float min, out float max, out float mean, out float stdDev) == 0)
                return null;
            return new TensorStats((ulong)count, min, max, mean, stdDev);
        }

        internal NativeModelHandle NativeHandle => _handle;

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(Model));
        }

        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            _handle?.Dispose();
            _handle = null;
            GC.SuppressFinalize(this);
        }
    }
}
