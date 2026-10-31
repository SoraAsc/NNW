using NNW.Interop;

namespace NNW.Core.NN
{
    /// <summary>
    /// Optional GPU acceleration of large Dense and Conv2D networks. It only has an effect when the
    /// native library was built with NNW_ENABLE_WEBGPU=ON and a real GPU is present; otherwise
    /// everything runs on the CPU and these members report that.
    /// </summary>
    public static class Gpu
    {
        /// <summary>True when the native library has GPU support and found a device.</summary>
        public static bool IsAvailable => NNInterop.nn_gpu_available() != 0;

        /// <summary>
        /// Whether the GPU is used. Setting it to false forces the CPU kernels (the NNW_GPU=0
        /// environment variable sets the initial value); true re-enables the GPU when available.
        /// </summary>
        public static bool IsEnabled
        {
            get => NNInterop.nn_gpu_enabled() != 0;
            set => NNInterop.nn_gpu_set_enabled(value ? 1 : 0);
        }

        /// <summary>Name of the GPU in use, or null when running on the CPU.</summary>
        public static string? DeviceName
        {
            get
            {
                if (!IsEnabled) return null;
                string name = NNInterop.GpuDeviceName();
                return string.IsNullOrEmpty(name) ? null : name;
            }
        }
    }
}
