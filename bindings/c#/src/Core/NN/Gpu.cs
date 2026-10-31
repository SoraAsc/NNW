using NNW.Interop;

namespace NNW.Core.NN
{
    /// <summary>
    /// Optional GPU acceleration for large Dense and Conv2D networks. The CPU is the default:
    /// nothing runs on the GPU until you set <see cref="IsEnabled"/> to true, and only when the
    /// native library was built with NNW_ENABLE_WEBGPU=ON and a GPU was found.
    /// </summary>
    public static class Gpu
    {
        /// <summary>True when the native library has GPU support and found a usable GPU.</summary>
        public static bool IsAvailable => NNInterop.nn_gpu_available() != 0;

        /// <summary>
        /// Whether the GPU is in use. False by default (the NNW_GPU=1 environment variable turns
        /// it on at startup). Setting it to true has no effect when no GPU is available.
        /// </summary>
        public static bool IsEnabled
        {
            get => NNInterop.nn_gpu_enabled() != 0;
            set => NNInterop.nn_gpu_set_enabled(value ? 1 : 0);
        }

        /// <summary>Name of the available GPU, or null when there is none.</summary>
        public static string? DeviceName
        {
            get
            {
                if (!IsAvailable) return null;
                string name = NNInterop.GpuDeviceName();
                return string.IsNullOrEmpty(name) ? null : name;
            }
        }
    }
}
