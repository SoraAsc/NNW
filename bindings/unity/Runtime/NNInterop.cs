using System;
using System.Runtime.InteropServices;
using NNW.Core.NN;

namespace NNW.Interop
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void NNTrainCallback(float loss, UIntPtr epoch, UIntPtr step, IntPtr model, IntPtr userData);

    internal static class NNInterop
    {
#if UNITY_WEBGL && !UNITY_EDITOR
        private const string LIB_NAME = "__Internal";
#else
        private const string LIB_NAME = "nn";
#endif

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_create_model(UIntPtr input_dim);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_create_model_with_shape([In] UIntPtr[] shape, UIntPtr rank);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_add_conv2d(IntPtr model, UIntPtr filters, UIntPtr kh, UIntPtr kw,
            UIntPtr sh, UIntPtr sw, UIntPtr ph, UIntPtr pw, Activation activation);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_add_max_pool2d(IntPtr model, UIntPtr kh, UIntPtr kw, UIntPtr sh, UIntPtr sw);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_add_flatten(IntPtr model);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_add_layer_norm(IntPtr model, float epsilon);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_add_dropout(IntPtr model, float rate);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_trainer_set_lr_schedule(IntPtr trainer, int schedule, float minLearningRate);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_free_model(IntPtr model);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr nn_get_last_error();
        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        private static extern void nn_clear_last_error();
        public static void ClearError() { nn_clear_last_error(); }
        public static void ThrowIfError(string operation)
        {
            IntPtr ptr = nn_get_last_error();
            if (ptr == IntPtr.Zero || Marshal.ReadByte(ptr) == 0) return;
            string message = Marshal.PtrToStringAnsi(ptr);
            nn_clear_last_error();
            throw new InvalidOperationException(operation + ": " + (message ?? "Unknown native error"));
        }

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_add_dense(IntPtr model, UIntPtr units, Activation act);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int nn_gpu_available();

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int nn_gpu_enabled();

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_gpu_set_enabled(int enabled);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr nn_gpu_device_name();

        public static string GpuDeviceName()
        {
            IntPtr ptr = nn_gpu_device_name();
            return ptr == IntPtr.Zero ? "" : Marshal.PtrToStringAnsi(ptr) ?? "";
        }

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_input_dim(IntPtr model);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_output_dim(IntPtr model);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_layer_count(IntPtr model);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_layer_parameter_count(IntPtr model, UIntPtr layer);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_layer_tensor_count(IntPtr model, UIntPtr layer);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_parameter_count(IntPtr model);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_layer_name(IntPtr model, UIntPtr layer, byte[] output, UIntPtr capacity);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_layer_description(IntPtr model, UIntPtr layer, byte[] output, UIntPtr capacity);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_layer_parameter_name(IntPtr model, UIntPtr layer, UIntPtr parameter, byte[] output, UIntPtr capacity);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr nn_get_layer_gradient_name(IntPtr model, UIntPtr layer, UIntPtr gradient, byte[] output, UIntPtr capacity);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_get_layer_parameter_data(IntPtr model, UIntPtr layer, UIntPtr parameter, out UIntPtr count, [Out] UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_get_layer_gradient_data(IntPtr model, UIntPtr layer, UIntPtr parameter, out UIntPtr count, [Out] UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int nn_get_layer_parameter_stats(IntPtr model, UIntPtr layer, UIntPtr parameter, out float min, out float max, out float mean, out float stddev);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int nn_get_layer_gradient_stats(IntPtr model, UIntPtr layer, UIntPtr gradient, out float min, out float max, out float mean, out float stddev);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_get_layer_input_data(IntPtr model, UIntPtr layer, out UIntPtr count, [Out] UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_get_layer_output_data(IntPtr model, UIntPtr layer, out UIntPtr count, [Out] UIntPtr[] shape, UIntPtr capacity, out UIntPtr rank);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int nn_get_layer_input_stats(IntPtr model, UIntPtr layer, out float min, out float max, out float mean, out float stddev);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern int nn_get_layer_output_stats(IntPtr model, UIntPtr layer, out float min, out float max, out float mean, out float stddev);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool nn_export_parameters(IntPtr model, [Out] float[] output, UIntPtr count);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool nn_import_parameters(IntPtr model, float[] values, UIntPtr count);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_reset_parameters(IntPtr model);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool nn_save_model(IntPtr model, [MarshalAs(UnmanagedType.LPStr)] string path);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_load_model([MarshalAs(UnmanagedType.LPStr)] string path);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr nn_create_trainer(
            IntPtr model,
            Optimizer optimizer,
            Loss loss,
            ref NN_TrainerConfig cfg
        );

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_free_trainer(IntPtr trainer);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_trainer_set_callback(IntPtr trainer, NNTrainCallback callback, IntPtr userData);

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern float nn_train_fit(
            IntPtr trainer,
            float[] x, UIntPtr n_samples, UIntPtr x_dim,
            float[] y, UIntPtr y_dim
        );

        [DllImport(LIB_NAME, CallingConvention = CallingConvention.Cdecl)]
        public static extern void nn_predict(
            IntPtr model,
            float[] x, UIntPtr n_samples, UIntPtr x_dim,
            [Out] float[] outBuf, UIntPtr y_dim
        );

        [StructLayout(LayoutKind.Sequential)]
        public struct NN_TrainerConfig
        {
            public UIntPtr epochs;
            public UIntPtr batch_size;
            public int shuffle;
            public float learning_rate;
        }
    }
}
