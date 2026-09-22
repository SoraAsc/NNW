import ctypes
import os
import sys
import importlib.resources as resources

def _load_native():
    libname = "nn.dll" if sys.platform == "win32" else "nn.so"
    try:
        lib_path = resources.files("nnw").joinpath("libs", libname)
        if lib_path.is_file():
            return ctypes.CDLL(str(lib_path))
    except Exception:
        pass
    here = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    for build_dir in ("build-python", "build", "build-test"):
        local_lib_path = os.path.join(project_root, build_dir, libname)
        if os.path.exists(local_lib_path):
            return ctypes.CDLL(local_lib_path)
    raise OSError(f"Could not find native library {libname}.")

lib = _load_native()

# Structures
class NN_TrainerConfig(ctypes.Structure):
    _fields_ = [
        ("epochs", ctypes.c_size_t),
        ("batch_size", ctypes.c_size_t),
        ("shuffle", ctypes.c_int),
        ("learning_rate", ctypes.c_float),
    ]

# Function prototypes
lib.nn_create_model.restype = ctypes.c_void_p
lib.nn_create_model.argtypes = [ctypes.c_size_t]

lib.nn_add_dense.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
lib.nn_add_dense.restype = None


lib.nn_get_input_dim.argtypes = [ctypes.c_void_p]
lib.nn_get_input_dim.restype = ctypes.c_size_t
lib.nn_get_output_dim.argtypes = [ctypes.c_void_p]
lib.nn_get_output_dim.restype = ctypes.c_size_t
lib.nn_get_layer_count.argtypes = [ctypes.c_void_p]
lib.nn_get_layer_count.restype = ctypes.c_size_t
lib.nn_get_layer_parameter_count.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
lib.nn_get_layer_parameter_count.restype = ctypes.c_size_t
lib.nn_get_layer_name.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_char_p, ctypes.c_size_t]
lib.nn_get_layer_name.restype = ctypes.c_size_t
lib.nn_get_layer_description.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                         ctypes.c_char_p, ctypes.c_size_t]
lib.nn_get_layer_description.restype = ctypes.c_size_t
lib.nn_get_layer_parameter_name.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                            ctypes.c_size_t, ctypes.c_char_p,
                                            ctypes.c_size_t]
lib.nn_get_layer_parameter_name.restype = ctypes.c_size_t
lib.nn_get_layer_gradient_name.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                           ctypes.c_size_t, ctypes.c_char_p,
                                           ctypes.c_size_t]
lib.nn_get_layer_gradient_name.restype = ctypes.c_size_t
_layer_data_args = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
                    ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
lib.nn_get_layer_parameter_data.argtypes = _layer_data_args
lib.nn_get_layer_parameter_data.restype = ctypes.POINTER(ctypes.c_float)
lib.nn_get_layer_gradient_data.argtypes = _layer_data_args
lib.nn_get_layer_gradient_data.restype = ctypes.POINTER(ctypes.c_float)
lib.nn_get_layer_parameter_stats.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
lib.nn_get_layer_parameter_stats.restype = ctypes.c_int
lib.nn_get_layer_gradient_stats.argtypes = lib.nn_get_layer_parameter_stats.argtypes
lib.nn_get_layer_gradient_stats.restype = ctypes.c_int
_view_data_args = [ctypes.c_void_p, ctypes.c_size_t,
                   ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
                   ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
lib.nn_get_layer_input_data.argtypes = _view_data_args
lib.nn_get_layer_input_data.restype = ctypes.POINTER(ctypes.c_float)
lib.nn_get_layer_output_data.argtypes = _view_data_args
lib.nn_get_layer_output_data.restype = ctypes.POINTER(ctypes.c_float)
_view_stats_args = [ctypes.c_void_p, ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
lib.nn_get_layer_input_stats.argtypes = _view_stats_args
lib.nn_get_layer_input_stats.restype = ctypes.c_int
lib.nn_get_layer_output_stats.argtypes = _view_stats_args
lib.nn_get_layer_output_stats.restype = ctypes.c_int
lib.nn_get_last_error.argtypes = []
lib.nn_get_last_error.restype = ctypes.c_char_p
lib.nn_clear_last_error.argtypes = []
lib.nn_clear_last_error.restype = None

lib.nn_create_trainer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(NN_TrainerConfig)]
lib.nn_create_trainer.restype = ctypes.c_void_p

lib.nn_train_fit.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t
]
lib.nn_train_fit.restype = ctypes.c_float
lib.nn_get_parameter_count.argtypes = [ctypes.c_void_p]
lib.nn_get_parameter_count.restype = ctypes.c_size_t
lib.nn_export_parameters.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
lib.nn_export_parameters.restype = ctypes.c_int
lib.nn_import_parameters.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
lib.nn_import_parameters.restype = ctypes.c_int
lib.nn_reset_parameters.argtypes = [ctypes.c_void_p]
lib.nn_reset_parameters.restype = None
lib.nn_save_model.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.nn_save_model.restype = ctypes.c_int
lib.nn_load_model.argtypes = [ctypes.c_char_p]
lib.nn_load_model.restype = ctypes.c_void_p

lib.nn_predict.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t
]
lib.nn_predict.restype = None

lib.nn_free_model.argtypes = [ctypes.c_void_p]
lib.nn_free_model.restype = None

lib.nn_free_trainer.argtypes = [ctypes.c_void_p]
lib.nn_free_trainer.restype = None
NN_TrainCallback = ctypes.CFUNCTYPE(
    None, ctypes.c_float, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p)
lib.nn_trainer_set_callback.argtypes = [ctypes.c_void_p, NN_TrainCallback, ctypes.c_void_p]
lib.nn_trainer_set_callback.restype = None
