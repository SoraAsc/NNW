import ctypes
import os
import sys
import importlib.resources as resources

def _load_native():
    configured_path = os.environ.get("NNW_LIBRARY_PATH")
    if configured_path:
        return ctypes.CDLL(configured_path)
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

class RL_EpsilonDecayConfig(ctypes.Structure):
    _fields_ = [("start", ctypes.c_double), ("minimum", ctypes.c_double),
                ("rate", ctypes.c_double), ("type", ctypes.c_int),
                ("per_step", ctypes.c_int)]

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
lib.nn_get_layer_tensor_count.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
lib.nn_get_layer_tensor_count.restype = ctypes.c_size_t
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
lib.nn_gpu_available.argtypes = []
lib.nn_gpu_available.restype = ctypes.c_int
lib.nn_gpu_enabled.argtypes = []
lib.nn_gpu_enabled.restype = ctypes.c_int
lib.nn_gpu_set_enabled.argtypes = [ctypes.c_int]
lib.nn_gpu_set_enabled.restype = None
lib.nn_gpu_device_name.argtypes = []
lib.nn_gpu_device_name.restype = ctypes.c_char_p
lib.nn_get_last_error.argtypes = []
lib.nn_get_last_error.restype = ctypes.c_char_p
lib.nn_clear_last_error.argtypes = []
lib.nn_clear_last_error.restype = None

# Tabular reinforcement learning
lib.rl_get_last_error.argtypes = []
lib.rl_get_last_error.restype = ctypes.c_char_p
lib.rl_clear_last_error.argtypes = []
lib.rl_clear_last_error.restype = None
lib.rl_create_qtable.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
lib.rl_create_qtable.restype = ctypes.c_void_p
lib.rl_free_qtable.argtypes = [ctypes.c_void_p]
lib.rl_free_qtable.restype = None
lib.rl_get_qtable.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
lib.rl_get_qtable.restype = ctypes.c_float
lib.rl_set_qtable.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float]
lib.rl_set_qtable.restype = None
lib.rl_get_qtable_states.argtypes = [ctypes.c_void_p]
lib.rl_get_qtable_states.restype = ctypes.c_size_t
lib.rl_get_qtable_actions.argtypes = [ctypes.c_void_p]
lib.rl_get_qtable_actions.restype = ctypes.c_size_t
lib.rl_create_agent.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float, ctypes.c_float]
lib.rl_create_agent.restype = ctypes.c_void_p
lib.rl_free_agent.argtypes = [ctypes.c_void_p]
lib.rl_free_agent.restype = None
lib.rl_choose_agent_action.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
lib.rl_choose_agent_action.restype = ctypes.c_size_t
lib.rl_update_agent.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                                ctypes.c_float, ctypes.c_size_t, ctypes.c_int]
lib.rl_update_agent.restype = None
lib.rl_get_agent_policy.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_policy.restype = ctypes.c_int
lib.rl_set_agent_policy.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
lib.rl_set_agent_policy.restype = None
lib.rl_set_agent_epsilon_decay.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
                                           ctypes.c_double, ctypes.c_int, ctypes.c_int]
lib.rl_set_agent_epsilon_decay.restype = ctypes.c_bool
lib.rl_get_agent_epsilon_decay.argtypes = [ctypes.c_void_p, ctypes.POINTER(RL_EpsilonDecayConfig)]
lib.rl_get_agent_epsilon_decay.restype = ctypes.c_bool
for _name, _result in (("rl_update_agent_epsilon_step", None),
                       ("rl_update_agent_epsilon_episode", None),
                       ("rl_reset_agent_epsilon", None),
                       ("rl_set_agent_training", None),
                       ("rl_clear_agent_qtable", None),
                       ("rl_notify_agent_episode_end", None)):
    getattr(lib, _name).restype = _result
    getattr(lib, _name).argtypes = [ctypes.c_void_p]
lib.rl_get_agent_epsilon.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_epsilon.restype = ctypes.c_double
lib.rl_set_agent_training.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.rl_set_agent_training.restype = None
lib.rl_get_agent_training.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_training.restype = ctypes.c_int
lib.rl_get_agent_learning_rate.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_learning_rate.restype = ctypes.c_float
lib.rl_set_agent_learning_rate.argtypes = [ctypes.c_void_p, ctypes.c_float]
lib.rl_set_agent_learning_rate.restype = None
lib.rl_get_agent_discount_factor.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_discount_factor.restype = ctypes.c_float
lib.rl_set_agent_discount_factor.argtypes = [ctypes.c_void_p, ctypes.c_float]
lib.rl_set_agent_discount_factor.restype = None
lib.rl_get_agent_qtable.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_qtable.restype = ctypes.c_void_p
lib.rl_get_agent_states.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_states.restype = ctypes.c_size_t
lib.rl_get_agent_actions.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_actions.restype = ctypes.c_size_t
lib.rl_export_agent_qtable.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
lib.rl_export_agent_qtable.restype = ctypes.c_bool
lib.rl_import_agent_qtable.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
lib.rl_import_agent_qtable.restype = ctypes.c_bool
lib.rl_set_agent_reward_clip.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]
lib.rl_set_agent_reward_clip.restype = None
lib.rl_set_agent_reward_normalization.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
lib.rl_set_agent_reward_normalization.restype = None
lib.rl_get_agent_average_reward.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_average_reward.restype = ctypes.c_double
lib.rl_get_agent_last_reward.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_last_reward.restype = ctypes.c_double
lib.rl_get_agent_episode_count.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_episode_count.restype = ctypes.c_size_t
lib.rl_get_agent_last_episode_length.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_last_episode_length.restype = ctypes.c_size_t
lib.rl_get_agent_average_episode_length.argtypes = [ctypes.c_void_p]
lib.rl_get_agent_average_episode_length.restype = ctypes.c_double
lib.rl_qtable_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.rl_qtable_save.restype = ctypes.c_bool
lib.rl_qtable_load.argtypes = [ctypes.c_char_p]
lib.rl_qtable_load.restype = ctypes.c_void_p
lib.rl_save_agent.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.rl_save_agent.restype = ctypes.c_bool
lib.rl_load_agent.argtypes = [ctypes.c_char_p]
lib.rl_load_agent.restype = ctypes.c_void_p

# PPO
lib.rl_ppo_get_last_error.argtypes = []
lib.rl_ppo_get_last_error.restype = ctypes.c_char_p
lib.rl_ppo_clear_last_error.argtypes = []
lib.rl_ppo_clear_last_error.restype = None
PPOUpdateCallback = ctypes.CFUNCTYPE(None, ctypes.c_float, ctypes.c_float,
                                     ctypes.c_float, ctypes.c_size_t,
                                     ctypes.c_size_t, ctypes.c_void_p,
                                     ctypes.c_void_p, ctypes.c_void_p)
lib.rl_ppo_create_agent.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
    ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_size_t, ctypes.c_size_t,
]
lib.rl_ppo_create_agent.restype = ctypes.c_void_p
lib.rl_ppo_free_agent.argtypes = [ctypes.c_void_p]
lib.rl_ppo_free_agent.restype = None
lib.rl_ppo_set_learning_rate.argtypes = [ctypes.c_void_p, ctypes.c_float]
lib.rl_ppo_set_learning_rate.restype = None
lib.rl_ppo_get_learning_rate.argtypes = [ctypes.c_void_p]
lib.rl_ppo_get_learning_rate.restype = ctypes.c_float
lib.rl_ppo_set_training.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.rl_ppo_set_training.restype = None
lib.rl_ppo_get_training.argtypes = [ctypes.c_void_p]
lib.rl_ppo_get_training.restype = ctypes.c_int
lib.rl_ppo_set_update_callback.argtypes = [ctypes.c_void_p, PPOUpdateCallback, ctypes.c_void_p]
lib.rl_ppo_set_update_callback.restype = None
lib.rl_ppo_collect_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                    ctypes.POINTER(ctypes.c_float)]
lib.rl_ppo_collect_step.restype = None
lib.rl_ppo_store_transition.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
]
lib.rl_ppo_store_transition.restype = None
lib.rl_ppo_train.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                             ctypes.POINTER(ctypes.c_float)]
lib.rl_ppo_train.restype = None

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
    None, ctypes.c_float, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p)
lib.nn_trainer_set_callback.argtypes = [ctypes.c_void_p, NN_TrainCallback, ctypes.c_void_p]
lib.nn_trainer_set_callback.restype = None

lib.nn_create_model_with_shape.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
lib.nn_create_model_with_shape.restype = ctypes.c_void_p
lib.nn_add_conv2d.argtypes = [ctypes.c_void_p] + [ctypes.c_size_t] * 7 + [ctypes.c_int]
lib.nn_add_conv2d.restype = None
lib.nn_add_max_pool2d.argtypes = [ctypes.c_void_p] + [ctypes.c_size_t] * 4
lib.nn_add_max_pool2d.restype = None
lib.nn_add_flatten.argtypes = [ctypes.c_void_p]
lib.nn_add_flatten.restype = None
lib.nn_add_layer_norm.argtypes = [ctypes.c_void_p, ctypes.c_float]
lib.nn_add_layer_norm.restype = None
lib.nn_add_dropout.argtypes = [ctypes.c_void_p, ctypes.c_float]
lib.nn_add_dropout.restype = None
lib.nn_trainer_set_lr_schedule.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
lib.nn_trainer_set_lr_schedule.restype = None
