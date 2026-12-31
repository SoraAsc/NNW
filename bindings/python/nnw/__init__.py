from .core import (
    AdamW, BinaryCrossEntropy, Conv2D, MaxPool2D, Flatten, LayerNorm, Dropout, Dense, History, MSE, NNError, SGD,
    LayerState, ModelState, ParameterState, TensorState, TensorStats,
    TrainingUpdate,
    Sequential, Model, sequential,
)
from .enums import Activation, Optimizer, Loss
from . import layers, losses, optimizers
from . import _ffi
from .rl import (
    ActionSpace, EpsilonDecay, PPOAgent, PPOUpdate, PolicyType,
    QLearningAgent, QLearningTelemetry, QTable,
)


def gpu_available() -> bool:
    """True when the native library has GPU support and found a usable GPU.

    GPU support needs a library built with ``NNW_ENABLE_WEBGPU=ON``. Even then the GPU is not
    used until you call ``set_gpu_enabled(True)`` (or start the process with ``NNW_GPU=1``).
    """
    return bool(_ffi.lib.nn_gpu_available())


def gpu_device() -> str | None:
    """Name of the available GPU, or None when there is none (whether or not it is enabled)."""
    if not gpu_available():
        return None
    return _ffi.lib.nn_gpu_device_name().decode("utf-8") or None


def gpu_enabled() -> bool:
    """True when large Dense/Conv2D networks currently run on the GPU. Off by default."""
    return bool(_ffi.lib.nn_gpu_enabled())


def set_gpu_enabled(enabled: bool) -> None:
    """Choose between the GPU (when available) and the CPU kernels. The default is the CPU."""
    _ffi.lib.nn_gpu_set_enabled(int(enabled))

__all__ = [
    "gpu_available", "gpu_device", "gpu_enabled", "set_gpu_enabled",
    "AdamW", "BinaryCrossEntropy", "Conv2D", "MaxPool2D", "Flatten", "LayerNorm", "Dropout", "Dense", "History", "MSE", "NNError",
    "SGD", "LayerState", "ModelState", "ParameterState", "TensorState",
    "TensorStats", "TrainingUpdate", "Sequential", "Model", "sequential", "Activation", "Optimizer",
    "Loss", "_ffi",
    "ActionSpace", "EpsilonDecay", "PPOAgent", "PPOUpdate", "PolicyType",
    "QLearningAgent", "QLearningTelemetry", "QTable",
    "layers", "losses", "optimizers",
]
