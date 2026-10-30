from .core import (
    AdamW, BinaryCrossEntropy, Conv2D, MaxPool2D, Flatten, Dense, History, MSE, NNError, SGD,
    LayerState, ModelState, ParameterState, TensorState, TensorStats,
    TrainingUpdate,
    Sequential, Model, sequential,
)
from .enums import Activation, Optimizer, Loss
from . import layers, losses, optimizers
from . import _ffi


def gpu_device() -> str | None:
    """Name of the GPU used for large dense/conv layers, or None when running on the CPU.

    Needs a native library built with NNW_ENABLE_WEBGPU=ON. Set NNW_GPU=0 to disable it.
    """
    if not _ffi.lib.nn_gpu_enabled():
        return None
    return _ffi.lib.nn_gpu_device_name().decode("utf-8") or None


def set_gpu_enabled(enabled: bool) -> None:
    """Turn the GPU path on or off at runtime (no effect without a GPU build)."""
    _ffi.lib.nn_gpu_set_enabled(int(enabled))

from .rl import (
    ActionSpace, EpsilonDecay, PPOAgent, PPOUpdate, PolicyType,
    QLearningAgent, QLearningTelemetry, QTable,
)

__all__ = [
    "gpu_device", "set_gpu_enabled",
    "AdamW", "BinaryCrossEntropy", "Conv2D", "MaxPool2D", "Flatten", "Dense", "History", "MSE", "NNError",
    "SGD", "LayerState", "ModelState", "ParameterState", "TensorState",
    "TensorStats", "TrainingUpdate", "Sequential", "Model", "sequential", "Activation", "Optimizer",
    "Loss", "_ffi",
    "ActionSpace", "EpsilonDecay", "PPOAgent", "PPOUpdate", "PolicyType",
    "QLearningAgent", "QLearningTelemetry", "QTable",
    "layers", "losses", "optimizers",
]
