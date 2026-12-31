from __future__ import annotations

from dataclasses import dataclass, field
import ctypes
import weakref
from pathlib import Path
from types import TracebackType
from typing import Callable, Iterable

import numpy as np
from numpy.typing import ArrayLike

from . import _ffi, enums


class NNError(RuntimeError):
    """Raised when the native NNW library rejects an operation."""


@dataclass(frozen=True)
class Dense:
    units: int
    activation: enums.Activation | str = enums.Activation.LINEAR

    def __post_init__(self):
        if not isinstance(self.units, int) or self.units <= 0:
            raise ValueError("Dense units must be a positive integer")
        object.__setattr__(self, "activation", enums.activation_value(self.activation))


def _pair(value):
    pair = (value, value) if isinstance(value, int) else tuple(value)
    if len(pair) != 2 or any(not isinstance(v, int) or v <= 0 for v in pair):
        raise ValueError("Expected a positive integer or a pair of positive integers")
    return pair


@dataclass(frozen=True)
class Conv2D:
    filters: int
    kernel_size: int | tuple[int, int] = 3
    activation: enums.Activation | str = enums.Activation.LINEAR
    stride: int | tuple[int, int] = 1
    padding: int | tuple[int, int] = 0

    def __post_init__(self):
        if not isinstance(self.filters, int) or self.filters <= 0:
            raise ValueError("Conv2D filters must be positive")
        object.__setattr__(self, "kernel_size", _pair(self.kernel_size))
        object.__setattr__(self, "stride", _pair(self.stride))
        padding = (self.padding, self.padding) if isinstance(self.padding, int) else tuple(self.padding)
        if len(padding) != 2 or any(not isinstance(v, int) or v < 0 for v in padding):
            raise ValueError("Padding must contain two nonnegative integers")
        object.__setattr__(self, "padding", padding)
        object.__setattr__(self, "activation", enums.activation_value(self.activation))


@dataclass(frozen=True)
class MaxPool2D:
    kernel_size: int | tuple[int, int] = 2
    stride: int | tuple[int, int] | None = None

    def __post_init__(self):
        object.__setattr__(self, "kernel_size", _pair(self.kernel_size))
        object.__setattr__(self, "stride", self.kernel_size if self.stride is None else _pair(self.stride))


@dataclass(frozen=True)
class Flatten:
    pass


@dataclass(frozen=True)
class LayerNorm:
    epsilon: float = 1e-5


@dataclass(frozen=True)
class Dropout:
    rate: float = 0.5


@dataclass(frozen=True)
class SGD:
    learning_rate: float = 1e-2


@dataclass(frozen=True)
class AdamW:
    learning_rate: float = 1e-3


@dataclass(frozen=True)
class MSE:
    pass


@dataclass(frozen=True)
class BinaryCrossEntropy:
    pass


@dataclass
class History:
    losses: list[float] = field(default_factory=list)

    @property
    def history(self) -> dict[str, list[float]]:
        return {"loss": self.losses}


@dataclass(frozen=True)
class TensorStats:
    count: int
    min: float
    max: float
    mean: float
    stddev: float


@dataclass(frozen=True)
class TensorState:
    data: np.ndarray
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ParameterState:
    name: str
    gradient_name: str
    data: np.ndarray
    gradient: np.ndarray | None
    shape: tuple[int, ...]
    stats: TensorStats | None
    gradient_stats: TensorStats | None


@dataclass(frozen=True)
class LayerState:
    name: str
    description: str
    parameters: tuple[ParameterState, ...]
    input: TensorState | None
    output: TensorState | None
    input_stats: TensorStats | None
    output_stats: TensorStats | None


@dataclass(frozen=True)
class ModelState:
    layers: tuple[LayerState, ...]
    total_parameters: int


@dataclass(frozen=True)
class TrainingUpdate:
    loss: float
    epoch: int
    step: int
    state: ModelState


def _error(prefix: str) -> NNError:
    message = _ffi.lib.nn_get_last_error()
    detail = message.decode("utf-8") if message else "unknown native error"
    return NNError(f"{prefix}: {detail}")


def _array(value: ArrayLike, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 1-D or 2-D array")
    return np.ascontiguousarray(array, dtype=np.float32)


def _ptr(array: np.ndarray) -> object:
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _name(read: Callable, *args) -> str:
    size = read(*args, None, 0)
    if size == 0:
        return ""
    buffer = ctypes.create_string_buffer(size)
    read(*args, buffer, size)
    return buffer.value.decode("utf-8")


def _view(read: Callable, handle: int, layer_index: int) -> TensorState | None:
    count = ctypes.c_size_t()
    rank = ctypes.c_size_t()
    shape = (ctypes.c_size_t * 8)()
    ptr = read(handle, layer_index, ctypes.byref(count), shape, 8, ctypes.byref(rank))
    if not ptr:
        return None
    data = np.ctypeslib.as_array(ptr, shape=(count.value,)).copy()
    data.setflags(write=False)
    return TensorState(data, tuple(shape[i] for i in range(rank.value)))


def _stats(read: Callable, handle: int, layer_index: int) -> TensorStats | None:
    values = (ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float())
    if not read(handle, layer_index, *(ctypes.byref(value) for value in values)):
        return None
    return TensorStats(0, values[0].value, values[1].value,
                       values[2].value, values[3].value)


def _gradient_stats(handle: int, layer_index: int,
                    parameter_index: int) -> TensorStats | None:
    values = (ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float())
    if not _ffi.lib.nn_get_layer_gradient_stats(
            handle, layer_index, parameter_index,
            *(ctypes.byref(value) for value in values)):
        return None
    return TensorStats(0, values[0].value, values[1].value,
                       values[2].value, values[3].value)


class Sequential:
    def __init__(self, input_dim: int | None = None, layers: Iterable[Dense | Conv2D | MaxPool2D | Flatten] = (),
                 input_shape: tuple[int, ...] | None = None):
        if input_shape is None:
            input_shape = (input_dim,)
        input_shape = tuple(input_shape)
        if len(input_shape) not in (1, 3) or any(not isinstance(v, int) or v <= 0 for v in input_shape):
            raise ValueError("input_shape must contain one or three positive dimensions")
        count = int(np.prod(input_shape))
        if input_dim is not None and input_dim != count:
            raise ValueError("input_dim and input_shape describe different dimensions")
        self.input_shape = input_shape
        self.input_dim = count
        shape_buffer = (ctypes.c_size_t * len(input_shape))(*input_shape)
        self._handle = _ffi.lib.nn_create_model_with_shape(shape_buffer, len(input_shape))
        if not self._handle:
            raise _error("Could not create model")
        self._trainer: int | None = None
        self._callback: Callable | None = None
        self._finalizer = weakref.finalize(self, _ffi.lib.nn_free_model, self._handle)
        for layer in layers:
            self.add(layer)

    @property
    def output_dim(self) -> int:
        if not self._handle:
            raise RuntimeError("Model is closed")
        return int(_ffi.lib.nn_get_output_dim(self._handle))

    def add(self, layer: Dense | Conv2D | MaxPool2D | Flatten) -> Sequential:
        if not isinstance(layer, (Dense, Conv2D, MaxPool2D, Flatten, LayerNorm, Dropout)):
            raise TypeError("Unsupported layer type")
        if self._trainer is not None:
            raise RuntimeError("Cannot add layers after compile()")
        _ffi.lib.nn_clear_last_error()
        if isinstance(layer, Dense):
            _ffi.lib.nn_add_dense(self._handle, layer.units, int(layer.activation))
        elif isinstance(layer, Conv2D):
            _ffi.lib.nn_add_conv2d(self._handle, layer.filters, *layer.kernel_size,
                                 *layer.stride, *layer.padding, int(layer.activation))
        elif isinstance(layer, MaxPool2D):
            _ffi.lib.nn_add_max_pool2d(self._handle, *layer.kernel_size, *layer.stride)
        elif isinstance(layer, LayerNorm):
            _ffi.lib.nn_add_layer_norm(self._handle, float(layer.epsilon))
        elif isinstance(layer, Dropout):
            _ffi.lib.nn_add_dropout(self._handle, float(layer.rate))
        else:
            _ffi.lib.nn_add_flatten(self._handle)
        if _ffi.lib.nn_get_last_error():
            raise _error("Could not add layer")
        return self

    def dense(self, units: int, activation: enums.Activation | str = "linear") -> Sequential:
        return self.add(Dense(units, activation))

    def conv2d(self, filters, kernel_size=3, activation="linear", *, stride=1, padding=0):
        return self.add(Conv2D(filters, kernel_size, activation, stride, padding))

    def max_pool2d(self, kernel_size=2, *, stride=None):
        return self.add(MaxPool2D(kernel_size, stride))

    def flatten(self):
        return self.add(Flatten())

    def layer_norm(self, epsilon: float = 1e-5):
        return self.add(LayerNorm(epsilon))

    def dropout(self, rate: float = 0.5):
        return self.add(Dropout(rate))

    def _input_array(self, inputs):
        values = np.asarray(inputs, dtype=np.float32)
        if values.ndim == 4:
            if int(np.prod(values.shape[1:])) != self.input_dim:
                raise ValueError("Input dimensions do not match model")
            if hasattr(self, "input_shape") and tuple(values.shape[1:]) != self.input_shape:
                raise ValueError("Input shape does not match model")
            values = values.reshape(values.shape[0], -1)
        return _array(values, name="inputs")

    def compile(self, *, optimizer=AdamW(), loss=MSE(), epochs: int = 1,
                batch_size: int = 32, shuffle: bool = True,
                lr_schedule: str = "none", min_learning_rate: float = 0.0) -> Sequential:
        if _ffi.lib.nn_get_output_dim(self._handle) == 0:
            raise ValueError("Cannot compile a model without layers")
        optimizer_value, learning_rate = _optimizer_value(optimizer)
        loss_value = _loss_value(loss)
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        schedules = {"none": 0, "linear": 1, "cosine": 2}
        schedule_key = str(lr_schedule).lower()
        if schedule_key not in schedules:
            raise ValueError(f"Unsupported lr_schedule: {lr_schedule!r}")
        config = _ffi.NN_TrainerConfig(epochs, batch_size, int(shuffle), learning_rate)
        self._trainer = _ffi.lib.nn_create_trainer(
            self._handle, optimizer_value, loss_value, ctypes.byref(config))
        if not self._trainer:
            raise _error("Could not compile model")
        if schedules[schedule_key] != 0:
            _ffi.lib.nn_trainer_set_lr_schedule(
                self._trainer, schedules[schedule_key], float(min_learning_rate))
            if _ffi.lib.nn_get_last_error():
                raise _error("Could not configure LR schedule")
        return self

    def fit(self, inputs: ArrayLike, targets: ArrayLike,
            callback: Callable[[TrainingUpdate], None] | None = None) -> History:
        if not self._trainer:
            raise RuntimeError("Call compile() before fit()")
        x = self._input_array(inputs)
        y = _array(targets, name="targets")
        output_dim = _ffi.lib.nn_get_output_dim(self._handle)
        if x.shape[1] != self.input_dim:
            raise ValueError(f"inputs must have {self.input_dim} features")
        if y.shape[0] != x.shape[0] or y.shape[1] != output_dim:
            raise ValueError("targets shape does not match the model output")
        history = History()
        callback_errors: list[BaseException] = []
        if callback is not None:
            if not callable(callback):
                raise TypeError("callback must be callable")
            def on_update(loss: float, epoch: int, step: int, _model: object, _: object) -> None:
                try:
                    value = float(loss)
                    history.losses.append(value)
                    callback(TrainingUpdate(
                        loss=value,
                        epoch=int(epoch),
                        step=int(step),
                        state=self.inspect(),
                    ))
                except BaseException as exc:
                    callback_errors.append(exc)
            self._callback = _ffi.NN_TrainCallback(on_update)
            _ffi.lib.nn_trainer_set_callback(self._trainer, self._callback, None)
        else:
            self._callback = None
        _ffi.lib.nn_clear_last_error()
        loss = _ffi.lib.nn_train_fit(self._trainer, _ptr(x), x.shape[0], x.shape[1],
                                     _ptr(y), y.shape[1])
        if callback_errors:
            error = callback_errors.pop(0)
            callback_errors.clear()
            raise error
        if _ffi.lib.nn_get_last_error():
            raise _error("Could not train model")
        if not history.losses:
            history.losses.append(float(loss))
        return history

    def predict(self, inputs: ArrayLike) -> np.ndarray:
        x = self._input_array(inputs)
        if x.shape[1] != self.input_dim:
            raise ValueError(f"inputs must have {self.input_dim} features")
        output_dim = _ffi.lib.nn_get_output_dim(self._handle)
        if output_dim == 0:
            raise RuntimeError("Add at least one layer before predict()")
        output = np.empty((x.shape[0], output_dim), dtype=np.float32)
        _ffi.lib.nn_clear_last_error()
        _ffi.lib.nn_predict(self._handle, _ptr(x), x.shape[0], x.shape[1],
                            _ptr(output), output_dim)
        if _ffi.lib.nn_get_last_error():
            raise _error("Could not predict")
        return output

    def export_parameters(self) -> np.ndarray:
        count = _ffi.lib.nn_get_parameter_count(self._handle)
        values = np.empty(count, dtype=np.float32)
        if not _ffi.lib.nn_export_parameters(self._handle, _ptr(values), count):
            raise _error("Could not export parameters")
        return values

    def import_parameters(self, parameters: ArrayLike) -> None:
        values = np.ascontiguousarray(parameters, dtype=np.float32).reshape(-1)
        expected = _ffi.lib.nn_get_parameter_count(self._handle)
        if values.size != expected:
            raise ValueError(f"Expected {expected} parameters, got {values.size}")
        if not _ffi.lib.nn_import_parameters(self._handle, _ptr(values), values.size):
            raise _error("Could not import parameters")

    def reset_parameters(self) -> None:
        _ffi.lib.nn_reset_parameters(self._handle)

    def save(self, path: str | Path) -> None:
        target = str(path).encode("utf-8")
        if not _ffi.lib.nn_save_model(self._handle, target):
            raise _error("Could not save model")

    @classmethod
    def load(cls, path: str | Path) -> Sequential:
        handle = _ffi.lib.nn_load_model(str(path).encode("utf-8"))
        if not handle:
            raise _error("Could not load model")
        model = cls.__new__(cls)
        model.input_dim = int(_ffi.lib.nn_get_input_dim(handle))
        model._handle = handle
        model._trainer = None
        model._callback = None
        model._finalizer = weakref.finalize(model, _ffi.lib.nn_free_model, handle)
        return model

    def inspect(self) -> ModelState:
        layers: list[LayerState] = []
        for layer_index in range(_ffi.lib.nn_get_layer_count(self._handle)):
            parameters: list[ParameterState] = []
            tensor_count = _ffi.lib.nn_get_layer_tensor_count(self._handle, layer_index)
            layer_name = _name(_ffi.lib.nn_get_layer_name, self._handle, layer_index)
            description = _name(_ffi.lib.nn_get_layer_description,
                                self._handle, layer_index)
            for parameter_index in range(tensor_count):
                parameter_name = _name(_ffi.lib.nn_get_layer_parameter_name,
                                       self._handle, layer_index, parameter_index)
                count = ctypes.c_size_t()
                rank = ctypes.c_size_t()
                shape = (ctypes.c_size_t * 8)()
                ptr = _ffi.lib.nn_get_layer_parameter_data(
                    self._handle, layer_index, parameter_index,
                    ctypes.byref(count), shape, 8, ctypes.byref(rank))
                if not ptr:
                    break
                data = np.ctypeslib.as_array(ptr, shape=(count.value,)).copy()
                data.setflags(write=False)
                gradient_count = ctypes.c_size_t()
                gradient_rank = ctypes.c_size_t()
                gradient_shape = (ctypes.c_size_t * 8)()
                gradient_ptr = _ffi.lib.nn_get_layer_gradient_data(
                    self._handle, layer_index, parameter_index,
                    ctypes.byref(gradient_count), gradient_shape, 8,
                    ctypes.byref(gradient_rank))
                stats = (ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float())
                has_stats = _ffi.lib.nn_get_layer_parameter_stats(
                    self._handle, layer_index, parameter_index,
                    *(ctypes.byref(value) for value in stats))
                gradient = None
                if gradient_ptr:
                    gradient = np.ctypeslib.as_array(
                        gradient_ptr, shape=(gradient_count.value,)).copy()
                    gradient.setflags(write=False)
                parameter_stats = (TensorStats(
                    int(data.size), stats[0].value, stats[1].value,
                    stats[2].value, stats[3].value) if has_stats else None)
                gradient_stats = _gradient_stats(
                    self._handle, layer_index, parameter_index)
                if gradient_stats is not None:
                    gradient_stats = TensorStats(
                        int(gradient_count.value), gradient_stats.min,
                        gradient_stats.max, gradient_stats.mean,
                        gradient_stats.stddev)
                parameters.append(ParameterState(
                    name=parameter_name,
                    gradient_name=_name(_ffi.lib.nn_get_layer_gradient_name,
                                        self._handle, layer_index, parameter_index),
                    data=data,
                    gradient=gradient,
                    shape=tuple(shape[i] for i in range(rank.value)),
                    stats=parameter_stats,
                    gradient_stats=gradient_stats,
                ))
            input_view = _view(_ffi.lib.nn_get_layer_input_data,
                               self._handle, layer_index)
            output_view = _view(_ffi.lib.nn_get_layer_output_data,
                                self._handle, layer_index)
            input_stats = _stats(_ffi.lib.nn_get_layer_input_stats,
                                 self._handle, layer_index)
            output_stats = _stats(_ffi.lib.nn_get_layer_output_stats,
                                  self._handle, layer_index)
            if input_stats is not None and input_view is not None:
                input_stats = TensorStats(input_view.data.size, input_stats.min,
                                          input_stats.max, input_stats.mean,
                                          input_stats.stddev)
            if output_stats is not None and output_view is not None:
                output_stats = TensorStats(output_view.data.size, output_stats.min,
                                           output_stats.max, output_stats.mean,
                                           output_stats.stddev)
            layers.append(LayerState(
                name=layer_name,
                description=description,
                parameters=tuple(parameters),
                input=input_view,
                output=output_view,
                input_stats=input_stats,
                output_stats=output_stats,
            ))
        return ModelState(tuple(layers), sum(
            parameter.data.size for layer in layers for parameter in layer.parameters))

    def close(self) -> None:
        if self._trainer:
            _ffi.lib.nn_free_trainer(self._trainer)
            self._trainer = None
        if self._finalizer.alive:
            self._finalizer()

    def __enter__(self) -> Sequential:
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc_value: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()


def _optimizer_value(optimizer: SGD | AdamW) -> tuple[int, float]:
    if isinstance(optimizer, SGD):
        return int(enums.Optimizer.SGD), float(optimizer.learning_rate)
    if isinstance(optimizer, AdamW):
        return int(enums.Optimizer.ADAMW), float(optimizer.learning_rate)
    raise TypeError("optimizer must be SGD or AdamW")


def _loss_value(loss: MSE | BinaryCrossEntropy) -> int:
    if isinstance(loss, MSE):
        return int(enums.Loss.MSE)
    if isinstance(loss, BinaryCrossEntropy):
        return int(enums.Loss.BINARY_CROSS_ENTROPY)
    raise TypeError("loss must be MSE or BinaryCrossEntropy")


def sequential(input_dim: int) -> Sequential:
    return Sequential(input_dim)


Model = Sequential
