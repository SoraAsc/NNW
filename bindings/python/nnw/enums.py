from enum import IntEnum
from typing import TypeAlias

class Activation(IntEnum):
    LINEAR = 0
    RELU = 1
    SIGMOID = 2
    TANH = 3
    SOFTMAX = 4

class Optimizer(IntEnum):
    SGD = 0
    ADAMW = 1

class Loss(IntEnum):
    MSE = 0
    BINARY_CROSS_ENTROPY = 1


ActivationLike: TypeAlias = Activation | str


def activation_value(value: ActivationLike) -> Activation:
    if isinstance(value, Activation):
        return value
    if isinstance(value, str):
        try:
            return Activation[value.upper()]
        except KeyError as exc:
            raise ValueError(f"Unknown activation: {value}") from exc
    raise TypeError("activation must be an Activation value or string")
