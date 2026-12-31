# Python API

[Português](../pt/python_api.md) | **English**

## Installation

Download the prebuilt wheel from [GitHub Releases](https://github.com/SoraAsc/NNW/releases):

```sh
pip install nnw-0.7.0-*.whl
```

## Quick Example

```python
import numpy as np
import nnw

x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
y = np.array([[0], [1], [1], [0]], dtype=np.float32)

with nnw.Sequential(input_dim=2) as model:
    model.dense(16, "relu").layer_norm().dropout(0.2).dense(1, "sigmoid")
    model.compile(
        optimizer=nnw.AdamW(0.01),
        loss=nnw.BinaryCrossEntropy(),
        epochs=200,
        batch_size=4,
        lr_schedule="cosine",
        min_learning_rate=1e-4,
    )
    history = model.fit(x, y)
    preds = model.predict(x)
    model.save("xor.nnw")
```

## Layers & GPU

- Layers: `nnw.Dense`, `nnw.Conv2D`, `nnw.MaxPool2D`, `nnw.Flatten`, `nnw.LayerNorm`, `nnw.Dropout`.
- GPU: `nnw.set_gpu_enabled(True)` (check with `nnw.gpu_available()` and `nnw.gpu_device()`).
- RL: `nnw.PPO` and `nnw.QLearningAgent` / `nnw.QTable`.
