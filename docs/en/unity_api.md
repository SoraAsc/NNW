# Unity API

[Português](../pt/unity_api.md) | **English**

## Installation

In Unity, open **Window → Package Manager → Add package from git URL…** and enter:

```text
https://github.com/SoraAsc/NNW.git#unity
```

Pin a release with `#upm/v0.7.0`.

## Quick Example

```csharp
using NNW.Core.NN;

using var model = new Model(new uint[] { 1, 28, 28 });
model.AddConv2D(8, 3, 3, Activation.ReLU);
model.AddMaxPool2D(2, 2);
model.AddFlatten();
model.AddLayerNorm();
model.AddDropout(0.2f);
model.AddDense(10, Activation.Softmax);
```

In trainers, call `trainer.SetLrSchedule(2 /* cosine */, 1e-4f);` to decay the learning rate across epochs. Enable GPU on desktop with `Gpu.IsEnabled = true;`.
