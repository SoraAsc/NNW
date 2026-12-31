# C# (.NET) API

[Português](../pt/csharp_api.md) | **English**

## Quick Example

```csharp
using NNW.Core.NN;

using var model = new Model(2);
model.AddDense(16, Activation.ReLU);
model.AddLayerNorm();
model.AddDropout(0.2f);
model.AddDense(1, Activation.Sigmoid);

using var trainer = Trainer.Create(model, OptimizerType.AdamW, LossType.BinaryCrossEntropy,
    epochs: 200, batchSize: 4, learningRate: 0.01f);
trainer.SetLrSchedule(2 /* cosine */, 1e-4f);
trainer.Fit(inputs, targets);

var predictions = model.Predict(inputs);
```

Enable GPU with `Gpu.IsEnabled = true;` (check `Gpu.IsAvailable` and `Gpu.DeviceName`).
