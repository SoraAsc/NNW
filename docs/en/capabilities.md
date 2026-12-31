# Capability Comparison

[Português](../pt/capabilities.md) | **English**

All bindings share the same C++17 core, `.nnw` checkpoint format, and learning features.

| Capability | C / C++ | Python | TypeScript / WASM | C# | Unity |
| --- | --- | --- | --- | --- | --- |
| Dense layers & activations | Yes | Yes | Yes | Yes | Yes |
| Conv2D, MaxPool2D & Flatten | Yes | Yes | Yes | Yes | Yes |
| LayerNorm | Yes | Yes | Yes | Yes | Yes |
| Dropout | Yes | Yes | Yes | Yes | Yes |
| LR Scheduler (Linear / Cosine) | Yes | Yes | Yes | Yes | Yes |
| SGD & AdamW optimizers | Yes | Yes | Yes | Yes | Yes |
| MSE & Binary Cross-Entropy | Yes | Yes | Yes | Yes | Yes |
| PPO (Discrete, Continuous, MultiDiscrete, MultiBinary) | Yes | Yes | Yes | Yes | Yes |
| Tabular Q-Learning & Q-Tables | Yes | Yes | Yes | Yes | Yes |
| Cross-language `.nnw` checkpoints | Yes | Yes | Yes | Yes | Yes |
| Optional WebGPU acceleration | Yes | Yes | Yes (Browser) | Yes | Yes |
