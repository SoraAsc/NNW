# C++ Guide

[Português](../pt/cpp_guide.md) | **English**

Use the ergonomic C++17 facade in [`include/nnw/nnw.h`](../../include/nnw/nnw.h).

## Building and Training a Model

```cpp
#include "nnw/nnw.h"

nnw::Model model({2});
model.add_dense(16, nnw::Activation::ReLU)
     .add_layer_norm()
     .add_dropout(0.2f)
     .add_dense(1, nnw::Activation::Sigmoid)
     .compile(nnw::AdamW{0.01f}, nnw::BinaryCrossEntropy{}, {.epochs = 100, .batch_size = 4});

model.fit(inputs, targets);
auto predictions = model.predict(inputs);
model.save("model.nnw");
```

Available layer builders: `add_conv2d`, `add_max_pool2d`, `add_flatten`, `add_layer_norm`, `add_dropout`, and `add_dense`.
