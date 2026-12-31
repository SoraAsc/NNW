# TypeScript / WebAssembly API

[Português](../pt/typescript_api.md) | **English**

## Installation

```sh
npm install https://github.com/SoraAsc/NNW/releases/download/v0.7.0/nnw-0.7.0.tgz
```

## Quick Example

```ts
import { createNNW } from "nnw";

const nnw = await createNNW();
const model = nnw.createModel(2);
model.addDense(16, "relu").addLayerNorm().addDropout(0.2).addDense(1, "sigmoid");

const trainer = nnw.createTrainer(model, {
  optimizer: "adamw",
  loss: "bce",
  epochs: 200,
  batchSize: 4,
  learningRate: 0.01,
});
trainer.setLrSchedule("cosine", 1e-4);
trainer.fit(inputs, targets);

const preds = model.predict(inputs);
trainer.dispose();
model.dispose();
```

## GPU in the browser (optional)

Pass `{ gpu: "auto" }` to `createNNW({ gpu: "auto" })` in browsers supporting WebGPU + JSPI. When unavailable, it falls back to the CPU WASM build automatically.
