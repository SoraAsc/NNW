import assert from "node:assert/strict";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createNNW } from "../../bindings/typescript/dist/index.js";

const [source, destination] = process.argv.slice(2);
const nnw = await createNNW();
const model = nnw.loadModel(join(source, "model.nnw"));
const agent = nnw.loadQLearningAgent(join(source, "agent.nnw"));
const table = nnw.loadQTable(join(source, "table.nnw"));
const inputs = [0, 0, 0, 1, 1, 0, 1, 1];
const expected = readFileSync(join(source, "model-predictions.txt"), "utf8").trim().split(/\s+/).map(Number);
try {
  model.predict(inputs).forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-6));
  assert.equal(agent.states, 3);
  assert.equal(agent.actions, 2);
  assert.equal(agent.exportQTable()[1], 1);
  assert.ok(Math.abs(agent.epsilon - 0.7) < 1e-6);
  assert.equal(table.get(1, 1), 3.5);
  const trainer = nnw.createTrainer(model, { optimizer: "adamw", learningRate: 0.01, batchSize: 4 });
  try { assert.ok(Number.isFinite(trainer.train(inputs, [0, 1, 1, 0]))); }
  finally { trainer.dispose(); }
  mkdirSync(destination, { recursive: true });
  for (const name of ["actor", "critic"]) {
    const network = nnw.loadModel(join(source, `${name}.nnw`));
    try {
      const expected = readFileSync(join(source, `${name}-predictions.txt`), "utf8").trim().split(/\s+/).map(Number);
      network.predict(inputs).forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-6));
      network.save(join(destination, `${name}.nnw`));
      writeFileSync(join(destination, `${name}-predictions.txt`), Array.from(network.predict(inputs)).join("\n"));
    } finally { network.dispose(); }
  }
  const cnn = nnw.loadModel(join(source, "cnn.nnw"));
  try {
    const pixels = Array(72).fill(1);
    const expected = readFileSync(join(source, "cnn-predictions.txt"), "utf8").trim().split(/\s+/).map(Number);
    cnn.predict(pixels).forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 1e-6));
    const trainer = nnw.createTrainer(cnn, { batchSize: 2 });
    try { assert.ok(Number.isFinite(trainer.train(pixels, [0, 1]))); }
    finally { trainer.dispose(); }
    cnn.save(join(destination, "cnn.nnw"));
    writeFileSync(join(destination, "cnn-predictions.txt"), Array.from(cnn.predict(pixels)).join("\n"));
  } finally { cnn.dispose(); }
  model.save(join(destination, "model.nnw"));
  agent.save(join(destination, "agent.nnw"));
  table.save(join(destination, "table.nnw"));
  writeFileSync(join(destination, "model-predictions.txt"), Array.from(model.predict(inputs)).join("\n"));
} finally {
  model.dispose(); agent.dispose(); table.dispose();
}
console.log("Node: loaded native checkpoints, continued training and saved checkpoints");
