import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import assert from 'node:assert/strict';
import { after, test } from 'node:test';
import { createNNW } from '../dist/index.js';

const nnw = await createNNW();
const directory = mkdtempSync(join(tmpdir(), "nnw-integration-"));
after(() => rmSync(directory, { recursive: true, force: true }));

test('training, callbacks, inspection, checkpoints and native errors', () => {
  const model = nnw.createModel(2).addDense(3, 'tanh').addDense(1, 'sigmoid');
  const trainer = nnw.createTrainer(model, { optimizer: 'adamw', batchSize: 4, learningRate: 0.03 });
  const x = [0, 0, 0, 1, 1, 0, 1, 1];
  const y = [0, 1, 1, 0];
  try {
    let updates = 0;
    const loss = trainer.train(x, y, ({ state }) => {
      ++updates;
      const layer = state.layers[0];
      for (const parameter of layer.parameters) {
        assert.equal(parameter.stats.count, parameter.data.length);
        assert.equal(parameter.stats.min, Math.min(...parameter.data));
        assert.equal(parameter.stats.max, Math.max(...parameter.data));
        assert.equal(parameter.gradientStats.count, parameter.gradient.length);
      }
      assert.equal(layer.inputStats.count, 8);
      assert.equal(layer.outputStats.count, 12);
    });
    assert.ok(Number.isFinite(loss));
    assert.equal(updates, 1);
    assert.throws(() => trainer.train(x, y, () => { throw new Error('callback failure'); }), /callback failure/);
    assert.ok(Number.isFinite(trainer.train(x, y)));
    const before = model.predict(x);
    const checkpoint = nnw.saveCheckpoint({ model });
    model.resetParameters();
    nnw.loadCheckpoint(checkpoint, { model });
    assert.deepEqual(model.predict(x), before);
    model.save(join(directory, 'model.nnw'));
    for (const source of [join(directory, 'model.nnw'), model.serialize(), readFileSync(join(directory, 'model.nnw'))]) {
      const restored = nnw.loadModel(source);
      try { assert.deepEqual(restored.predict(x), before); }
      finally { restored.dispose(); }
    }
    assert.throws(() => nnw.loadCheckpoint(new ArrayBuffer(0), { model }), /truncated/);
    assert.throws(() => model.addDense(1, 999));
    assert.equal(model.predict(x).length, 4);
  } finally { trainer.dispose(); model.dispose(); }
  assert.throws(() => model.predict(x), /dispose/);
});

test('Q-learning, epsilon decay, independent tables and persistence', () => {
  const agent = nnw.createQLearningAgent({ states: 3, actions: 2, learningRate: 0.5, discountFactor: 0.9 });
  try {
    agent.update(0, 1, 2, 1, true);
    assert.equal(agent.exportQTable()[1], 1);
    const checkpoint = agent.saveCheckpoint();
    assert.equal(new TextDecoder().decode(new Uint8Array(checkpoint, 0, 9)), "RLAGENTV1");
    agent.save(join(directory, "agent.nnw"));
    const restored = nnw.loadQLearningAgent(join(directory, "agent.nnw"));
    try { assert.deepEqual(restored.exportQTable(), agent.exportQTable()); }
    finally { restored.dispose(); }
    agent.importQTable(new Float32Array(6));
    agent.loadCheckpoint(checkpoint);
    assert.equal(agent.exportQTable()[1], 1);
  } finally { agent.dispose(); }
  const table = nnw.createQTable(3, 2);
  try {
    table.set(1, 1, 3.5);
    table.save(join(directory, 'table.nnw'));
    const restored = nnw.loadQTable(join(directory, 'table.nnw'));
    try { assert.equal(restored.get(1, 1), 3.5); }
    finally { restored.dispose(); }
  } finally { table.dispose(); }
});

for (const [actionSpace, outputs, multiDiscreteSizes, actionDim] of [
  ['discrete', 2, undefined, 1], ['continuous', 2, undefined, 2],
  ['multiDiscrete', 5, [2, 3], 2], ['multiBinary', 2, undefined, 2],
]) {
  test(`PPO ${actionSpace}: rollout, update callback and evaluation`, () => {
    const actor = nnw.createModel(2).addDense(outputs);
    const critic = nnw.createModel(2).addDense(1);
    const agent = nnw.createPPOAgent(actor, critic, {
      actionSpace, multiDiscreteSizes, numEnvs: 1, rolloutSteps: 2, minibatchSize: 2, epochs: 1,
    });
    try {
      let updates = 0;
      agent.setUpdateCallback((update) => {
        assert.ok(Number.isFinite(update.policyLoss));
        assert.ok(update.actor.layers[0].parameters[0].stats);
        ++updates;
      });
      for (let i = 0; i < 2; ++i) {
        const step = agent.collectStep([0.1, 0.2], 1);
        assert.equal(step.actions.length, actionDim);
        agent.storeTransition([0.1, 0.2], 1, step.actions, step.logProbs, [1], [0], step.values);
      }
      agent.train([0], [0]);
      assert.equal(updates, 1);
      agent.training = false;
      assert.deepEqual(agent.collectStep([0.1, 0.2], 1), agent.collectStep([0.1, 0.2], 1));
    } finally { agent.dispose(); actor.dispose(); critic.dispose(); }
  });
}

test('CNN layers train and preserve predictions after serialization', () => {
  const model = nnw.createModel([1, 6, 6])
    .addConv2D(2, 3, 3, {}, 'relu').addMaxPool2D(2).addFlatten().addDense(1, 'sigmoid');
  const trainer = nnw.createTrainer(model, { optimizer: 'sgd', batchSize: 2 });
  const x = Array(72).fill(1);
  try {
    assert.equal(model.inputDim, 36);
    assert.equal(model.outputDim, 1);
    assert.ok(Number.isFinite(trainer.train(x, [0, 1])));
    const predictions = model.predict(x);
    const path = join(directory, 'cnn.nnw');
    model.save(path);
    const restored = nnw.loadModel(readFileSync(path));
    try { assert.deepEqual(restored.predict(x), predictions); }
    finally { restored.dispose(); }
    assert.equal(predictions.length, 2);
    assert.ok(predictions.every(Number.isFinite));
    assert.throws(() => model.addMaxPool2D(0), /positive/);
  } finally {
    trainer.dispose();
    model.dispose();
  }
});

test('gpu option falls back to the CPU build where WebGPU is unavailable', async () => {
  const auto = await createNNW({ gpu: 'auto' });
  assert.deepEqual(auto.gpu, { enabled: false, device: null, build: false });
  await assert.rejects(createNNW({ gpu: 'require' }), /GPU requested but unavailable: .*WebGPU/);

  // On a CPU instance the async methods give exactly the synchronous results.
  const make = () => auto.createModel(2).addDense(3, 'tanh').addDense(1, 'sigmoid');
  const a = make();
  const b = make();
  b.importParameters(a.exportParameters());
  const x = [0, 0, 0, 1, 1, 0, 1, 1];
  const y = [0, 1, 1, 0];
  const config = { optimizer: 'sgd', batchSize: 4, learningRate: 0.1, shuffle: false };
  const trainerA = auto.createTrainer(a, config);
  const trainerB = auto.createTrainer(b, config);
  try {
    assert.deepEqual(await b.predictAsync(x), a.predict(x));
    assert.equal(await trainerB.trainAsync(x, y), trainerA.train(x, y));
    assert.deepEqual(b.exportParameters(), a.exportParameters());
    assert.equal((await b.inspectAsync()).layers.length, 2);
    auto.setGpuEnabled(true); // no GPU build: harmless
  } finally {
    trainerA.dispose(); trainerB.dispose(); a.dispose(); b.dispose();
  }
});

test('PPO async methods match the synchronous ones on a CPU instance', async () => {
  const build = () => {
    const actor = nnw.createModel(2).addDense(4, 'tanh').addDense(2, 'linear');
    const critic = nnw.createModel(2).addDense(4, 'tanh').addDense(1, 'linear');
    return { actor, critic, agent: nnw.createPPOAgent(actor, critic, {
      actionSpace: 'discrete', numEnvs: 1, rolloutSteps: 2, minibatchSize: 2 }) };
  };
  const { actor, critic, agent } = build();
  try {
    agent.training = false;
    const sync = agent.collectStep([0.1, 0.2], 1);
    assert.deepEqual(await agent.collectStepAsync([0.1, 0.2], 1), sync);
    agent.training = true;
    for (let i = 0; i < 2; i++) {
      const step = await agent.collectStepAsync([0.1, 0.2], 1);
      agent.storeTransition([0.1, 0.2], 1, step.actions, step.logProbs, [1], [0], step.values);
    }
    await agent.trainAsync([0], [0]);
  } finally { agent.dispose(); actor.dispose(); critic.dispose(); }
});
