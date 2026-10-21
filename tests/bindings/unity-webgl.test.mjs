import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import vm from 'node:vm';
import { test } from 'node:test';

const root = fileURLToPath(new URL('../../', import.meta.url));
const { default: create } = await import(pathToFileURL(resolve(process.env.NNW_WASM_DIR ?? resolve(root, 'build-wasm'), 'nn_esm.mjs')));
const native = await create();
const host = await create();
const library = {};
const context = vm.createContext({
  Module: host, LibraryManager: { library }, TextEncoder, TextDecoder,
  mergeInto: Object.assign, console,
});
vm.runInContext(readFileSync(resolve(root, 'bindings/unity/Runtime/Plugins/nn.jslib'), 'utf8'), context);
context.NNState = library.$NNState;
context.NNState.module = native;
context.NNState.ready = true;

function alloc(values) {
  const ptr = host._malloc(values.length * 4);
  host.HEAPF32.set(values, ptr >> 2);
  return ptr;
}

test('every WebGL signature and function matches the public C headers and exports', () => {
  const abi = new Map();
  for (const header of ['api_nn.h', 'api_ppo.h', 'api_q_learning.h']) {
    const source = readFileSync(resolve(root, 'include', header), 'utf8').replace(/\/\/[^\n]*/g, '');
    for (const match of source.matchAll(/API\s+([\w\s*]+?)\s+(\w+)\s*\((.*?)\);/gs)) {
      const [, result, name, args] = match;
      const signature = type => type.includes('*') ? 'i' : ({ void: 'v', float: 'f', double: 'd' }[type.trim().split(/\s+/)[0]] ?? 'i');
      const parameters = args.trim() === 'void' ? [] : args.split(',');
      abi.set(name, signature(result) + parameters.map(signature).join(''));
    }
  }
  for (const [name, signature] of abi) {
    assert.equal(typeof native['_' + name], 'function', `WASM export ${name}`);
    assert.equal(typeof library[name], 'function', `Unity bridge ${name}`);
    assert.equal(library[name].length, signature.length - 1, `Unity argument count ${name}`);
    assert.equal(library[name + '__sig'], signature, `Unity signature ${name}`);
  }
});

test('WebGL training, separate stats pointers, callbacks and repeated error reads', () => {
  const model = library.nn_create_model(2);
  library.nn_add_dense(model, 1, 2);
  const cfg = host._malloc(16);
  host.HEAPU32.set([1, 2, 0], cfg >> 2);
  new DataView(host.HEAPU8.buffer).setFloat32(cfg + 12, 0.03, true);
  const trainer = library.nn_create_trainer(model, 1, 0, cfg);
  assert.ok(trainer);
  assert.equal(library.nn_create_trainer(model, 99, 0, cfg), 0);
  assert.match(host.UTF8ToString(library.nn_get_last_error()), /optimizer/i);
  library.nn_clear_last_error();
  const x = alloc([0, 1, 1, 0]), y = alloc([1, 0]);
  const outputs = [alloc([0]), alloc([0]), alloc([0]), alloc([0])];
  try {
    let calls = 0;
    host.dynCall_vfiiii = (callback, loss, epoch, step, handle, userData) => {
      assert.equal(callback, 42);
      assert.equal(userData, 99);
      assert.equal(handle, model);
      assert.ok(Number.isFinite(loss));
      ++calls;
    };
    library.nn_trainer_set_callback(trainer, 42, 99);
    assert.ok(Number.isFinite(library.nn_train_fit(trainer, x, 2, 2, y, 1)));
    assert.equal(calls, 1);
    assert.equal(library.nn_get_layer_parameter_stats(model, 0, 0, ...outputs), 1);
    const stats = outputs.map(ptr => host.HEAPF32[ptr >> 2]);
    assert.ok(stats.every(Number.isFinite));
    assert.ok(stats[0] <= stats[2] && stats[2] <= stats[1]);
    library.nn_add_dense(model, 0, 0);
    assert.ok(host.UTF8ToString(library.nn_get_last_error()).length > 0);
    // A successful call clears the native message without clearing the copied host buffer.
    library.nn_add_dense(model, 1, 0);
    assert.equal(host.UTF8ToString(library.nn_get_last_error()), '');
    assert.equal(host.UTF8ToString(library.nn_get_last_error()), '');
    library.nn_clear_last_error();
  } finally {
    library.nn_free_trainer(trainer);
    library.nn_free_model(model);
    [cfg, x, y, ...outputs].forEach(ptr => host._free(ptr));
  }
});

for (const [space, outputs, sizes, actionDim] of [[0, 2, [], 1], [1, 2, [], 2], [2, 5, [2, 3], 2], [3, 2, [], 2]]) {
  test(`WebGL PPO space ${space}: memory transfers and callbacks`, () => {
    const actor = library.nn_create_model(2), critic = library.nn_create_model(2);
    library.nn_add_dense(actor, outputs, 0);
    library.nn_add_dense(critic, 1, 0);
    const sizesPtr = host._malloc(sizes.length * 4);
    host.HEAPU32.set(sizes, sizesPtr >> 2);
    const agent = library.rl_ppo_create_agent(actor, critic, space, sizesPtr, sizes.length,
      1, 1, 2, 0.001, 0.99, 0.95, 0.2, 0.5, 0.01, 0.5, 1, 2);
    assert.ok(agent);
    const states = alloc([0.1, 0.2]), actions = alloc(Array(actionDim).fill(0));
    const logs = alloc([0]), values = alloc([0]), rewards = alloc([1]), terminals = alloc([0]);
    try {
      let updates = 0;
      host.dynCall_vfffiiiii = (callback, policy, value, entropy, epoch, step, a, c, userData) => {
        assert.equal(callback, 17);
        assert.equal(userData, 91);
        assert.equal(a, actor);
        assert.equal(c, critic);
        assert.ok([policy, value, entropy].every(Number.isFinite));
        ++updates;
      };
      library.rl_ppo_set_update_callback(agent, 17, 91);
      for (let i = 0; i < 2; ++i) {
        library.rl_ppo_collect_step(agent, states, 1, actions, logs, values);
        assert.equal(host.UTF8ToString(library.rl_ppo_get_last_error()), '');
        library.rl_ppo_store_transition(agent, states, 1, actions, logs, rewards, terminals, values);
      }
      library.rl_ppo_train(agent, values, 1, terminals);
      assert.equal(host.UTF8ToString(library.rl_ppo_get_last_error()), '');
      assert.equal(updates, 1);
    } finally {
      library.rl_ppo_free_agent(agent);
      library.nn_free_model(actor); library.nn_free_model(critic);
      [sizesPtr, states, actions, logs, values, rewards, terminals].forEach(ptr => host._free(ptr));
      library.rl_ppo_clear_last_error();
    }
  });
}
