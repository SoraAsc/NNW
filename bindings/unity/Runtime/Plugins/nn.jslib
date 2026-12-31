mergeInto(LibraryManager.library, {

  $NNState: {
    module: null, ready: false, loading: false, nnErrorCopy: 0, rlErrorCopy: 0,
    tensorCopy: 0, tensorCopyCapacity: 0,
    callbackBridges: {},
    forwardCallback: function (signature, callback, args) {
      if (!callback) return;
      var dynCall = Module['dynCall_' + signature];
      if (dynCall) return dynCall.apply(null, [callback].concat(args));
      var table = Module.wasmTable || (Module.asm && Module.asm.__indirect_function_table);
      if (table) return table.get(callback).apply(null, args);
      throw new Error('Unity WebGL callback table is unavailable');
    },
    setCallback: function (key, signature, callback, userData, setter, nativeHandle) {
      var previous = NNState.callbackBridges[key];
      if (previous) {
        setter(nativeHandle, 0, 0);
        NNState.module.removeFunction(previous);
        delete NNState.callbackBridges[key];
      }
      if (!callback) return;
      var bridge = NNState.module.addFunction(function () {
        var args = Array.prototype.slice.call(arguments);
        args[args.length - 1] = userData;
        NNState.forwardCallback(signature, callback, args);
      }, signature);
      NNState.callbackBridges[key] = bridge;
      setter(nativeHandle, bridge, 0);
    },
    copyPath: function (hostPtr) {
      var end = hostPtr;
      while (Module.HEAPU8[end]) ++end;
      var value = new TextDecoder().decode(Module.HEAPU8.subarray(hostPtr, end));
      var bytes = new TextEncoder().encode(value);
      var ptr = NNState.module._malloc(bytes.length + 1);
      NNState.module.HEAPU8.set(bytes, ptr);
      NNState.module.HEAPU8[ptr + bytes.length] = 0;
      return ptr;
    },
    copyTensorResult: function (symbol, args, countOut, shapeOut, capacity, rankOut, output) {
      var countPtr = NNState.module._malloc(4), rankPtr = NNState.module._malloc(4);
      var shapePtr = NNState.module._malloc(capacity * 4);
      var dataPtr = NNState.module['_' + symbol.slice(1)].apply(null, args.concat([countPtr, shapePtr, capacity, rankPtr]));
      var count = NNState.module.HEAPU32[countPtr >> 2], rank = NNState.module.HEAPU32[rankPtr >> 2];
      if (dataPtr) {
        if (count > NNState.tensorCopyCapacity) {
          if (NNState.tensorCopy) Module._free(NNState.tensorCopy);
          NNState.tensorCopy = Module._malloc(count * 4);
          NNState.tensorCopyCapacity = count;
        }
        Module.HEAPU32[countOut >> 2] = count;
        Module.HEAPU32[rankOut >> 2] = rank;
        Module.HEAPU32.set(NNState.module.HEAPU32.subarray(shapePtr >> 2, (shapePtr >> 2) + Math.min(rank, capacity)), shapeOut >> 2);
        Module.HEAPF32.set(NNState.module.HEAPF32.subarray(dataPtr >> 2, (dataPtr >> 2) + count), NNState.tensorCopy >> 2);
      }
      NNState.module._free(countPtr); NNState.module._free(shapePtr); NNState.module._free(rankPtr);
      return dataPtr ? NNState.tensorCopy : 0;
    },
    copyStatsResult: function (symbol, args, min, max, mean, stddev) {
      var nativeOut = NNState.module._malloc(16);
      var ok = NNState.module['_' + symbol.slice(1)].apply(null, args.concat([nativeOut, nativeOut + 4, nativeOut + 8, nativeOut + 12]));
      if (ok) {
        Module.HEAPF32[min >> 2] = NNState.module.HEAPF32[nativeOut >> 2];
        Module.HEAPF32[max >> 2] = NNState.module.HEAPF32[(nativeOut + 4) >> 2];
        Module.HEAPF32[mean >> 2] = NNState.module.HEAPF32[(nativeOut + 8) >> 2];
        Module.HEAPF32[stddev >> 2] = NNState.module.HEAPF32[(nativeOut + 12) >> 2];
      }
      NNState.module._free(nativeOut);
      return ok;
    }
  },

  nn_get_last_error__sig: 'i',
  nn_get_last_error__deps: ['$NNState'],
  nn_get_last_error: function () {
    if (NNState.nnErrorCopy) Module._free(NNState.nnErrorCopy);
    NNState.nnErrorCopy = 0;
    var source = NNState.module._nn_get_last_error();
    if (!source) return 0;
    var message = NNState.module.UTF8ToString(source);
    var bytes = new TextEncoder().encode(message);
    NNState.nnErrorCopy = Module._malloc(bytes.length + 1);
    Module.HEAPU8.set(bytes, NNState.nnErrorCopy);
    Module.HEAPU8[NNState.nnErrorCopy + bytes.length] = 0;
    return NNState.nnErrorCopy;
  },

  nn_clear_last_error__sig: 'v',
  nn_clear_last_error__deps: ['$NNState'],
  nn_clear_last_error: function () {
    NNState.module._nn_clear_last_error();
    if (NNState.nnErrorCopy) Module._free(NNState.nnErrorCopy);
    NNState.nnErrorCopy = 0;
  },

  rl_get_last_error__sig: 'i',
  rl_get_last_error__deps: ['$NNState'],
  rl_get_last_error: function () {
    if (NNState.rlErrorCopy) Module._free(NNState.rlErrorCopy);
    NNState.rlErrorCopy = 0;
    var source = NNState.module._rl_get_last_error();
    if (!source) return 0;
    var message = NNState.module.UTF8ToString(source);
    var bytes = new TextEncoder().encode(message);
    NNState.rlErrorCopy = Module._malloc(bytes.length + 1);
    Module.HEAPU8.set(bytes, NNState.rlErrorCopy);
    Module.HEAPU8[NNState.rlErrorCopy + bytes.length] = 0;
    return NNState.rlErrorCopy;
  },

  rl_clear_last_error__sig: 'v',
  rl_clear_last_error__deps: ['$NNState'],
  rl_clear_last_error: function () {
    NNState.module._rl_clear_last_error();
    if (NNState.rlErrorCopy) Module._free(NNState.rlErrorCopy);
    NNState.rlErrorCopy = 0;
  },

  rl_ppo_get_last_error__sig: 'i',
  rl_ppo_get_last_error__deps: ['$NNState'],
  rl_ppo_get_last_error: function () {
    if (NNState.rlErrorCopy) Module._free(NNState.rlErrorCopy);
    NNState.rlErrorCopy = 0;
    var source = NNState.module._rl_ppo_get_last_error();
    if (!source) return 0;
    var message = NNState.module.UTF8ToString(source);
    var bytes = new TextEncoder().encode(message);
    NNState.rlErrorCopy = Module._malloc(bytes.length + 1);
    Module.HEAPU8.set(bytes, NNState.rlErrorCopy);
    Module.HEAPU8[NNState.rlErrorCopy + bytes.length] = 0;
    return NNState.rlErrorCopy;
  },

  rl_ppo_clear_last_error__sig: 'v',
  rl_ppo_clear_last_error__deps: ['$NNState'],
  rl_ppo_clear_last_error: function () {
    NNState.module._rl_ppo_clear_last_error();
    if (NNState.rlErrorCopy) Module._free(NNState.rlErrorCopy);
    NNState.rlErrorCopy = 0;
  },

  rl_ppo_create_agent__sig: 'iiiiiiiiifffffffii',
  rl_ppo_create_agent__deps: ['$NNState'],
  rl_ppo_create_agent: function (actor, critic, space, sizes, size_count, optimizer,
      num_envs, rollout_steps, learning_rate, gamma, gae_lambda, clip_range,
      value_loss_coef, entropy_coef, max_grad_norm, epochs, minibatch_size) {
    var nativeSizes = size_count ? NNState.module._malloc(size_count * 4) : 0;
    if (size_count) NNState.module.HEAPU32.set(Module.HEAPU32.subarray(sizes >> 2, (sizes >> 2) + size_count), nativeSizes >> 2);
    var agent = NNState.module._rl_ppo_create_agent(actor, critic, space, nativeSizes, size_count,
      optimizer, num_envs, rollout_steps, learning_rate, gamma, gae_lambda, clip_range,
      value_loss_coef, entropy_coef, max_grad_norm, epochs, minibatch_size);
    if (nativeSizes) NNState.module._free(nativeSizes);
    return agent;
  },

  rl_ppo_free_agent__sig: 'vi',
  rl_ppo_free_agent__deps: ['$NNState'],
  rl_ppo_free_agent: function (agent) {
    NNState.setCallback('ppo:' + agent, 'vfffiiiii', 0, 0,
      NNState.module._rl_ppo_set_update_callback, agent);
    NNState.module._rl_ppo_free_agent(agent);
  },

  rl_ppo_set_training__sig: 'vii',
  rl_ppo_set_training__deps: ['$NNState'],
  rl_ppo_set_training: function (agent, training) { NNState.module._rl_ppo_set_training(agent, training); },

  rl_ppo_get_training__sig: 'ii',
  rl_ppo_get_training__deps: ['$NNState'],
  rl_ppo_get_training: function (agent) { return NNState.module._rl_ppo_get_training(agent); },

  rl_ppo_set_learning_rate__sig: 'vif',
  rl_ppo_set_learning_rate__deps: ['$NNState'],
  rl_ppo_set_learning_rate: function (agent, lr) { NNState.module._rl_ppo_set_learning_rate(agent, lr); },

  rl_ppo_get_learning_rate__sig: 'fi',
  rl_ppo_get_learning_rate__deps: ['$NNState'],
  rl_ppo_get_learning_rate: function (agent) { return NNState.module._rl_ppo_get_learning_rate(agent); },

  rl_ppo_get_state_dim__sig: 'ii',
  rl_ppo_get_state_dim__deps: ['$NNState'],
  rl_ppo_get_state_dim: function (agent) { return NNState.module._rl_ppo_get_state_dim(agent); },

  rl_ppo_get_action_dim__sig: 'ii',
  rl_ppo_get_action_dim__deps: ['$NNState'],
  rl_ppo_get_action_dim: function (agent) { return NNState.module._rl_ppo_get_action_dim(agent); },

  rl_ppo_set_update_callback__sig: 'viii',
  rl_ppo_set_update_callback__deps: ['$NNState'],
  rl_ppo_set_update_callback: function (agent, callback, user_data) {
    NNState.setCallback('ppo:' + agent, 'vfffiiiii', callback, user_data,
      NNState.module._rl_ppo_set_update_callback, agent);
  },

  rl_ppo_collect_step__sig: 'viiiiii',
  rl_ppo_collect_step__deps: ['$NNState'],
  rl_ppo_collect_step: function (agent, states, batch, actions, log_probs, values) {
    var stateCount = batch * NNState.module._rl_ppo_get_state_dim(agent);
    var actionCount = batch * NNState.module._rl_ppo_get_action_dim(agent);
    var nativeStates = NNState.module._malloc(stateCount * 4);
    var nativeActions = NNState.module._malloc(actionCount * 4);
    var nativeLogProbs = NNState.module._malloc(batch * 4), nativeValues = NNState.module._malloc(batch * 4);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(states >> 2, (states >> 2) + stateCount), nativeStates >> 2);
    NNState.module._rl_ppo_collect_step(agent, nativeStates, batch, nativeActions, nativeLogProbs, nativeValues);
    Module.HEAPF32.set(NNState.module.HEAPF32.subarray(nativeActions >> 2, (nativeActions >> 2) + actionCount), actions >> 2);
    Module.HEAPF32.set(NNState.module.HEAPF32.subarray(nativeLogProbs >> 2, (nativeLogProbs >> 2) + batch), log_probs >> 2);
    Module.HEAPF32.set(NNState.module.HEAPF32.subarray(nativeValues >> 2, (nativeValues >> 2) + batch), values >> 2);
    NNState.module._free(nativeStates); NNState.module._free(nativeActions);
    NNState.module._free(nativeLogProbs); NNState.module._free(nativeValues);
  },

  rl_ppo_store_transition__sig: 'viiiiiiii',
  rl_ppo_store_transition__deps: ['$NNState'],
  rl_ppo_store_transition: function (agent, states, batch, actions, log_probs, rewards, terminals, values) {
    var stateCount = batch * NNState.module._rl_ppo_get_state_dim(agent);
    var actionCount = batch * NNState.module._rl_ppo_get_action_dim(agent);
    var statePtr = NNState.module._malloc(stateCount * 4), actionPtr = NNState.module._malloc(actionCount * 4);
    var logPtr = NNState.module._malloc(batch * 4), rewardPtr = NNState.module._malloc(batch * 4);
    var terminalPtr = NNState.module._malloc(batch * 4), valuePtr = NNState.module._malloc(batch * 4);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(states >> 2, (states >> 2) + stateCount), statePtr >> 2);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(actions >> 2, (actions >> 2) + actionCount), actionPtr >> 2);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(log_probs >> 2, (log_probs >> 2) + batch), logPtr >> 2);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(rewards >> 2, (rewards >> 2) + batch), rewardPtr >> 2);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(terminals >> 2, (terminals >> 2) + batch), terminalPtr >> 2);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(values >> 2, (values >> 2) + batch), valuePtr >> 2);
    NNState.module._rl_ppo_store_transition(agent, statePtr, batch, actionPtr, logPtr, rewardPtr, terminalPtr, valuePtr);
    NNState.module._free(statePtr); NNState.module._free(actionPtr); NNState.module._free(logPtr);
    NNState.module._free(rewardPtr); NNState.module._free(terminalPtr); NNState.module._free(valuePtr);
  },

  rl_ppo_train__sig: 'viiii',
  rl_ppo_train__deps: ['$NNState'],
  rl_ppo_train: function (agent, next_values, batch, next_terminals) {
    var valuePtr = NNState.module._malloc(batch * 4), terminalPtr = NNState.module._malloc(batch * 4);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(next_values >> 2, (next_values >> 2) + batch), valuePtr >> 2);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(next_terminals >> 2, (next_terminals >> 2) + batch), terminalPtr >> 2);
    NNState.module._rl_ppo_train(agent, valuePtr, batch, terminalPtr);
    NNState.module._free(valuePtr); NNState.module._free(terminalPtr);
  },

  nn_is_ready__sig: 'i',
  nn_is_ready__deps: ['$NNState'],
  nn_is_ready: function () {
    return NNState.ready ? 1 : 0;
  },

  nn_init_module__sig: 'v',
  nn_init_module__deps: ['$NNState'],
  nn_init_module: function () {
    if (NNState.loading || NNState.ready) return;
    NNState.loading = true;
    var base = (typeof Module !== 'undefined' && Module.streamingAssetsUrl)
      ? Module.streamingAssetsUrl + '/NNW/'
      : 'StreamingAssets/NNW/';

    var script = document.createElement('script');
    script.src = base + 'nn.js';
    script.onload = function () {
      createNNModule({
        locateFile: function (f) { return base + f; }
      }).then(function (mod) {
        NNState.module = mod;
        NNState.ready  = true;
        console.log('[NNW] ready at ' + base);
      }).catch(function (e) {
        console.error('[NNW] createNNModule failed:', e);
      });
    };
    script.onerror = function () {
      console.error('[NNW] Failed to load: ' + script.src);
    };
    document.head.appendChild(script);
  },

  // NN
  nn_create_model__sig: 'ii',
  nn_create_model__deps: ['$NNState'],
  nn_create_model: function (input_dim) {
    return NNState.module._nn_create_model(input_dim);
  },

  nn_create_model_with_shape__sig: 'iii',
  nn_create_model_with_shape__deps: ['$NNState'],
  nn_create_model_with_shape: function (shape, rank) {
    return NNState.module._nn_create_model_with_shape(shape, rank);
  },

  nn_add_conv2d__sig: 'viiiiiiiii',
  nn_add_conv2d__deps: ['$NNState'],
  nn_add_conv2d: function (model, filters, kernel_height, kernel_width, stride_height,
                           stride_width, padding_height, padding_width, act) {
    NNState.module._nn_add_conv2d(model, filters, kernel_height, kernel_width, stride_height,
                                  stride_width, padding_height, padding_width, act);
  },

  nn_add_max_pool2d__sig: 'viiiii',
  nn_add_max_pool2d__deps: ['$NNState'],
  nn_add_max_pool2d: function (model, kernel_height, kernel_width, stride_height, stride_width) {
    NNState.module._nn_add_max_pool2d(model, kernel_height, kernel_width, stride_height,
                                      stride_width);
  },

  nn_add_flatten__sig: 'vi',
  nn_add_flatten__deps: ['$NNState'],
  nn_add_flatten: function (model) {
    NNState.module._nn_add_flatten(model);
  },

  nn_add_layer_norm__sig: 'vif',
  nn_add_layer_norm__deps: ['$NNState'],
  nn_add_layer_norm: function (model, epsilon) {
    NNState.module._nn_add_layer_norm(model, epsilon);
  },

  nn_add_dropout__sig: 'vif',
  nn_add_dropout__deps: ['$NNState'],
  nn_add_dropout: function (model, rate) {
    NNState.module._nn_add_dropout(model, rate);
  },

  nn_trainer_set_lr_schedule__sig: 'viif',
  nn_trainer_set_lr_schedule__deps: ['$NNState'],
  nn_trainer_set_lr_schedule: function (trainer, schedule, min_lr) {
    NNState.module._nn_trainer_set_lr_schedule(trainer, schedule, min_lr);
  },

  nn_free_model__sig: 'vi',
  nn_free_model__deps: ['$NNState'],
  nn_free_model: function (model) {
    NNState.module._nn_free_model(model);
  },

  nn_add_dense__sig: 'viii',
  nn_add_dense__deps: ['$NNState'],
  nn_add_dense: function (model, units, act) {
    NNState.module._nn_add_dense(model, units, act);
  },

  nn_get_input_dim__sig: 'ii',
  nn_get_input_dim__deps: ['$NNState'],
  nn_get_input_dim: function (model) {
    return NNState.module._nn_get_input_dim(model);
  },

  nn_get_input_shape__sig: 'iiii',
  nn_get_input_shape__deps: ['$NNState'],
  nn_get_input_shape: function (model, out_dims, capacity) {
    return NNState.module._nn_get_input_shape(model, out_dims, capacity);
  },

  // GPU acceleration is native-only; the WebAssembly build reports it as unavailable.
  nn_gpu_init__sig: 'i',
  nn_gpu_init__deps: ['$NNState'],
  nn_gpu_init: function () {
    return NNState.module._nn_gpu_init();
  },

  nn_gpu_set_blocking__sig: 'vi',
  nn_gpu_set_blocking__deps: ['$NNState'],
  nn_gpu_set_blocking: function (allowed) {
    NNState.module._nn_gpu_set_blocking(allowed);
  },

  nn_materialize__sig: 'vi',
  nn_materialize__deps: ['$NNState'],
  nn_materialize: function (model) {
    NNState.module._nn_materialize(model);
  },

  nn_gpu_available__sig: 'i',
  nn_gpu_available__deps: ['$NNState'],
  nn_gpu_available: function () {
    return NNState.module._nn_gpu_available();
  },

  nn_gpu_enabled__sig: 'i',
  nn_gpu_enabled__deps: ['$NNState'],
  nn_gpu_enabled: function () {
    return NNState.module._nn_gpu_enabled();
  },

  nn_gpu_set_enabled__sig: 'vi',
  nn_gpu_set_enabled__deps: ['$NNState'],
  nn_gpu_set_enabled: function (enabled) {
    NNState.module._nn_gpu_set_enabled(enabled);
  },

  nn_gpu_device_name__sig: 'i',
  nn_gpu_device_name__deps: ['$NNState'],
  nn_gpu_device_name: function () {
    return NNState.module._nn_gpu_device_name();
  },

  nn_get_output_dim__sig: 'ii',
  nn_get_output_dim__deps: ['$NNState'],
  nn_get_output_dim: function (model) {
    return NNState.module._nn_get_output_dim(model);
  },

  nn_get_layer_count__sig: 'ii',
  nn_get_layer_count__deps: ['$NNState'],
  nn_get_layer_count: function (model) { return NNState.module._nn_get_layer_count(model); },

  nn_get_layer_parameter_count__sig: 'iii',
  nn_get_layer_parameter_count__deps: ['$NNState'],
  nn_get_layer_parameter_count: function (model, layer) { return NNState.module._nn_get_layer_parameter_count(model, layer); },

  nn_get_layer_tensor_count__sig: 'iii',
  nn_get_layer_tensor_count__deps: ['$NNState'],
  nn_get_layer_tensor_count: function (model, layer) { return NNState.module._nn_get_layer_tensor_count(model, layer); },

  nn_get_layer_name__sig: 'iiiii',
  nn_get_layer_name__deps: ['$NNState'],
  nn_get_layer_name: function (model, layer, output, capacity) {
    var nativeOut = capacity ? NNState.module._malloc(capacity) : 0;
    var required = NNState.module._nn_get_layer_name(model, layer, nativeOut, capacity);
    if (nativeOut) { Module.HEAPU8.set(NNState.module.HEAPU8.subarray(nativeOut, nativeOut + capacity), output); NNState.module._free(nativeOut); }
    return required;
  },

  nn_get_layer_description__sig: 'iiiii',
  nn_get_layer_description__deps: ['$NNState'],
  nn_get_layer_description: function (model, layer, output, capacity) {
    var nativeOut = capacity ? NNState.module._malloc(capacity) : 0;
    var required = NNState.module._nn_get_layer_description(model, layer, nativeOut, capacity);
    if (nativeOut) { Module.HEAPU8.set(NNState.module.HEAPU8.subarray(nativeOut, nativeOut + capacity), output); NNState.module._free(nativeOut); }
    return required;
  },

  nn_get_layer_parameter_name__sig: 'iiiiii',
  nn_get_layer_parameter_name__deps: ['$NNState'],
  nn_get_layer_parameter_name: function (model, layer, parameter, output, capacity) {
    var nativeOut = capacity ? NNState.module._malloc(capacity) : 0;
    var required = NNState.module._nn_get_layer_parameter_name(model, layer, parameter, nativeOut, capacity);
    if (nativeOut) { Module.HEAPU8.set(NNState.module.HEAPU8.subarray(nativeOut, nativeOut + capacity), output); NNState.module._free(nativeOut); }
    return required;
  },

  nn_get_layer_gradient_name__sig: 'iiiiii',
  nn_get_layer_gradient_name__deps: ['$NNState'],
  nn_get_layer_gradient_name: function (model, layer, gradient, output, capacity) {
    var nativeOut = capacity ? NNState.module._malloc(capacity) : 0;
    var required = NNState.module._nn_get_layer_gradient_name(model, layer, gradient, nativeOut, capacity);
    if (nativeOut) { Module.HEAPU8.set(NNState.module.HEAPU8.subarray(nativeOut, nativeOut + capacity), output); NNState.module._free(nativeOut); }
    return required;
  },

  nn_get_layer_parameter_data__sig: 'iiiiiiii',
  nn_get_layer_parameter_data__deps: ['$NNState'],
  nn_get_layer_parameter_data: function (model, layer, parameter, count, shape, capacity, rank) {
    return NNState.copyTensorResult('_nn_get_layer_parameter_data', [model, layer, parameter], count, shape, capacity, rank);
  },

  nn_get_layer_gradient_data__sig: 'iiiiiiii',
  nn_get_layer_gradient_data__deps: ['$NNState'],
  nn_get_layer_gradient_data: function (model, layer, parameter, count, shape, capacity, rank) {
    return NNState.copyTensorResult('_nn_get_layer_gradient_data', [model, layer, parameter], count, shape, capacity, rank);
  },

  nn_get_layer_input_data__sig: 'iiiiiii',
  nn_get_layer_input_data__deps: ['$NNState'],
  nn_get_layer_input_data: function (model, layer, count, shape, capacity, rank) {
    return NNState.copyTensorResult('_nn_get_layer_input_data', [model, layer], count, shape, capacity, rank);
  },

  nn_get_layer_output_data__sig: 'iiiiiii',
  nn_get_layer_output_data__deps: ['$NNState'],
  nn_get_layer_output_data: function (model, layer, count, shape, capacity, rank) {
    return NNState.copyTensorResult('_nn_get_layer_output_data', [model, layer], count, shape, capacity, rank);
  },

  nn_get_layer_parameter_stats__sig: 'iiiiiiii',
  nn_get_layer_parameter_stats__deps: ['$NNState'],
  nn_get_layer_parameter_stats: function (model, layer, parameter, min, max, mean, stddev) {
    return NNState.copyStatsResult('_nn_get_layer_parameter_stats', [model, layer, parameter], min, max, mean, stddev);
  },

  nn_get_layer_gradient_stats__sig: 'iiiiiiii',
  nn_get_layer_gradient_stats__deps: ['$NNState'],
  nn_get_layer_gradient_stats: function (model, layer, gradient, min, max, mean, stddev) {
    return NNState.copyStatsResult('_nn_get_layer_gradient_stats', [model, layer, gradient], min, max, mean, stddev);
  },

  nn_get_layer_input_stats__sig: 'iiiiiii',
  nn_get_layer_input_stats__deps: ['$NNState'],
  nn_get_layer_input_stats: function (model, layer, min, max, mean, stddev) {
    return NNState.copyStatsResult('_nn_get_layer_input_stats', [model, layer], min, max, mean, stddev);
  },

  nn_get_layer_output_stats__sig: 'iiiiiii',
  nn_get_layer_output_stats__deps: ['$NNState'],
  nn_get_layer_output_stats: function (model, layer, min, max, mean, stddev) {
    return NNState.copyStatsResult('_nn_get_layer_output_stats', [model, layer], min, max, mean, stddev);
  },

  nn_model_get_internal__sig: 'ii',
  nn_model_get_internal__deps: ['$NNState'],
  nn_model_get_internal: function (model) {
    return NNState.module._nn_model_get_internal(model);
  },

  nn_get_parameter_count__sig: 'ii',
  nn_get_parameter_count__deps: ['$NNState'],
  nn_get_parameter_count: function (model) {
    return NNState.module._nn_get_parameter_count(model);
  },

  nn_export_parameters__sig: 'iiii',
  nn_export_parameters__deps: ['$NNState'],
  nn_export_parameters: function (model, out, count) {
    var nativeOut = NNState.module._malloc(count * 4);
    var ok = NNState.module._nn_export_parameters(model, nativeOut, count);
    if (ok) {
      var src = NNState.module.HEAPF32.subarray(nativeOut >> 2, (nativeOut >> 2) + count);
      Module.HEAPF32.set(src, out >> 2);
    }
    NNState.module._free(nativeOut);
    return ok;
  },

  nn_import_parameters__sig: 'iiii',
  nn_import_parameters__deps: ['$NNState'],
  nn_import_parameters: function (model, data, count) {
    var nativeData = NNState.module._malloc(count * 4);
    var src = Module.HEAPF32.subarray(data >> 2, (data >> 2) + count);
    NNState.module.HEAPF32.set(src, nativeData >> 2);
    var ok = NNState.module._nn_import_parameters(model, nativeData, count);
    NNState.module._free(nativeData);
    return ok;
  },

  nn_reset_parameters__sig: 'vi',
  nn_reset_parameters__deps: ['$NNState'],
  nn_reset_parameters: function (model) { NNState.module._nn_reset_parameters(model); },

  nn_save_model__sig: 'iii',
  nn_save_model__deps: ['$NNState'],
  nn_save_model: function (model, path) {
    var nativePath = NNState.copyPath(path);
    var saved = NNState.module._nn_save_model(model, nativePath);
    NNState.module._free(nativePath);
    return saved;
  },

  nn_load_model__sig: 'ii',
  nn_load_model__deps: ['$NNState'],
  nn_load_model: function (path) {
    var nativePath = NNState.copyPath(path);
    var model = NNState.module._nn_load_model(nativePath);
    NNState.module._free(nativePath);
    return model;
  },

  nn_trainer_set_callback__sig: 'viii',
  nn_trainer_set_callback__deps: ['$NNState'],
  nn_trainer_set_callback: function (trainer, callback, userData) {
    NNState.setCallback('trainer:' + trainer, 'vfiiii', callback, userData,
      NNState.module._nn_trainer_set_callback, trainer);
  },

  nn_create_trainer__sig: 'iiiii',
  nn_create_trainer__deps: ['$NNState'],
  nn_create_trainer: function (model, optimizer, loss, cfg) {
    var nativeCfg = NNState.module._malloc(16);
    var src = Module.HEAPU8.subarray(cfg, cfg + 16);
    NNState.module.HEAPU8.set(src, nativeCfg);
    var trainer = NNState.module._nn_create_trainer(model, optimizer, loss, nativeCfg);
    NNState.module._free(nativeCfg);
    return trainer;
  },

  nn_free_trainer__sig: 'vi',
  nn_free_trainer__deps: ['$NNState'],
  nn_free_trainer: function (trainer) {
    NNState.setCallback('trainer:' + trainer, 'vfiiii', 0, 0,
      NNState.module._nn_trainer_set_callback, trainer);
    NNState.module._nn_free_trainer(trainer);
  },

  nn_train_fit__sig: 'fiiiiii',
  nn_train_fit__deps: ['$NNState'],
  nn_train_fit: function (trainer, x, n_samples, x_dim, y, y_dim) {
    var xCount = n_samples * x_dim, yCount = n_samples * y_dim;
    var nativeX = NNState.module._malloc(xCount * 4), nativeY = NNState.module._malloc(yCount * 4);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(x >> 2, (x >> 2) + xCount), nativeX >> 2);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(y >> 2, (y >> 2) + yCount), nativeY >> 2);
    var loss = NNState.module._nn_train_fit(trainer, nativeX, n_samples, x_dim, nativeY, y_dim);
    NNState.module._free(nativeX); NNState.module._free(nativeY);
    return loss;
  },

  nn_predict__sig: 'viiiiii',
  nn_predict__deps: ['$NNState'],
  nn_predict: function (model, x, n_samples, x_dim, outBuf, y_dim) {
    var xCount = n_samples * x_dim, outCount = n_samples * y_dim;
    var nativeX = NNState.module._malloc(xCount * 4), nativeOut = NNState.module._malloc(outCount * 4);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(x >> 2, (x >> 2) + xCount), nativeX >> 2);
    NNState.module._nn_predict(model, nativeX, n_samples, x_dim, nativeOut, y_dim);
    Module.HEAPF32.set(NNState.module.HEAPF32.subarray(nativeOut >> 2, (nativeOut >> 2) + outCount), outBuf >> 2);
    NNState.module._free(nativeX); NNState.module._free(nativeOut);
  },

  // RL - QTable
  rl_create_qtable__sig: 'iii',
  rl_create_qtable__deps: ['$NNState'],
  rl_create_qtable: function (states, actions) {
    return NNState.module._rl_create_qtable(states, actions);
  },

  rl_free_qtable__sig: 'vi',
  rl_free_qtable__deps: ['$NNState'],
  rl_free_qtable: function (qtable) {
    NNState.module._rl_free_qtable(qtable);
  },

  rl_get_qtable__sig: 'fiii',
  rl_get_qtable__deps: ['$NNState'],
  rl_get_qtable: function (qtable, state, action) {
    return NNState.module._rl_get_qtable(qtable, state, action);
  },

  rl_set_qtable__sig: 'viiif',
  rl_set_qtable__deps: ['$NNState'],
  rl_set_qtable: function (qtable, state, action, value) {
    NNState.module._rl_set_qtable(qtable, state, action, value);
  },

  rl_get_qtable_states__sig: 'ii',
  rl_get_qtable_states__deps: ['$NNState'],
  rl_get_qtable_states: function (qtable) {
    return NNState.module._rl_get_qtable_states(qtable);
  },

  rl_get_qtable_actions__sig: 'ii',
  rl_get_qtable_actions__deps: ['$NNState'],
  rl_get_qtable_actions: function (qtable) {
    return NNState.module._rl_get_qtable_actions(qtable);
  },

  rl_qtable_save__sig: 'iii',
  rl_qtable_save__deps: ['$NNState'],
  rl_qtable_save: function (qtable, path) {
    var nativePath = NNState.copyPath(path);
    var ok = NNState.module._rl_qtable_save(qtable, nativePath);
    NNState.module._free(nativePath);
    return ok ? 1 : 0;
  },

  rl_qtable_load__sig: 'ii',
  rl_qtable_load__deps: ['$NNState'],
  rl_qtable_load: function (path) {
    var nativePath = NNState.copyPath(path);
    var table = NNState.module._rl_qtable_load(nativePath);
    NNState.module._free(nativePath);
    return table;
  },

  // RL - Agent
  rl_create_agent__sig: 'iiiff',
  rl_create_agent__deps: ['$NNState'],
  rl_create_agent: function (states, actions, lr, gamma) {
    NNState.module._rl_clear_last_error();
    var agent = NNState.module._rl_create_agent(states, actions, lr, gamma);
    return agent;
  },

  rl_free_agent__sig: 'vi',
  rl_free_agent__deps: ['$NNState'],
  rl_free_agent: function (agent) {
    NNState.module._rl_free_agent(agent);
  },

  rl_choose_agent_action__sig: 'iii',
  rl_choose_agent_action__deps: ['$NNState'],
  rl_choose_agent_action: function (agent, state) {
    return NNState.module._rl_choose_agent_action(agent, state);
  },

  rl_update_agent__sig: 'viiifii',
  rl_update_agent__deps: ['$NNState'],
  rl_update_agent: function (agent, state, action, reward, next_state, done) {
    NNState.module._rl_update_agent(agent, state, action, reward, next_state, done);
  },

  rl_get_agent_policy__sig: 'ii',
  rl_get_agent_policy__deps: ['$NNState'],
  rl_get_agent_policy: function (agent) {
    return NNState.module._rl_get_agent_policy(agent);
  },

  rl_set_agent_policy__sig: 'viif',
  rl_set_agent_policy__deps: ['$NNState'],
  rl_set_agent_policy: function (agent, policy_type, epsilon) {
    NNState.module._rl_set_agent_policy(agent, policy_type, epsilon);
  },

  rl_set_agent_epsilon_decay__sig: 'iidddii',
  rl_set_agent_epsilon_decay__deps: ['$NNState'],
  rl_set_agent_epsilon_decay: function (agent, start, minimum, rate, type, perStep) {
    return NNState.module._rl_set_agent_epsilon_decay(agent, start, minimum, rate, type, perStep);
  },

  rl_update_agent_epsilon_step__sig: 'vi',
  rl_update_agent_epsilon_step__deps: ['$NNState'],
  rl_update_agent_epsilon_step: function (agent) { NNState.module._rl_update_agent_epsilon_step(agent); },

  rl_update_agent_epsilon_episode__sig: 'vi',
  rl_update_agent_epsilon_episode__deps: ['$NNState'],
  rl_update_agent_epsilon_episode: function (agent) { NNState.module._rl_update_agent_epsilon_episode(agent); },

  rl_get_agent_epsilon__sig: 'di',
  rl_get_agent_epsilon__deps: ['$NNState'],
  rl_get_agent_epsilon: function (agent) { return NNState.module._rl_get_agent_epsilon(agent); },

  rl_reset_agent_epsilon__sig: 'vi',
  rl_reset_agent_epsilon__deps: ['$NNState'],
  rl_reset_agent_epsilon: function (agent) { NNState.module._rl_reset_agent_epsilon(agent); },

  rl_get_agent_epsilon_decay__sig: 'iii',
  rl_get_agent_epsilon_decay__deps: ['$NNState'],
  rl_get_agent_epsilon_decay: function (agent, config) {
    var nativeConfig = NNState.module._malloc(32);
    var ok = NNState.module._rl_get_agent_epsilon_decay(agent, nativeConfig);
    if (ok) {
      var values = new Float64Array(NNState.module.HEAPU8.buffer, nativeConfig, 3);
      var fields = new Int32Array(NNState.module.HEAPU8.buffer, nativeConfig + 24, 2);
      var output = new DataView(Module.HEAPU8.buffer);
      output.setFloat64(config, values[0], true);
      output.setFloat64(config + 8, values[1], true);
      output.setFloat64(config + 16, values[2], true);
      output.setInt32(config + 24, fields[0], true);
      output.setInt32(config + 28, fields[1], true);
    }
    NNState.module._free(nativeConfig);
    return ok;
  },

  rl_get_agent_learning_rate__sig: 'fi',
  rl_get_agent_learning_rate__deps: ['$NNState'],
  rl_get_agent_learning_rate: function (agent) {
    return NNState.module._rl_get_agent_learning_rate(agent);
  },

  rl_set_agent_learning_rate__sig: 'vif',
  rl_set_agent_learning_rate__deps: ['$NNState'],
  rl_set_agent_learning_rate: function (agent, lr) {
    NNState.module._rl_set_agent_learning_rate(agent, lr);
  },

  rl_get_agent_discount_factor__sig: 'fi',
  rl_get_agent_discount_factor__deps: ['$NNState'],
  rl_get_agent_discount_factor: function (agent) {
    return NNState.module._rl_get_agent_discount_factor(agent);
  },

  rl_get_agent_states__sig: 'ii',
  rl_get_agent_states__deps: ['$NNState'],
  rl_get_agent_states: function (agent) { return NNState.module._rl_get_agent_states(agent); },

  rl_get_agent_actions__sig: 'ii',
  rl_get_agent_actions__deps: ['$NNState'],
  rl_get_agent_actions: function (agent) { return NNState.module._rl_get_agent_actions(agent); },

  rl_clear_agent_qtable__sig: 'vi',
  rl_clear_agent_qtable__deps: ['$NNState'],
  rl_clear_agent_qtable: function (agent) { NNState.module._rl_clear_agent_qtable(agent); },

  rl_set_agent_discount_factor__sig: 'vif',
  rl_set_agent_discount_factor__deps: ['$NNState'],
  rl_set_agent_discount_factor: function (agent, gamma) {
    NNState.module._rl_set_agent_discount_factor(agent, gamma);
  },

  rl_get_agent_qtable__sig: 'ii',
  rl_get_agent_qtable__deps: ['$NNState'],
  rl_get_agent_qtable: function (agent) {
    var nativeTable = NNState.module._rl_get_agent_qtable(agent);
    if (!nativeTable) return 0;
    var states = NNState.module._rl_get_qtable_states(nativeTable);
    var actions = NNState.module._rl_get_qtable_actions(nativeTable);
    var copy = NNState.module._rl_create_qtable(states, actions);
    for (var state = 0; state < states; ++state)
      for (var action = 0; action < actions; ++action)
        NNState.module._rl_set_qtable(copy, state, action, NNState.module._rl_get_qtable(nativeTable, state, action));
    NNState.module._rl_free_qtable(nativeTable);
    return copy;
  },

  rl_set_agent_reward_clip__sig: 'viiff',
  rl_set_agent_reward_clip__deps: ['$NNState'],
  rl_set_agent_reward_clip: function (agent, enabled, min_val, max_val) {
    NNState.module._rl_set_agent_reward_clip(agent, enabled, min_val, max_val);
  },

  rl_set_agent_reward_normalization__sig: 'viif',
  rl_set_agent_reward_normalization__deps: ['$NNState'],
  rl_set_agent_reward_normalization: function (agent, enabled, scale) {
    NNState.module._rl_set_agent_reward_normalization(agent, enabled, scale);
  },

  rl_get_agent_average_reward__sig: 'di',
  rl_get_agent_average_reward__deps: ['$NNState'],
  rl_get_agent_average_reward: function (agent) {
    return NNState.module._rl_get_agent_average_reward(agent);
  },

  rl_get_agent_last_reward__sig: 'di',
  rl_get_agent_last_reward__deps: ['$NNState'],
  rl_get_agent_last_reward: function (agent) {
    return NNState.module._rl_get_agent_last_reward(agent);
  },

  rl_get_agent_episode_count__sig: 'ii',
  rl_get_agent_episode_count__deps: ['$NNState'],
  rl_get_agent_episode_count: function (agent) {
    return NNState.module._rl_get_agent_episode_count(agent);
  },

  rl_get_agent_last_episode_length__sig: 'ii',
  rl_get_agent_last_episode_length__deps: ['$NNState'],
  rl_get_agent_last_episode_length: function (agent) {
    return NNState.module._rl_get_agent_last_episode_length(agent);
  },

  rl_get_agent_average_episode_length__sig: 'di',
  rl_get_agent_average_episode_length__deps: ['$NNState'],
  rl_get_agent_average_episode_length: function (agent) {
    return NNState.module._rl_get_agent_average_episode_length(agent);
  },

  rl_set_agent_training__sig: 'vii',
  rl_set_agent_training__deps: ['$NNState'],
  rl_set_agent_training: function (agent, training) { NNState.module._rl_set_agent_training(agent, training); },

  rl_get_agent_training__sig: 'ii',
  rl_get_agent_training__deps: ['$NNState'],
  rl_get_agent_training: function (agent) { return NNState.module._rl_get_agent_training(agent); },

  rl_export_agent_qtable__sig: 'iiii',
  rl_export_agent_qtable__deps: ['$NNState'],
  rl_export_agent_qtable: function (agent, out, count) {
    var nativeOut = NNState.module._malloc(count * 4);
    var ok = NNState.module._rl_export_agent_qtable(agent, nativeOut, count);
    if (ok) Module.HEAPF32.set(NNState.module.HEAPF32.subarray(nativeOut >> 2, (nativeOut >> 2) + count), out >> 2);
    NNState.module._free(nativeOut);
    return ok ? 1 : 0;
  },

  rl_import_agent_qtable__sig: 'iiii',
  rl_import_agent_qtable__deps: ['$NNState'],
  rl_import_agent_qtable: function (agent, data, count) {
    var nativeData = NNState.module._malloc(count * 4);
    NNState.module.HEAPF32.set(Module.HEAPF32.subarray(data >> 2, (data >> 2) + count), nativeData >> 2);
    var ok = NNState.module._rl_import_agent_qtable(agent, nativeData, count);
    NNState.module._free(nativeData);
    return ok ? 1 : 0;
  },

  rl_notify_agent_episode_end__sig: 'vi',
  rl_notify_agent_episode_end__deps: ['$NNState'],
  rl_notify_agent_episode_end: function (agent) { NNState.module._rl_notify_agent_episode_end(agent); },

  rl_save_agent__sig: 'iii',
  rl_save_agent__deps: ['$NNState'],
  rl_save_agent: function (agent, path) {
    var nativePath = NNState.copyPath(path);
    var ok = NNState.module._rl_save_agent(agent, nativePath);
    NNState.module._free(nativePath);
    return ok ? 1 : 0;
  },

  rl_load_agent__sig: 'ii',
  rl_load_agent__deps: ['$NNState'],
  rl_load_agent: function (path) {
    var nativePath = NNState.copyPath(path);
    var agent = NNState.module._rl_load_agent(nativePath);
    NNState.module._free(nativePath);
    return agent;
  },

});
