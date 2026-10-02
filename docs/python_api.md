# Python API

The Python binding uses NumPy arrays and exposes two ways to build the same
model. Both forms use the native NNW implementation.

## Minimal API

Use the fluent API when learning the library or when the model is simple:

```python
import nnw

model = (
    nnw.sequential(2)
    .dense(4, "tanh")
    .dense(1, "sigmoid")
    .compile(
        optimizer=nnw.AdamW(learning_rate=0.03),
        loss=nnw.BinaryCrossEntropy(),
        epochs=1000,
        batch_size=4,
    )
)
```

Activations can be strings (`"linear"`, `"relu"`, `"sigmoid"`, `"tanh"`,
`"softmax"`) or `nnw.Activation` values.

## Detailed API

The explicit form is useful when the architecture is assembled from reusable
objects or when the model is inspected during training:

```python
model = nnw.Sequential(
    layers=[
        nnw.layers.Dense(4, activation=nnw.Activation.TANH),
        nnw.layers.Dense(1, activation=nnw.Activation.SIGMOID),
    ],
    input_shape=(2,),
)
```

`nnw.Sequential` and `nnw.Model` refer to the same model type. Use
`model.close()` or a `with` block to release the native handles promptly.

## Training and prediction

Inputs and targets are NumPy-compatible arrays. A one-dimensional input is
treated as one sample; training data should normally be shaped as
`(samples, features)` and `(samples, outputs)`.

```python
history = model.fit(inputs, targets)
predictions = model.predict(inputs)
print(history.losses)
```

Supported optimizers are `nnw.SGD` and `nnw.AdamW`. Supported losses are
`nnw.MSE` and `nnw.BinaryCrossEntropy`.

## Training updates and inspection

Pass a callback to `fit` to receive a typed `nnw.TrainingUpdate` after each
native training update:

```python
def report(update: nnw.TrainingUpdate) -> None:
    layer = update.state.layers[0]
    weight = layer.parameters[0]
    print(update.epoch, update.step, update.loss, weight.stats.mean)

model.fit(inputs, targets, callback=report)
```

`update.state` is a `nnw.ModelState`. It contains `LayerState` objects, which
contain `ParameterState` objects with parameter data, gradients, shapes, names,
and statistics. Input/output snapshots and their statistics are also available
when the native model has produced them. Inspector arrays are read-only copies;
changing them cannot mutate the model.

## Saving and restoring parameters

Parameters can also be copied independently when the receiving model already
has the same architecture:

```python
parameters = model.export_parameters()
model.import_parameters(parameters)
```

The receiving model must have the same layers and parameter order. This is
intended for checkpoints and transfer between compatible models; a future
checkpoint format can add architecture metadata.

For a complete model checkpoint, including the Dense architecture and
activations, use:

```python
model.save("xor.nnw")
restored = nnw.Sequential.load("xor.nnw")
predictions = restored.predict(inputs)
restored.close()
```

## Reinforcement learning

Python exposes the native tabular Q-learning agent and PPO agent. Q-learning
telemetry is available as an immutable snapshot through `agent.telemetry`;
epsilon decay can be configured per step or episode.

```python
with nnw.QLearningAgent(16, 4, learning_rate=0.1) as agent:
    agent.set_epsilon_decay(1.0, 0.02, 0.0002, nnw.EpsilonDecay.EXPONENTIAL)
    action = agent.choose_action(state=0)
    agent.update(0, action, reward=1.0, next_state=1, done=True)
    print(agent.telemetry.average_reward)
```

PPO accepts actor and critic models. Call `collect_step`, interact with the
environment, store the transitions, then call `train` after collecting the
configured rollout. The update callback receives policy/value losses, entropy,
epoch and step, plus copied actor and critic inspection snapshots.

```python
with nnw.PPOAgent(actor, critic, action_space=nnw.ActionSpace.DISCRETE,
                  num_envs=1, rollout_steps=128, minibatch_size=32) as agent:
    agent.set_update_callback(lambda update: print(update.policy_loss))
    actions, log_probs, values = agent.collect_step(states)
```

## Tests and examples

From the repository root:

```sh
just python-test
PYTHONPATH=bindings/python python3 bindings/python/and_example.py
PYTHONPATH=bindings/python python3 bindings/python/xor_example.py
PYTHONPATH=bindings/python python3 bindings/python/q_learning_example.py
PYTHONPATH=bindings/python python3 bindings/python/ppo_example.py
```

The Q-learning example reports episode telemetry and evaluates the learned
policy with training disabled. The PPO example collects discrete-action
rollouts and reports per-minibatch metrics plus actor/critic inspection
snapshots from its update callback.

The AND example demonstrates the minimal API. The XOR example demonstrates
the detailed API, callbacks, inspection, and parameter restoration.
