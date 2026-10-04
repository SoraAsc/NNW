# API Python

O pacote `nnw` usa NumPy para dados numéricos e chama a mesma biblioteca nativa
que a API C. A API fluente e a API explícita constroem o mesmo tipo de modelo.

## Instalação

Compile a biblioteca nativa em um diretório que o loader Python reconhece e
instale o pacote:

```sh
cmake -S . -B build-python -DBUILD_EXAMPLES=OFF
cmake --build build-python --config Release
python -m pip install -e bindings/python
```

O loader procura `nn.so` ou `nn.dll` dentro do pacote e nos diretórios
`build-python`, `build` e `build-test` da raiz do repositório.

## Construção, treino e inferência

A API fluente é adequada para redes sequenciais:

```python
import nnw

model = (
    nnw.sequential(2)
    .dense(4, "tanh")
    .dense(1, "sigmoid")
    .compile(
        optimizer=nnw.AdamW(learning_rate=0.03),
        loss=nnw.BinaryCrossEntropy(),
        epochs=500,
        batch_size=4,
    )
)
```

Também é possível declarar camadas explicitamente:

```python
model = nnw.Sequential(
    layers=[
        nnw.layers.Dense(4, activation=nnw.Activation.TANH),
        nnw.layers.Dense(1, activation=nnw.Activation.SIGMOID),
    ],
    input_shape=(2,),
)
```

Dados aceitam objetos compatíveis com NumPy. Treino normalmente usa formato
`(amostras, features)` para entradas e `(amostras, saídas)` para alvos; entrada
1-D é tratada como uma amostra. As perdas disponíveis são `nnw.MSE()` e
`nnw.BinaryCrossEntropy()`; os otimizadores são `nnw.SGD` e `nnw.AdamW`.

```python
history = model.fit(inputs, targets)
predictions = model.predict(inputs)
print(history.losses)
```

Use `model.close()` ou um context manager para liberar os handles:

```python
with nnw.sequential(2).dense(1, "sigmoid").compile() as model:
    predictions = model.predict([[0, 1]])
```

## Callback e inspeção

`fit` aceita callback após cada atualização do treino. Os valores do estado são
cópias NumPy somente para leitura:

```python
def report(update: nnw.TrainingUpdate) -> None:
    layer = update.state.layers[0]
    weight = layer.parameters[0]
    print(update.epoch, update.step, update.loss, weight.stats.mean)

model.fit(inputs, targets, callback=report)
```

`update.state` contém camadas, parâmetros, nomes, formas, gradientes e
estatísticas. Entradas/saídas e alguns gradientes ou dados estatísticos podem não
estar disponíveis antes de uma inferência ou atualização; nesses casos os campos
correspondentes são `None`.

`export_parameters()` e `import_parameters()` copiam pesos entre modelos com a
mesma arquitetura. Para persistir arquitetura e parâmetros, use
`model.save(path)` e `nnw.Sequential.load(path)`.

## Q-learning tabular

```python
with nnw.QLearningAgent(16, 4, learning_rate=0.1) as agent:
    agent.set_epsilon_decay(
        1.0, 0.02, 0.0002, nnw.EpsilonDecay.EXPONENTIAL,
        per_step=False,
    )
    action = agent.choose_action(state=0)
    agent.update(0, action, reward=1.0, next_state=1, done=True)
    print(agent.telemetry.average_reward)
```

`agent.telemetry` é um snapshot imutável que inclui contagem de episódios,
última e média de recompensa e duração dos episódios. Use
`notify_episode_end()` se o ambiente encerrar sem uma transição marcada como
terminal. O agente permite configurar política, epsilon, tratamento de
recompensas, modo de avaliação, reset e persistência. `QTable` pode ser usada
independentemente. Os checkpoints do agente guardam a Q-table e a configuração;
a telemetria histórica reinicia após carregar.

## PPO

PPO usa modelos actor e critic compilados. Em cada passo, colete ações e valores,
interaja com o ambiente, armazene a transição e treine quando completar o rollout.
Os arrays têm uma linha por ambiente. O callback recebe losses, entropia,
época/passo e snapshots copiados dos modelos:

```python
with nnw.PPOAgent(
    actor, critic,
    action_space=nnw.ActionSpace.DISCRETE,
    num_envs=1,
    rollout_steps=128,
    minibatch_size=32,
) as agent:
    agent.set_update_callback(lambda update: print(update.policy_loss))
    actions, log_probs, values = agent.collect_step(states)
    # Interaja com o ambiente e chame store_transition(...) para cada passo.
    # Depois do rollout, chame train(next_values, next_terminals).
```

Use `agent.set_update_callback(None)` para remover o callback. Exceções do
callback são reapresentadas após `train`; elas não atravessam diretamente a
fronteira C.

## Erros, exemplos e validação

Erros nativos são convertidos para `nnw.NNError`; argumentos inválidos também
podem gerar `ValueError`, `TypeError` ou `IndexError`. Use os gerenciadores
de contexto ou `close()` para liberar agentes, tabelas e modelos.

Exemplos estão em `bindings/python`. Para executá-los a partir da raiz:

```sh
PYTHONPATH=bindings/python python3 bindings/python/and_example.py
PYTHONPATH=bindings/python python3 bindings/python/xor_example.py
PYTHONPATH=bindings/python python3 bindings/python/q_learning_example.py
PYTHONPATH=bindings/python python3 bindings/python/ppo_example.py
```

A suíte Python pode ser iniciada com `just python-test`.
