"""Exchange trained checkpoints between Python, Node, C#, Unity and C/C++."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings" / "python"))


def run(command, environment):
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main(build_dir):
    build_dir = build_dir.resolve()
    library_name = "nn.dll" if sys.platform == "win32" else "nn.so"
    library = next(build_dir.rglob(library_name))
    executable = next(build_dir.rglob("nn_checkpoint_exchange.exe" if sys.platform == "win32" else "nn_checkpoint_exchange"))
    environment = os.environ.copy()
    environment["NNW_LIBRARY_PATH"] = str(library)
    environment["LD_LIBRARY_PATH"] = str(library.parent) + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
    os.environ["NNW_LIBRARY_PATH"] = str(library)

    import numpy as np
    import nnw

    inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    targets = np.array([[0], [1], [1], [0]], dtype=np.float32)

    with TemporaryDirectory(prefix="nnw-exchange-") as directory:
        source = Path(directory) / "python"
        source.mkdir()
        with nnw.sequential(2).dense(3, "tanh").dense(1, "sigmoid").compile(
            optimizer=nnw.AdamW(0.03), epochs=3, batch_size=4
        ) as model:
            model.fit(inputs, targets)
            model.save(source / "model.nnw")
            np.savetxt(source / "model-predictions.txt", model.predict(inputs).reshape(-1))

        with nnw.Sequential(input_shape=(1, 6, 6)) as cnn:
            cnn.conv2d(2, 3, "relu").max_pool2d(2).flatten().dense(1, "sigmoid")
            cnn.compile(epochs=1, batch_size=2)
            pixels = np.ones((2, 36), dtype=np.float32)
            cnn.fit(pixels, [[0], [1]])
            cnn.save(source / "cnn.nnw")
            np.savetxt(source / "cnn-predictions.txt", cnn.predict(pixels).reshape(-1))

        with nnw.sequential(2).dense(1) as actor, nnw.sequential(2).dense(1) as critic:
            with nnw.PPOAgent(actor, critic, action_space=nnw.ActionSpace.CONTINUOUS,
                              num_envs=1, rollout_steps=2, minibatch_size=2, epochs=1) as agent:
                states = [[0.1, 0.2]]
                for _ in range(2):
                    actions, log_probs, values = agent.collect_step(states)
                    agent.store_transition(states, actions, log_probs, [1], [0], values)
                agent.train([0], [0])
                agent.training = False
                expected_actions = agent.collect_step(states)[0].copy()
            for name, network in (("actor", actor), ("critic", critic)):
                network.save(source / f"{name}.nnw")
                np.savetxt(source / f"{name}-predictions.txt", network.predict(inputs).reshape(-1))

        with nnw.QLearningAgent(3, 2, learning_rate=0.5) as agent:
            agent.set_epsilon_decay(0.8, 0.1, 0.1, nnw.EpsilonDecay.LINEAR)
            agent.update(0, 1, 2, 1, True)
            agent.save(source / "agent.nnw")
        with nnw.QTable(3, 2) as table:
            table.set(1, 1, 3.5)
            table.save(source / "table.nnw")

        stages = [
            ("node", ["node", "tests/bindings/checkpoint-exchange.mjs"]),
            ("csharp", ["dotnet", "run", "--project", "tests/bindings/csharp/Bindings.csproj", "--no-restore", "--"]),
            ("unity", ["dotnet", "run", "--project", "tests/bindings/unity/UnityBindings.csproj", "--no-restore", "--"]),
            ("cpp", [str(executable)]),
        ]
        for name, command in stages:
            destination = Path(directory) / name
            run(command + [str(source), str(destination)], environment)
            source = destination

        with nnw.Sequential.load(source / "cnn.nnw") as cnn:
            np.testing.assert_allclose(cnn.predict(pixels).reshape(-1),
                np.loadtxt(source / "cnn-predictions.txt"), atol=1e-6, rtol=0)

        for name in ("model", "actor", "critic"):
            with nnw.Sequential.load(source / f"{name}.nnw") as model:
                expected = np.loadtxt(source / f"{name}-predictions.txt")
                np.testing.assert_allclose(model.predict(inputs).reshape(-1), expected, atol=1e-6, rtol=0)
        with nnw.QLearningAgent.load(source / "agent.nnw") as agent:
            assert agent.export_qtable()[0, 1] == 1
            assert abs(agent.epsilon - 0.7) < 1e-6
            agent.update(0, 0, 0, 1)
            assert abs(agent.epsilon - 0.6) < 1e-6, "Exploration scheduler progress was lost"
        with nnw.QTable.load(source / "table.nnw") as table:
            assert table.get(1, 1) == 3.5
        with nnw.Sequential.load(source / "actor.nnw") as actor, nnw.Sequential.load(source / "critic.nnw") as critic:
            with nnw.PPOAgent(actor, critic, action_space=nnw.ActionSpace.CONTINUOUS,
                              num_envs=1, rollout_steps=2, minibatch_size=2, epochs=1) as agent:
                agent.training = False
                np.testing.assert_allclose(agent.collect_step([[0.1, 0.2]])[0], expected_actions, atol=1e-6, rtol=0)

    print("Checkpoint exchange passed: Python -> Node -> C# -> Unity -> C/C++ -> Python")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    main(parser.parse_args().build_dir)
