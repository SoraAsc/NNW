using NNW.Core.NN;
using NNW.Core.RL;

if (args.Length == 2)
{
    CheckpointExchange.Run(args[0], args[1]);
    return;
}

static void CheckGpuApi()
{
    // The GPU is optional: a CPU-only library reports it as unavailable, a GPU library reports
    // its device. Either way it is off until the application turns it on.
    if (!Gpu.IsAvailable)
    {
        Check(!Gpu.IsEnabled && Gpu.DeviceName == null, "GPU members without a GPU");
        return;
    }

    bool previous = Gpu.IsEnabled;
    Check(!string.IsNullOrEmpty(Gpu.DeviceName), "GPU device name");
    Gpu.IsEnabled = true;
    Check(Gpu.IsEnabled, "GPU enable");
    Gpu.IsEnabled = false;
    Check(!Gpu.IsEnabled, "GPU disable");
    Gpu.IsEnabled = previous;
}

static void Check(bool condition, string message)
{
    if (!condition)
        throw new Exception(message);
}

using (var model = Model.Create(2))
{
    model.AddDense(3, Activation.TANH);
    model.AddDense(1, Activation.SIGMOID);
    using var trainer = Trainer.Create(model, Optimizer.ADAMW, Loss.MSE, new TrainerConfig { Epochs = 1 });
    float[,] x = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
    float[,] y = { { 0 }, { 1 }, { 1 }, { 0 } };
    int updates = 0;
    var loss = trainer.Fit(x, y,
                           update =>
                           {
                               Check(update.State.TotalParameters == 13, "parameter count");
                               Check(update.State.Layers[0].Parameters[0].Stats != null, "parameter stats");
                               ++updates;
                           });
    Check(float.IsFinite(loss) && updates > 0, "training callback");
    Check(model.Predict(x).Length == 4, "prediction shape");
    var parameters = model.ExportParameters();
    model.ResetParameters();
    model.ImportParameters(parameters);
    Check(model.ExportParameters().SequenceEqual(parameters), "parameter round trip");
    try
    {
        trainer.Fit(x, new float[5, 1]);
        throw new Exception("accepted mismatched targets");
    }
    catch (ArgumentException)
    {
    }
}

foreach (var space in Enum.GetValues<ActionSpace>())
{
    using var actor = Model.Create(2);
    using var critic = Model.Create(2);
    actor.AddDense(space == ActionSpace.MultiDiscrete ? 5u : 2u, Activation.LINEAR);
    critic.AddDense(1, Activation.LINEAR);
#if UNITY_BINDING
    using var agent = PPOAgent.Create(
        actor, critic,
        new PPOAgentConfig {
            ActionSpace = space,
            NumEnvs = 1,
            RolloutSteps = 2,
            MinibatchSize = 2,
            Epochs = 1,
            MultiDiscreteSizes = space == ActionSpace.MultiDiscrete ? new ulong[] { 2, 3 } : null,
        });
#else
    using var agent =
        PPOAgent.Create(actor, critic, space, 1, 2, 2, epochs: 1,
                        multiDiscreteSizes: space == ActionSpace.MultiDiscrete ? new ulong[] { 2, 3 } : null);
#endif
    int updates = 0;
    agent.SetUpdateCallback(update =>
                            {
                                Check(float.IsFinite(update.PolicyLoss), "PPO loss");
                                ++updates;
                            });
    float[] states = { 0.1f, 0.2f };
    for (int i = 0; i < 2; ++i)
    {
        var step = Collect(agent, states);
        agent.StoreTransition(states, step.Actions, step.LogProbs, new[] { 1f }, new[] { 0f }, step.Values);
    }
    agent.Train(new[] { 0f }, new[] { 0f });
    Check(updates == 1, "PPO callback count");
    agent.Training = false;
    Check(Collect(agent, states).Actions.SequenceEqual(Collect(agent, states).Actions), "PPO evaluation");
}

static (float[] Actions, float[] LogProbs, float[] Values) Collect(PPOAgent agent, float[] states)
{
#if UNITY_BINDING
    var actions = new float[agent.NumEnvs * agent.ActionDim];
    var logProbs = new float[agent.NumEnvs];
    var values = new float[agent.NumEnvs];
    agent.CollectStep(states, actions, logProbs, values);
    return (actions, logProbs, values);
#else
    return agent.CollectStep(states);
#endif
}

using (var agent = QLearningAgent.Create(3, 2, 0.5f))
{
    agent.Update(0, 1, 2, 1, true);
    Check(agent.ExportQTable()[0, 1] == 1, "Q-learning update");
    string path = Path.GetTempFileName();
    try
    {
        Check(agent.Save(path), "Q-learning save");
        using var restored = QLearningAgent.Load(path);
        Check(restored.ExportQTable()[0, 1] == 1, "Q-learning restore");
    }
    finally
    {
        File.Delete(path);
    }
}
CheckGpuApi();

Console.WriteLine("Native binding integration passed");

using (var cnn = Model.Create(1, 6, 6))
{
    cnn.AddConv2D(2, 3, 3, Activation.RELU);
    cnn.AddMaxPool2D(2);
    cnn.AddFlatten();
    cnn.AddDense(1, Activation.SIGMOID);
    var pixels = new float[2, 36];
    float[,] labels = { { 0 }, { 1 } };
    using var trainer = Trainer.Create(cnn, Optimizer.SGD, Loss.MSE,
        new TrainerConfig { Epochs = 1, BatchSize = 2 });
    Check(float.IsFinite(trainer.Fit(pixels, labels)), "CNN training");
    var prediction = cnn.Predict(pixels);
    Check(prediction.Length == 2 && float.IsFinite(prediction[0, 0]), "CNN prediction");
    string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".nnw");
    try
    {
        Check(cnn.Save(path), "CNN save");
        using var restored = Model.Load(path);
        var actual = restored.Predict(pixels);
        Check(actual[0, 0] == prediction[0, 0] && actual[1, 0] == prediction[1, 0], "CNN round trip");
    }
    finally { File.Delete(path); }
}
