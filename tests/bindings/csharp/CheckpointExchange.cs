using System.Globalization;
using NNW.Core.NN;
using NNW.Core.RL;

internal static class CheckpointExchange
{
    public static void Run(string source, string destination)
    {
        using var model = Model.Load(Path.Combine(source, "model.nnw"));
        using var agent = QLearningAgent.Load(Path.Combine(source, "agent.nnw"));
        using var table = QTable.Load(Path.Combine(source, "table.nnw"));
        float[,] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
        var expected = File.ReadAllLines(Path.Combine(source, "model-predictions.txt"))
                           .Select(value => float.Parse(value, CultureInfo.InvariantCulture))
                           .ToArray();
        var predictions = model.Predict(inputs).Cast<float>().ToArray();
        if (predictions.Where((value, i) => Math.Abs(value - expected[i]) > 1e-6).Any())
            throw new Exception("Predictions changed after loading a checkpoint from another binding");
        if (agent.ExportQTable()[0, 1] != 1 || Math.Abs(agent.GetEpsilon() - 0.7) > 1e-6)
            throw new Exception("Q-learning state changed after loading");
        if (table.Get(1, 1) != 3.5f)
            throw new Exception("Q-table changed after loading");

        using var trainer =
            Trainer.Create(model, Optimizer.ADAMW, Loss.MSE,
                           new TrainerConfig { Epochs = 1, BatchSize = 4, LearningRate = 0.01f });
        float[,] targets = { { 0 }, { 1 }, { 1 }, { 0 } };
        if (!float.IsFinite(trainer.Fit(inputs, targets)))
            throw new Exception("Could not continue training the loaded model");
        Directory.CreateDirectory(destination);
        foreach (string name in new[] { "actor", "critic" })
        {
            using var network = Model.Load(Path.Combine(source, name + ".nnw"));
            var expectedValues = File.ReadAllLines(Path.Combine(source, name + "-predictions.txt"))
                                     .Select(value => float.Parse(value, CultureInfo.InvariantCulture))
                                     .ToArray();
            if (network.Predict(inputs)
                    .Cast<float>()
                    .Where((value, i) => Math.Abs(value - expectedValues[i]) > 1e-6)
                    .Any())
                throw new Exception("PPO network predictions changed after loading");
            network.Save(Path.Combine(destination, name + ".nnw"));
            File.WriteAllLines(Path.Combine(destination, name + "-predictions.txt"),
                               network.Predict(inputs).Cast<float>().Select(
                                   value => value.ToString("R", CultureInfo.InvariantCulture)));
        }
        using (var cnn = Model.Load(Path.Combine(source, "cnn.nnw")))
        {
            var pixels = new float[2, 36];
            for (int row = 0; row < 2; ++row)
                for (int col = 0; col < 36; ++col) pixels[row, col] = 1;
            var reference = File.ReadAllLines(Path.Combine(source, "cnn-predictions.txt"))
                .Select(v => float.Parse(v, CultureInfo.InvariantCulture)).ToArray();
            if (cnn.Predict(pixels).Cast<float>().Where((v, i) => Math.Abs(v - reference[i]) > 1e-6).Any())
                throw new Exception("CNN checkpoint predictions changed");
            using var cnnTrainer = Trainer.Create(cnn, Optimizer.SGD, Loss.MSE,
                new TrainerConfig { Epochs = 1, BatchSize = 2 });
            if (!float.IsFinite(cnnTrainer.Fit(pixels, new float[,] { { 0 }, { 1 } })))
                throw new Exception("CNN training failed");
            cnn.Save(Path.Combine(destination, "cnn.nnw"));
            File.WriteAllLines(Path.Combine(destination, "cnn-predictions.txt"),
                cnn.Predict(pixels).Cast<float>().Select(v => v.ToString("R", CultureInfo.InvariantCulture)));
        }
        model.Save(Path.Combine(destination, "model.nnw"));
        agent.Save(Path.Combine(destination, "agent.nnw"));
        table.Save(Path.Combine(destination, "table.nnw"));
        File.WriteAllLines(Path.Combine(destination, "model-predictions.txt"),
                           model.Predict(inputs).Cast<float>().Select(
                               value => value.ToString("R", CultureInfo.InvariantCulture)));
        Console.WriteLine("C# runtime: loaded shared checkpoints, continued training and saved checkpoints");
    }
}
