using NNW.Core.NN;
using NNW.Core.RL;

namespace Examples;

public static class NNWExamples
{
    public static void Run(string scenario)
    {
        string choice = scenario.Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(choice))
        {
            Console.WriteLine("Choose an NNW example:");
            Console.WriteLine("  1. XOR supervised learning");
            Console.WriteLine("  2. Q-learning corridor");
            Console.WriteLine("  3. Discrete PPO rollout");
            Console.WriteLine("  4. CPU and GPU predictions");
            Console.Write("Example [1-4]: ");
            choice = Console.ReadLine()?.Trim().ToLowerInvariant() ?? "";
        }

        switch (choice)
        {
            case "1":
            case "xor": RunXor(); break;
            case "2":
            case "q-learning": RunQLearning(); break;
            case "3":
            case "ppo": RunPpo(); break;
            case "4":
            case "gpu": RunGpu(); break;
            default:
                throw new ArgumentException("Choose 1 (xor), 2 (q-learning), 3 (ppo), or 4 (gpu).");
        }
    }

    private static void RunGpu()
    {
        Console.WriteLine($"GPU available: {Gpu.IsAvailable}");
        Console.WriteLine($"GPU device:    {Gpu.DeviceName ?? "none"}");
        Console.WriteLine($"GPU enabled:   {Gpu.IsEnabled} (the CPU is the default)");

        using var model = Model.Create(2, 42, 42);
        model.AddConv2D(32, 5, 5, Activation.RELU, strideHeight: 2, strideWidth: 2);
        model.AddConv2D(64, 3, 3, Activation.RELU, strideHeight: 2, strideWidth: 2);
        model.AddFlatten();
        model.AddDense(128, Activation.RELU);
        model.AddDense(10, Activation.LINEAR);

        const int batch = 64;
        const int features = 2 * 42 * 42;
        var input = new float[batch, features];
        var random = new Random(1);
        for (int i = 0; i < batch; i++)
            for (int j = 0; j < features; j++)
                input[i, j] = (float)random.NextDouble();

        Gpu.IsEnabled = false;
        float[,] cpuOutput = model.Predict(input);
        Console.WriteLine("Predicted a batch on the CPU.");

        if (!Gpu.IsAvailable)
            return;

        Gpu.IsEnabled = true;
        float[,] gpuOutput = model.Predict(input);
        Gpu.IsEnabled = false;

        float largestDifference = 0;
        for (int i = 0; i < batch; i++)
            for (int j = 0; j < 10; j++)
                largestDifference = Math.Max(largestDifference, Math.Abs(cpuOutput[i, j] - gpuOutput[i, j]));
        Console.WriteLine($"Predicted the same batch on the GPU; largest difference: {largestDifference:E2}");
    }

    private static void RunXor()
    {
        float[,] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
        float[,] targets = { { 0 }, { 1 }, { 1 }, { 0 } };
        using var model = Model.Create(2);
        model.AddDense(4, Activation.TANH);
        model.AddDense(1, Activation.SIGMOID);
        var config = new TrainerConfig { Epochs = 2000, BatchSize = 4, LearningRate = 0.03f };
        using var trainer = Trainer.Create(model, Optimizer.ADAMW, Loss.BinaryCrossEntropy, config);
        trainer.Fit(inputs, targets, update =>
        {
            if ((update.Epoch + 1) % 500 == 0)
                Console.WriteLine($"epoch={update.Epoch + 1} loss={update.Loss:F5}");
        });

        var predictions = model.Predict(inputs);
        for (int row = 0; row < inputs.GetLength(0); row++)
            Console.WriteLine($"{inputs[row, 0]:F0} XOR {inputs[row, 1]:F0} -> " +
                              $"{predictions[row, 0]:F3} (expected {targets[row, 0]:F0})");
    }

    private static void RunQLearning()
    {
        const int width = 5, height = 5;
        const uint goal = 24;
        var walls = new HashSet<int> { 2, 5, 7, 9, 14, 16, 17 };
        using var agent = QLearningAgent.Create(width * height, 4, 0.2f, 0.95f);
        agent.SetPolicy(PolicyType.EpsilonGreedy, 1.0f);
        agent.SetEpsilonDecay(1.0, 0.03, 0.02, EpsilonDecayType.Exponential, false);

        for (uint episode = 0; episode < 300; episode++)
        {
            agent.SetPolicy(PolicyType.EpsilonGreedy, (float)agent.GetEpsilon());
            uint state = 0;
            bool done = false;
            for (int step = 0; step < 40 && !done; step++)
            {
                uint action = agent.ChooseAction(state);
                int x = (int)state % width, y = (int)state / width;
                int nextX = x + (action == 3 ? 1 : action == 2 ? -1 : 0);
                int nextY = y + (action == 1 ? 1 : action == 0 ? -1 : 0);
                uint nextState = state;
                if (nextX >= 0 && nextX < width && nextY >= 0 && nextY < height &&
                    !walls.Contains(nextY * width + nextX))
                    nextState = (uint)(nextY * width + nextX);
                done = nextState == goal;
                float reward = done ? 1.0f : nextState == state ? -0.1f : -0.04f;
                agent.Update(state, action, reward, nextState, done);
                state = nextState;
            }
            if (!done) agent.NotifyEpisodeEnd();
            if ((episode + 1) % 100 == 0)
                Console.WriteLine($"episode={agent.GetEpisodeCount()} reward={agent.GetLastEpisodeReward():F2} " +
                                  $"average={agent.GetAverageReward():F2} epsilon={agent.GetEpsilon():F3}");
        }

        agent.SetTraining(false);
        uint current = 0;
        for (int step = 0; step <= 40 && current != goal; step++)
        {
            Console.WriteLine($"\nstep {step}");
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    int cell = y * width + x;
                    char tile = cell == current ? 'A' : cell == goal ? 'G' : walls.Contains(cell) ? '#' : '.';
                    Console.Write(tile + " ");
                }
                Console.WriteLine();
            }
            if (current == goal) break;
            uint action = agent.ChooseAction(current);
            int x0 = (int)current % width, y0 = (int)current / width;
            int x1 = x0 + (action == 3 ? 1 : action == 2 ? -1 : 0);
            int y1 = y0 + (action == 1 ? 1 : action == 0 ? -1 : 0);
            if (x1 >= 0 && x1 < width && y1 >= 0 && y1 < height &&
                !walls.Contains(y1 * width + x1))
                current = (uint)(y1 * width + x1);
        }
        Console.WriteLine(current == goal ? "Maze solved." : "Maze run ended before reaching the goal.");
    }

    private struct CartPoleState { public float X, XDot, Angle, AngleDot; }
    private static readonly Random CartPoleRandom = new(42);

    private static float InitialCartPoleValue() => (float)(CartPoleRandom.NextDouble() * 0.1 - 0.05);

    private static CartPoleState ResetCartPole() => new()
    {
        X = InitialCartPoleValue(),
        XDot = InitialCartPoleValue(),
        Angle = InitialCartPoleValue(),
        AngleDot = InitialCartPoleValue()
    };

    private static bool CartPoleStep(ref CartPoleState state, uint action)
    {
        const float gravity = 9.8f, cartMass = 1.0f, poleMass = 0.1f;
        const float totalMass = cartMass + poleMass, halfPole = 0.5f;
        const float poleMassLength = poleMass * halfPole, forceMagnitude = 10.0f, tau = 0.02f;
        float force = action == 1 ? forceMagnitude : -forceMagnitude;
        float cosine = MathF.Cos(state.Angle), sine = MathF.Sin(state.Angle);
        float temp = (force + poleMassLength * state.AngleDot * state.AngleDot * sine) / totalMass;
        float angleAcc = (gravity * sine - cosine * temp) /
            (halfPole * (4.0f / 3.0f - poleMass * cosine * cosine / totalMass));
        float xAcc = temp - poleMassLength * angleAcc * cosine / totalMass;
        state.X += tau * state.XDot; state.XDot += tau * xAcc;
        state.Angle += tau * state.AngleDot; state.AngleDot += tau * angleAcc;
        return Math.Abs(state.X) > 2.4f || Math.Abs(state.Angle) > 0.20943952f;
    }

    private static void RunPpo()
    {
        using var actor = Model.Create(4);
        actor.AddDense(64, Activation.TANH);
        actor.AddDense(64, Activation.TANH);
        actor.AddDense(2, Activation.LINEAR);
        using var critic = Model.Create(4);
        critic.AddDense(64, Activation.TANH);
        critic.AddDense(64, Activation.TANH);
        critic.AddDense(1, Activation.LINEAR);

        using var agent = PPOAgent.Create(actor, critic, ActionSpace.Discrete,
            numEnvs: 1, rolloutSteps: 128, minibatchSize: 32, epochs: 4,
            learningRate: 3e-4f);
        var environment = ResetCartPole();
        float episodeReward = 0;
        int episodes = 0;
        for (int update = 0; update < 40; update++)
        {
            for (int step = 0; step < 128; step++)
            {
                float[] observation = [environment.X, environment.XDot, environment.Angle, environment.AngleDot];
                var (actions, logProbs, values) = agent.CollectStep(observation);
                bool done = CartPoleStep(ref environment, (uint)actions[0]);
                episodeReward += 1.0f;
                agent.StoreTransition(observation, actions, logProbs, [1.0f], [done ? 1.0f : 0.0f], values);
                if (done)
                {
                    episodes++;
                    Console.WriteLine($"episode={episodes} reward={episodeReward:F0}");
                    episodeReward = 0;
                    environment = ResetCartPole();
                }
            }
            float[,] nextObservation = { { environment.X, environment.XDot, environment.Angle, environment.AngleDot } };
            agent.Train([critic.Predict(nextObservation)[0, 0]], [0.0f]);
            if ((update + 1) % 10 == 0)
                Console.WriteLine($"training updates={update + 1} episodes={episodes}");
        }
    }
}
