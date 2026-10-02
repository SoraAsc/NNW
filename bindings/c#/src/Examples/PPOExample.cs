using NNW.Core.NN;
using NNW.Core.RL;

namespace Examples
{
    public static class PPOExample
    {
        public static void Run()
        {
            using var actor = Model.Create(2);
            actor.AddDense(16, Activation.TANH);
            actor.AddDense(2, Activation.LINEAR);
            using var critic = Model.Create(2);
            critic.AddDense(16, Activation.TANH);
            critic.AddDense(1, Activation.LINEAR);

            using var agent = PPOAgent.Create(actor, critic, ActionSpace.Discrete,
                numEnvs: 1, rolloutSteps: 8, minibatchSize: 4, epochs: 2);
            agent.SetUpdateCallback(update => Console.WriteLine(
                $"step={update.Step} policy={update.PolicyLoss:F4} value={update.ValueLoss:F4} " +
                $"entropy={update.Entropy:F4} actor_parameters={update.ActorParameters.Length}"));

            int stateIndex = 0;
            for (int rollout = 0; rollout < 10; rollout++)
            {
                for (int step = 0; step < 8; step++)
                {
                    int targetAction = stateIndex % 2;
                    float[,] observation = targetAction == 0 ? new float[,] { { 1, 0 } } : new float[,] { { 0, 1 } };
                    var (actions, logProbs, values) = agent.CollectStep(new[] { observation[0, 0], observation[0, 1] });
                    float reward = (int)actions[0] == targetAction ? 1.0f : -1.0f;
                    float done = stateIndex % 4 == 3 ? 1.0f : 0.0f;
                    agent.StoreTransition(new[] { observation[0, 0], observation[0, 1] }, actions,
                        logProbs, new[] { reward }, new[] { done }, values);
                    stateIndex++;
                }

                float[,] nextState = stateIndex % 2 == 0 ? new float[,] { { 1, 0 } } : new float[,] { { 0, 1 } };
                float nextValue = critic.Predict(nextState)[0, 0];
                agent.Train(new[] { nextValue }, new[] { 0.0f });
            }
        }
    }
}
