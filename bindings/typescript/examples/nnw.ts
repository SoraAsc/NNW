import { createNNW } from "../src/index.js";

type Scenario = "xor" | "q-learning" | "ppo";

async function chooseScenario(value: string | undefined): Promise<Scenario> {
  if (value === "xor" || value === "q-learning" || value === "ppo") return value;
  if (value !== undefined) throw new Error("Choose 1 (xor), 2 (q-learning), or 3 (ppo).");

  const readline = await import("node:readline/promises");
  const terminal = readline.createInterface({ input: process.stdin, output: process.stdout });
  try {
    console.log("Choose an NNW example:\n  1. XOR supervised learning\n  2. Q-learning maze\n  3. PPO on CartPole");
    const choice = (await terminal.question("Example [1-3]: ")).trim();
    if (choice === "1") return "xor";
    if (choice === "2") return "q-learning";
    if (choice === "3") return "ppo";
    throw new Error("Choose 1 (xor), 2 (q-learning), or 3 (ppo).");
  } finally {
    terminal.close();
  }
}

async function runXor(): Promise<void> {
  const nnw = await createNNW();
  const model = nnw.createModel(2).addDense(4, "tanh").addDense(1, "sigmoid");
  const trainer = nnw.createTrainer(model, {
    optimizer: "adamw", learningRate: 0.03, loss: "binaryCrossEntropy", batchSize: 4, shuffle: false,
  });
  const inputs = [0, 0, 0, 1, 1, 0, 1, 1];
  const targets = [0, 1, 1, 0];
  try {
    for (let epoch = 1; epoch <= 2000; epoch++) {
      trainer.train(inputs, targets, epoch % 500 === 0
        ? (update) => console.log(`epoch=${epoch} loss=${update.loss.toFixed(5)}`)
        : undefined);
    }
    const predictions = model.predict(inputs);
    for (let row = 0; row < 4; row++)
      console.log(`${inputs[row * 2]} XOR ${inputs[row * 2 + 1]} -> ${predictions[row]!.toFixed(3)} (expected ${targets[row]})`);
  } finally {
    trainer.dispose();
    model.dispose();
  }
}

async function runQLearning(): Promise<void> {
  const nnw = await createNNW();
  const width = 5, height = 5, goal = 24;
  const walls = new Set([2, 5, 7, 9, 14, 16, 17]);
  const agent = nnw.createQLearningAgent({
    states: width * height, actions: 4, learningRate: 0.2, discountFactor: 0.95,
    epsilonStart: 1, epsilonMin: 0.03, epsilonDecay: 0.02,
    epsilonDecayType: "exponential", epsilonDecayInterval: "episode",
  });
  try {
    for (let episode = 0; episode < 300; episode++) {
      let state = 0;
      let done = false;
      for (let step = 0; step < 40 && !done; step++) {
        const action = agent.chooseAction(state);
        const x = state % width, y = Math.floor(state / width);
        const nextX = x + (action === 3 ? 1 : action === 2 ? -1 : 0);
        const nextY = y + (action === 1 ? 1 : action === 0 ? -1 : 0);
        let nextState = state;
        if (nextX >= 0 && nextX < width && nextY >= 0 && nextY < height &&
            !walls.has(nextY * width + nextX)) nextState = nextY * width + nextX;
        done = nextState === goal;
        agent.update(state, action, done ? 1 : nextState === state ? -0.1 : -0.04, nextState, done);
        state = nextState;
      }
      if (!done) agent.notifyEpisodeEnd();
      if ((episode + 1) % 100 === 0) {
        const stats = agent.telemetry;
        console.log(`episode=${stats.episodeCount} reward=${stats.lastReward.toFixed(2)} ` +
          `average=${stats.averageReward.toFixed(2)} epsilon=${agent.epsilon.toFixed(3)}`);
      }
    }

    agent.training = false;
    let state = 0;
    const draw = (step: number) => {
      console.log(`\nstep ${step}`);
      for (let y = 0; y < height; y++) {
        const row: string[] = [];
        for (let x = 0; x < width; x++) {
          const cell = y * width + x;
          row.push(cell === state ? "A" : cell === goal ? "G" : walls.has(cell) ? "#" : ".");
        }
        console.log(row.join(" "));
      }
    };
    draw(0);
    for (let step = 1; step <= 40 && state !== goal; step++) {
      const action = agent.chooseAction(state);
      const x = state % width, y = Math.floor(state / width);
      const nextX = x + (action === 3 ? 1 : action === 2 ? -1 : 0);
      const nextY = y + (action === 1 ? 1 : action === 0 ? -1 : 0);
      if (nextX >= 0 && nextX < width && nextY >= 0 && nextY < height &&
          !walls.has(nextY * width + nextX)) state = nextY * width + nextX;
      draw(step);
    }
    console.log(state === goal ? "Maze solved." : "Maze run ended before reaching the goal.");
  } finally {
    agent.dispose();
  }
}

class CartPole {
  state = [0, 0, 0, 0];

  step(action: number): boolean {
    let [x, xDot, angle, angleDot] = this.state;
    const gravity = 9.8, cartMass = 1.0, poleMass = 0.1;
    const totalMass = cartMass + poleMass, halfPole = 0.5;
    const poleMassLength = poleMass * halfPole, force = action === 1 ? 10.0 : -10.0;
    const tau = 0.02, cosine = Math.cos(angle!), sine = Math.sin(angle!);
    const temp = (force + poleMassLength * angleDot! * angleDot! * sine) / totalMass;
    const angleAcc = (gravity * sine - cosine * temp) /
      (halfPole * (4.0 / 3.0 - poleMass * cosine * cosine / totalMass));
    const xAcc = temp - poleMassLength * angleAcc * cosine / totalMass;
    x = x! + tau * xDot!; xDot = xDot! + tau * xAcc;
    angle = angle! + tau * angleDot!; angleDot = angleDot! + tau * angleAcc;
    this.state = [x, xDot, angle, angleDot];
    return Math.abs(x) > 2.4 || Math.abs(angle) > (12 * Math.PI / 180);
  }

  reset(): number[] {
    this.state = Array.from({ length: 4 }, () => Math.random() * 0.1 - 0.05);
    return this.state;
  }
}

async function runPpo(): Promise<void> {
  const nnw = await createNNW();
  const actor = nnw.createModel(4).addDense(64, "tanh").addDense(64, "tanh").addDense(2, "linear");
  const critic = nnw.createModel(4).addDense(64, "tanh").addDense(64, "tanh").addDense(1, "linear");
  const agent = nnw.createPPOAgent(actor, critic, {
    actionSpace: "discrete", optimizer: "adamw", learningRate: 3e-4,
    numEnvs: 1, rolloutSteps: 128, minibatchSize: 32, epochs: 4,
  });
  try {
    const environment = new CartPole();
    let observation = environment.reset();
    let episodeReward = 0, episodes = 0;
    for (let update = 0; update < 40; update++) {
      for (let step = 0; step < 128; step++) {
        const states = observation;
        const { actions, logProbs, values } = agent.collectStep(states, 1);
        const done = environment.step(Math.round(actions[0]!));
        episodeReward++;
        agent.storeTransition(states, 1, actions, logProbs, [1], [done ? 1 : 0], values);
        if (done) {
          episodes++;
          console.log(`episode=${episodes} reward=${episodeReward}`);
          episodeReward = 0;
          observation = environment.reset();
        } else observation = environment.state;
      }
      agent.train(Array.from(critic.predict(observation)), [0]);
      if ((update + 1) % 10 === 0)
        console.log(`training updates=${update + 1} episodes=${episodes}`);
    }
    agent.train([0], [1]);
  } finally {
    agent.dispose();
    actor.dispose();
    critic.dispose();
  }
}

async function main(): Promise<void> {
  const scenario = await chooseScenario(process.argv[2]);
  if (scenario === "xor") await runXor();
  else if (scenario === "q-learning") await runQLearning();
  else await runPpo();
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
