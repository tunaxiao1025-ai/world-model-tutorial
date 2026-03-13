# 05 — Policy Learning in Latent Space

Once we have a world model, how do we choose actions?

## Two main approaches

### 1. Planning (MPC)
- At each step, roll out many possible action sequences
- Pick the one with highest predicted reward
- No separate policy; plan from scratch each time

### 2. Policy Learning
- Train a neural network π(a | z)
- Use world model to generate imagined trajectories
- Optimize π to maximize imagined reward

## Training strategies

### World Model Training First
1. Collect data with random/heuristic policy
2. Train VAE + dynamics model
3. Freeze world model
4. Train policy using imagined rollouts

### Joint Training
- Train world model + policy together
- More efficient but unstable
- Dreamer does this with imagined trajectories

### Evolution Strategies
- Use genetic algorithms to evolve a controller
- Works well with small controllers (World Models 2018)
- No gradient needed

## Actor-Critic in Latent Space

Like standard Actor-Critic, but:
- State = latent z
- Imagined trajectories from world model
- Critic predicts future rewards

## Code example

See `src/world_model.py` for a minimal policy learning example.

## Exercises

1. Train a simple policy on top of a learned latent model
2. Compare MPC vs policy learning
3. Try evolution strategies
