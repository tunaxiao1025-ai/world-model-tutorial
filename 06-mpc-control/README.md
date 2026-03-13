# 06 — MPC: Model Predictive Control

MPC is **planning at decision time**: instead of a fixed policy, we optimize actions on the fly using the learned model.

## How MPC works

At each timestep `t`:
1. Start from current latent `z_t`
2. Generate `K` candidate action sequences: `(a_t, a_{t+1}, ..., a_{t+H})`
3. For each sequence, use world model to predict future latents and rewards
4. Pick the sequence with highest total reward
5. Execute only the first action `a_t`
6. Repeat at next timestep

This is also called **receding horizon control**.

## Shooting vs Patching

### Shooting
Optimize the full action sequence.
- Good for non-smooth dynamics
- Can get stuck in local optima

### Patching
Assume actions affect only local regions.
- More stable
- Used in PlaNet with CEM

## Cross-Entropy Method (CEM)

Popular for MPC in latent space:
1. Sample random action sequences
2. Evaluate with world model
3. Keep top N%
4. Fit a Gaussian to them
5. Resample and repeat

## Advantages of MPC

- **Adaptive**: replans every step
- **Robust**: can handle model errors
- **No policy training needed**: just need a good model

## Disadvantages

- **Computationally expensive**: need many rollouts per step
- **Horizon limited**: can't plan too far ahead (errors compound)

## Code example

See `src/mpc_controller.py` for a minimal MPC implementation.

## Interactive Demo

Try `demos/mpc-controller.html` to see MPC in action!

## Exercises

1. Implement CEM for a simple 2D navigation task
2. Compare MPC with different horizons
3. Add model uncertainty (ensemble)
