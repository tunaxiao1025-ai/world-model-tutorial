# 04 — Latent Dynamics: Learning the "Physics"

Now that we have a latent representation `z`, we need to learn how it evolves: given `z_t` and `a_t`, predict `z_{t+1}`.

## Types of dynamics models

### 1. Deterministic
```
z_{t+1} = f(z_t, a_t)  # MLP, GRU, Transformer
```
Simple but can't model uncertainty.

### 2. Stochastic (MDN-RNN)
Output a mixture of Gaussians; sample from it.
```
p(z_{t+1} | z_t, a_t) = Σ_i w_i N(μ_i, σ_i)
```
Models environment uncertainty.

### 3. RSSM (Recurrent State-Space Model)
Combines:
- **Deterministic hidden state** `h_t` (like RNN)
- **Stochastic latent** `z_t`

```
h_t = gru(h_{t-1}, z_{t-1}, a_t)
z_t ~ p(z_t | h_t)
z_{t+1} ~ p(z_t | h_t)  # one step ahead
```

Used in Dreamer, PlaNet.

## Training

- Collect trajectories: (x_0, a_0, x_1, a_1, ...)
- Encode: z_t = encoder(x_t)
- Predict: z_{t+1} ≈ dynamics(z_t, a_t)
- MSE loss or mixture density loss

## Common issues

- **Compounding error**: errors accumulate over long horizons
- **Partial observability**: one frame doesn't have full state
- **Distribution shift**: dynamics trained on some states may fail on others

## Code example

See `src/world_model.py` for a minimal implementation.

## Exercises

1. Train a dynamics model on CartPole
2. Visualize predictions vs real rollouts
3. Compare deterministic vs stochastic predictions
