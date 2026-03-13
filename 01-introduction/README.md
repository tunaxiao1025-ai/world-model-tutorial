# 01 — Introduction: What are World Models?

World Models are learned models of an environment that let an agent **predict**, **imagine**, and **plan**.

In deep RL settings, the “world” is often a stream of images, so the model is built in two layers:

1. **Perception / representation**: compress pixels into a latent state.
2. **Dynamics**: predict how the latent state changes under actions.

## The core loop

At each timestep `t`:

1. Observe `x_t` (e.g., an RGB frame)
2. Encode to latent state: `z_t = e(x_t)`
3. Pick action: `a_t = π(z_t)` or via planning
4. Predict next latent: `z_{t+1} ~ f(z_t, a_t)`
5. Optionally decode: `x̂_{t+1} = d(z_{t+1})`

## What makes a “good” world model?

You typically care about at least one of:

- **Reconstruction quality**: does the latent preserve important information?
- **Prediction quality**: does the model forecast futures accurately?
- **Control utility**: can you solve tasks by planning/training in the model?

### Common failure modes

- **Compounding error**: a tiny one-step error becomes huge after 50 imagined steps.
- **Partial observability**: one frame doesn’t contain all required state.
  - Fixes: recurrent dynamics (RSSM), belief state, memory.
- **Stochastic environments**: the future isn’t deterministic.
  - Fixes: stochastic latent state, probabilistic prediction, ensembles.
- **Representation collapse**: encoder ignores details needed for control.
  - Fixes: reward/discount heads, contrastive objectives, auxiliary tasks.

## Mental model

Think of world models as learning a small “physics engine” in latent space:

```
z_t  +  a_t  --(dynamics)-->  z_{t+1}
```

Then control becomes: find actions that make future latents lead to high reward.

## Exercises

1. Open `demos/latent-dynamics.html` and look at how errors grow with horizon.
2. Open `demos/mpc-controller.html` and see how planning chooses actions.
3. Skim `src/world_model.py` to see how the pieces connect.

