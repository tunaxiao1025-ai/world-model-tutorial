# 02 — Pioneer papers and key ideas

This section is a guided reading list: what to read, what it contributed, and *why it mattered*.

## 1) “World Models” (Ha & Schmidhuber, 2018)

Core recipe:

- **VAE** to compress frames into a latent `z`
- **MDN-RNN** (mixture density network + RNN) to model `p(z_{t+1} | z_t, a_t)`
- A small **controller** trained on top of the learned model

Why it mattered:

- Popularized the modern “compress → learn latent dynamics → control” stack.
- Demonstrated control using rollouts inside a learned model.

What to pay attention to:

- Why model stochasticity matters (mixture density).
- Why a controller can be *tiny* if the representation is good.

## 2) “Dream to Control” / “Dreamer” line

The Dreamer family (Dreamer, DreamerV2, DreamerV3) emphasizes:

- **RSSM**: recurrent state space model (deterministic hidden + stochastic state)
- Training actor/critic on **imagined trajectories** in latent space

Why it mattered:

- Strong performance and a clean separation: world model learning + policy learning.
- Pushed “learn in imagination” as a practical RL approach.

## 3) PlaNet

PlaNet introduced planning in latent space with:

- A latent dynamics model (RSSM style)
- Planning via **CEM** (Cross-Entropy Method) over action sequences

Why it mattered:

- Showed you can get strong results with *planning only* (no separate policy).
- Cemented MPC + learned model as a competitive recipe.

## 4) Other threads to know

- **Dyna-style RL**: interleaving real experience with model-generated rollouts.
- **Model ensembles**: uncertainty via disagreement; helps avoid exploitation of model errors.
- **MuZero / AlphaZero-ish planning**: planning in a learned latent model with value/policy heads.
- **Offline model-based RL**: model learning from logged datasets.

## Reading strategy (how not to drown)

For each paper, answer these questions:

1. What is the latent state (deterministic? stochastic?)
2. What is the training objective (reconstruction, KL, reward head, etc.)?
3. How is control done (MPC vs actor-critic vs controller search)?
4. How do they handle uncertainty / model bias?

## Suggested mini-project

After reading, implement a tiny “World Model” for a toy environment:

- Encode `x` → `z` with a VAE
- Learn `z_{t+1}` prediction with an MLP
- Use MPC shooting in latent to control

This repo gives you a starting point in `src/` and intuition via `demos/`.

