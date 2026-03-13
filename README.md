# World Models Tutorial (Hands-on Project)

An educational, code-first mini-course for learning **World Models** in AI/ML.

World Models are a practical approach to model-based reinforcement learning (MBRL): you learn a compact **latent representation** of observations, learn **dynamics in latent space**, and then use the learned model to **plan** (MPC) or **train a policy/controller**.

This repo is designed to be read top-to-bottom like a tutorial, while also giving you runnable reference implementations and interactive browser demos.

---

## What are World Models?

A **world model** is a learned model of an environment that helps an agent *predict* how the world changes.

In modern deep RL practice, a “world model” usually means:

1. **Observation encoder**: compress high-dimensional observations (images) into a low-dimensional latent state `z`.
   - Commonly a **VAE** (Variational Autoencoder) or a CNN encoder.
2. **Latent dynamics model**: predict the next latent state from current latent + action:
   - `z_{t+1} ~ f(z_t, a_t)` (deterministic) or `p(z_{t+1} | z_t, a_t)` (stochastic)
   - Often a GRU/LSTM, RSSM (Recurrent State-Space Model), or transformer.
3. **Control / policy**: choose actions to maximize reward.
   - Either **planning** (MPC over the learned model) or **policy learning** (actor-critic in latent space, or a small controller trained with rollouts inside the model).

### A minimal picture (ASCII)

```
 pixels x_t  ──►  Encoder e(·)  ──►  latent z_t
   ▲                                   │
   │                                   ▼
   │                            Dynamics f(z_t, a_t)
   │                                   │
   │                                   ▼
 pixels x_{t+1} ◄── Decoder d(·) ◄── predicted z_{t+1}

                     +
               Policy / MPC picks actions a_t
```

---

## Why they matter

World models are useful because they can:

- **Reduce sample complexity**: learn from data efficiently by predicting future.
- **Enable planning**: look-ahead via MPC / trajectory optimization.
- **Generalize**: reusable representations and dynamics across tasks.
- **Improve safety & offline RL**: plan in a model without dangerous real rollouts.
- **Provide interpretability hooks**: latent rollouts, reconstructions, uncertainty.

Tradeoffs you’ll learn in this tutorial:

- Model errors compound over long horizons.
- Stochasticity + partial observability complicate dynamics.
- Good representations often matter more than “bigger planners”.

---

## Course outline

The tutorial is split into short sections. Each folder contains a `README.md`.

1. `01-introduction/` — definitions, intuition, and pitfalls
2. `02-pioneer-paper/` — the paper lineage (World Models, Dreamer, PlaNet, …)
3. `03-observation-encoder/` — VAEs and CNN encoders for images
4. `04-latent-dynamics/` — learning dynamics in latent space
5. `05-policy-learning/` — controllers, policies, and training strategies
6. `06-mpc-control/` — MPC planning over learned models

Supporting material:

- `demos/` — browser-based interactive visualizations
- `datasets/` — practical dataset notes for popular benchmarks
- `src/` — reference implementations (PyTorch)

---

## Interactive demos (no install required)

Open these in your browser:

- `demos/vae-visualizer.html` — how a VAE latent controls reconstructions
- `demos/latent-dynamics.html` — latent rollouts & drift intuition
- `demos/mpc-controller.html` — shooting-MPC with a toy dynamics model
- `demos/car-racing.html` — simplified “car racing” world-model loop demo

Tip: if your browser blocks local file fetches, serve the repo:

```bash
python -m http.server 8000
```

Then visit `http://localhost:8000/demos/vae-visualizer.html`.

---

## Installation guide

### 1) Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) (Optional) Install as a package

```bash
pip install -e .
```

### 4) Run the training script

This repo ships a small reference pipeline you can extend.

```bash
python -m src.train --help
python -m src.train --demo
```

---

## Suggested learning path

If you’re new to the area:

1. Skim `01-introduction/README.md`
2. Read `02-pioneer-paper/README.md` (don’t get stuck on details)
3. Play with `demos/vae-visualizer.html`
4. Read `03-observation-encoder/README.md`, then inspect `src/vae_model.py`
5. Play with `demos/mpc-controller.html`
6. Read `06-mpc-control/README.md`, then inspect `src/mpc_controller.py`

---

## What images/diagrams to add (optional)

If you want to make this repo even more visual, add:

- A diagram of **VAE encoder/decoder** blocks
- A diagram of an **RSSM** (deterministic hidden + stochastic state)
- A plot of **reconstruction vs. prediction error over horizon**
- An animation showing **latent rollouts drifting** as horizon increases

