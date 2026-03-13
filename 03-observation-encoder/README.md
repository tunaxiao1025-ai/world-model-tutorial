# 03 — Observation Encoder: VAE & CNN

## Why compress observations?

Images are huge (e.g., 64×64×3 = 12,288 dims). Learning dynamics directly in pixel space is inefficient. We compress them into a latent `z` (e.g., 32 dims) that captures what matters.

## VAE: Variational Autoencoder

```
x (pixels) → Encoder → μ, σ → z ~ N(μ, σ) → Decoder → x̂ (reconstructed)
```

### Key ideas

- **Encoder**: outputs mean μ and log-variance log σ²
- **Reparameterization trick**: z = μ + σ × ε, where ε ~ N(0,1)
- **Loss**: reconstruction loss + KL divergence
  - Reconstruction: did we reconstruct the image?
  - KL: keep the latent "regularized" (close to standard normal)

### When to use VAE

- Need **reconstruction** (want to visualize what the agent "sees")
- Want a **generative model** (sample new images)
- Latent space is interpretable

### Alternative: just encode (no decode)

If you don't need reconstruction, use a simple CNN encoder:
- Works fine for control tasks
- Cheaper to train

## CNN Encoder design

Typical architecture:
- 3-4 conv layers (increasing channels)
- Spatial pooling
- FC layer → latent z

## Code example

See `src/vae_model.py` for a minimal VAE implementation.

## Exercises

1. Run `src/vae_model.py` on MNIST
2. Visualize the latent space with t-SNE
3. Try interpolating between two images in latent space
