"""
Simple VAE (Variational Autoencoder) implementation for World Models.

This is a minimal educational implementation.
For production, consider using PyTorch Lightning or other frameworks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np


class Encoder(nn.Module):
    """CNN encoder: image -> latent z"""
    
    def __init__(self, latent_dim=32):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2),    # 32x32 -> 16x16
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),  # 16x16 -> 8x8
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2), # 8x8 -> 4x4
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2), # 4x4 -> 2x2
            nn.ReLU(),
        )
        
        self.fc = nn.Sequential(
            nn.Linear(256 * 2 * 2, 256),
            nn.ReLU(),
        )
        
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)
        
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        mu = self.mu(x)
        logvar = self.logvar(x)
        
        return mu, logvar


class Decoder(nn.Module):
    """CNN decoder: latent z -> image"""
    
    def __init__(self, latent_dim=32):
        super().__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256 * 2 * 2),
            nn.ReLU(),
        )
        
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2), # 2x2 -> 4x4
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2),  # 4x4 -> 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2),    # 8x8 -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2),      # 16x16 -> 32x32
            nn.Sigmoid(),  # Output in [0, 1]
        )
        
    def forward(self, z):
        z = self.fc(z)
        z = z.view(z.size(0), 256, 2, 2)
        z = self.deconv(z)
        return z


class VAE(nn.Module):
    """Full VAE with encoder + decoder"""
    
    def __init__(self, latent_dim=32):
        super().__init__()
        
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.latent_dim = latent_dim
        
    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = mu + sigma * eps"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        
        return x_recon, mu, logvar
    
    def encode(self, x):
        """Encode image to latent"""
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar)
    
    def decode(self, z):
        """Decode latent to image"""
        return self.decoder(z)


def vae_loss(x_recon, x, mu, logvar, beta=1.0):
    """
    VAE loss = reconstruction loss + beta * KL divergence
    
    Args:
        x_recon: reconstructed images
        x: original images
        mu: mean of latent distribution
        logvar: log variance of latent distribution
        beta: KL weight (higher = more regularized latent)
    """
    # Reconstruction loss (MSE)
    recon_loss = nn.functional.mse_loss(x_recon, x, reduction='sum')
    
    # KL divergence: KL(N(mu, sigma) || N(0, 1))
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_loss, recon_loss, kl_loss


def train_vae(model, dataloader, epochs=10, lr=1e-3, beta=1.0, device='cuda'):
    """Train the VAE"""
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        total_recon = 0
        total_kl = 0
        
        for batch in dataloader:
            x = batch[0].to(device)
            
            optimizer.zero_grad()
            
            x_recon, mu, logvar = model(x)
            loss, recon, kl = vae_loss(x_recon, x, mu, logvar, beta)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon.item()
            total_kl += kl.item()
        
        n = len(dataloader.dataset)
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Loss: {total_loss/n:.4f} | "
              f"Recon: {total_recon/n:.4f} | "
              f"KL: {total_kl/n:.4f}")
    
    return model


# Demo: generate random data and train
if __name__ == '__main__':
    # Create random "images" (in practice, use real images)
    n_samples = 1000
    img_size = 32
    channels = 3
    
    X = torch.rand(n_samples, channels, img_size, img_size)
    
    dataset = TensorDataset(X)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Create and train VAE
    vae = VAE(latent_dim=32)
    vae = train_vae(vae, dataloader, epochs=5, lr=1e-3)
    
    # Test encoding/decoding
    test_img = X[:1]
    z = vae.encode(test_img)
    recon = vae.decode(z)
    
    print(f"\nOriginal shape: {test_img.shape}")
    print(f"Latent shape: {z.shape}")
    print(f"Reconstructed shape: {recon.shape}")
    print("Training complete! ✅")
