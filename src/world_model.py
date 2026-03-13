"""
Full World Model: VAE + Dynamics + Controller

Combines:
- VAE for observation encoding
- RNN/MDN for latent dynamics
- Controller for action selection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Optional


class ObservationEncoder(nn.Module):
    """CNN encoder: image -> latent z"""
    
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2),    # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),  # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2), # 16 -> 8
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2), # 8 -> 4
            nn.ReLU(),
        )
        
        self.fc = nn.Linear(256 * 4 * 4, latent_dim * 2)  # mu, logvar
        
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        mu, logvar = x.chunk(2, dim=-1)
        return mu, logvar


class ObservationDecoder(nn.Module):
    """CNN decoder: latent z -> image"""
    
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 4 * 4),
            nn.ReLU(),
        )
        
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2),  # 4 -> 8
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2),   # 8 -> 16
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2),     # 16 -> 32
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2),      # 32 -> 64
            nn.Sigmoid(),
        )
        
    def forward(self, z):
        z = self.fc(z)
        z = z.view(z.size(0), 256, 4, 4)
        return self.deconv(z)


class LatentDynamics(nn.Module):
    """
    RNN-based dynamics model: z_t, a_t -> z_{t+1}
    
    Uses MDN (Mixture Density Network) for stochastic transitions.
    """
    
    def __init__(self, latent_dim: int = 32, action_dim: int = 4, hidden_dim: int = 128):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        
        # GRU for processing sequence
        self.gru = nn.GRUCell(latent_dim + action_dim, hidden_dim)
        
        # Output: mixture of Gaussians (for stochasticity)
        self.mdn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2),  # mu, logvar
        )
        
    def forward(self, z: torch.Tensor, a: torch.Tensor, h: Optional[torch.Tensor] = None):
        """
        Predict next latent state.
        
        Args:
            z: Current latent state (batch, latent_dim)
            a: Action (batch, action_dim)
            h: Hidden state (batch, hidden_dim)
            
        Returns:
            z_next: Predicted next latent (batch, latent_dim)
            h: Updated hidden state
        """
        if h is None:
            h = torch.zeros(z.size(0), self.gru.hidden_size, device=z.device)
            
        # Concatenate z and a
        za = torch.cat([z, a], dim=-1)
        
        # Update hidden state
        h = self.gru(za, h)
        
        # Predict next z
        out = self.mdn(h)
        mu, logvar = out.chunk(2, dim=-1)
        
        # Sample (for training)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z_next = mu + eps * std
        
        return z_next, h


class WorldModel(nn.Module):
    """
    Full world model combining encoder, decoder, and dynamics.
    """
    
    def __init__(self, latent_dim: int = 32, action_dim: int = 4):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        
        self.encoder = ObservationEncoder(latent_dim)
        self.decoder = ObservationDecoder(latent_dim)
        self.dynamics = LatentDynamics(latent_dim, action_dim)
        
    def encode(self, x: torch.Tensor):
        """Encode observation to latent"""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor):
        """Decode latent to observation"""
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor, a: torch.Tensor):
        """
        Full forward pass: encode, predict, decode
        
        Args:
            x: Observation (batch, 3, 64, 64)
            a: Action (batch, action_dim)
            
        Returns:
            x_recon: Reconstructed observation
            z: Current latent
            z_next: Predicted next latent
        """
        mu, logvar = self.encode(x)
        
        # Reparameterization
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        
        # Predict next latent
        z_next, _ = self.dynamics(z, a)
        
        # Decode
        x_recon = self.decode(z)
        
        return x_recon, z, z_next, mu, logvar
    
    def imagine(self, z_0: torch.Tensor, actions: torch.Tensor):
        """
        Imagine trajectory using learned dynamics.
        
        Args:
            z_0: Initial latent state
            actions: Sequence of actions (T, action_dim)
            
        Returns:
            z_trajectory: Predicted latent trajectory
        """
        z_trajectory = [z_0]
        z = z_0
        
        for a in actions:
            z_next, _ = self.dynamics(z, a)
            z_trajectory.append(z_next)
            z = z_next
            
        return torch.stack(z_trajectory)


class Controller(nn.Module):
    """
    Simple linear controller: a = Wz + b
    
    In practice, could be a neural network or use MPC.
    """
    
    def __init__(self, latent_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Linear(latent_dim, action_dim)
        
    def forward(self, z: torch.Tensor):
        return self.net(z)


def world_model_loss(x_recon, x, z_next_pred, z_next_true, mu, logvar, beta=1.0, gamma=0.99):
    """
    Combined loss for world model training.
    
    Args:
        x_recon: Reconstructed observations
        x: Original observations
        z_next_pred: Predicted next latent
        z_next_true: True next latent
        mu, logvar: VAE parameters
        beta: KL weight
        gamma: Dynamics prediction weight
    """
    # Reconstruction loss
    recon_loss = nn.functional.mse_loss(x_recon, x)
    
    # KL loss (VAE regularization)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Dynamics loss (predict next latent)
    dyn_loss = nn.functional.mse_loss(z_next_pred, z_next_true)
    
    return recon_loss + beta * kl_loss + gamma * dyn_loss


# Demo
if __name__ == '__main__':
    # Create world model
    model = WorldModel(latent_dim=32, action_dim=4)
    
    # Dummy data
    batch_size = 8
    x = torch.randn(batch_size, 3, 64, 64)  # observations
    a = torch.randn(batch_size, 4)           # actions
    
    # Forward pass
    x_recon, z, z_next, mu, logvar = model(x, a)
    
    print(f"Input x: {x.shape}")
    print(f"Reconstructed x: {x_recon.shape}")
    print(f"Latent z: {z.shape}")
    print(f"Next latent: {z_next.shape}")
    
    # Test imagine
    z_0 = torch.randn(1, 32)
    actions = torch.randn(5, 4)  # 5 action sequence
    trajectory = model.imagine(z_0, actions)
    print(f"Imagined trajectory: {trajectory.shape}")  # (6, 1, 32)
    
    print("World model demo complete! ✅")
