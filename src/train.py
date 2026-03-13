"""
Training script for World Model.

Usage:
    python -m src.train --demo        # Run demo with synthetic data
    python -m src.train --env Breakout  # Train on environment
    python -m src.train --help       # See all options
"""

import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os

from world_model import WorldModel, world_model_loss
from config import *


def collect_random_trajectories(env_name: str, num_steps: int = 10000):
    """
    Collect trajectories using random policy.
    
    In practice, use a real environment like MinAtar or Gymnasium.
    """
    print(f"Collecting random trajectories from {env_name}...")
    
    # For demo, generate synthetic data
    observations = []
    actions = []
    
    # Simple random walk in latent space
    z = np.random.randn(LATENT_DIM)
    a = np.random.randn(ACTION_DIM) * 0.1
    
    for i in range(num_steps):
        # Random action
        a = np.random.randn(ACTION_DIM) * 0.1
        
        # Random "physics"
        z_next = z + a + np.random.randn(LATENT_DIM) * 0.01
        
        # Generate fake "image" from latent (for demo)
        x = np.tanh(z_next) * 0.5 + 0.5
        
        observations.append(x)
        actions.append(a)
        
        z = z_next
    
    observations = np.array(observations, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)
    
    # Reshape observations to image format
    observations = observations.reshape(-1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    
    print(f"Collected {len(observations)} observations")
    
    return observations, actions


def train(world_model, dataloader, optimizer, device, epochs=EPOCHS):
    """Train the world model."""
    
    world_model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        total_recon = 0
        total_kl = 0
        total_dyn = 0
        
        for batch_idx, (obs, actions) in enumerate(dataloader):
            obs = obs.to(device)
            actions = actions.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            obs_recon, z, z_next_pred, mu, logvar = world_model(obs, actions)
            
            # Compute z_next_true (for demo, use actual next obs encoded)
            # In practice, encode next observation
            with torch.no_grad():
                mu_next, _ = world_model.encode(obs.roll(-1, dim=0).clamp(0, 1))
                z_next_true = mu_next  # Use mean for simplicity
            
            # Loss
            loss = world_model_loss(obs_recon, obs, z_next_pred[:-1], z_next_true[1:], mu, logvar, BETA, GAMMA)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} complete | Avg Loss: {avg_loss:.4f}")
    
    return world_model


def main():
    parser = argparse.ArgumentParser(description='Train World Model')
    parser.add_argument('--demo', action='store_true', help='Run demo with synthetic data')
    parser.add_argument('--env', type=str, default=None, help='Environment name')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='Batch size')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE, help='Learning rate')
    parser.add_argument('--device', type=str, default=DEVICE, help='Device (cuda/cpu)')
    parser.add_argument('--save-dir', type=str, default='checkpoints', help='Save directory')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Create model
    model = WorldModel(latent_dim=LATENT_DIM, action_dim=ACTION_DIM).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Collect data
    if args.demo or args.env is None:
        obs, actions = collect_random_trajectories('synthetic', num_steps=1000)
    else:
        obs, actions = collect_random_trajectories(args.env, num_steps=10000)
    
    # Create dataloader
    dataset = TensorDataset(
        torch.tensor(obs, dtype=torch.float32),
        torch.tensor(actions, dtype=torch.float32)
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Train
    print("Starting training...")
    model = train(model, dataloader, optimizer, device, epochs=args.epochs)
    
    # Save
    save_path = os.path.join(args.save_dir, 'world_model.pt')
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    
    print("Training complete! ✅")


if __name__ == '__main__':
    main()
