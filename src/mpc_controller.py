"""
MPC (Model Predictive Control) Controller for World Models.

MPC plans action sequences using the learned world model,
then executes only the first action.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Callable


class MPCController:
    """
    MPC controller that uses a learned world model to plan actions.
    
    At each timestep:
    1. Generate K random action sequences
    2. Use world model to predict outcomes
    3. Pick best sequence, execute only first action
    4. Repeat (receding horizon)
    """
    
    def __init__(
        self,
        world_model,
        action_space: Tuple[float, float],  # (min, max) for each action dim
        horizon: int = 10,
        num_samples: int = 100,
        elite_frac: float = 0.1,
    ):
        self.world_model = world_model
        self.action_space = action_space
        self.horizon = horizon
        self.num_samples = num_samples
        self.elite_frac = elite_frac
        self.elite_num = max(1, int(num_samples * elite_frac))
        
    def get_action(self, state: torch.Tensor, reward_fn: Callable) -> np.ndarray:
        """
        Get action using MPC.
        
        Args:
            state: Current state (latent representation)
            reward_fn: Function that computes reward given state trajectory
            
        Returns:
            action: Best action to execute (first in sequence)
        """
        state = state.detach()
        
        # Initial population of random action sequences
        action_sequences = self._sample_action_sequences(self.num_samples)
        
        for _ in range(3):  # CEM iterations
            # Evaluate all sequences
            rewards = []
            for actions in action_sequences:
                traj = self._rollout(state, actions)
                r = reward_fn(traj)
                rewards.append(r)
            
            rewards = np.array(rewards)
            
            # Select elite sequences
            elite_idx = np.argsort(rewards)[-self.elite_num:]
            elite_seqs = [action_sequences[i] for i in elite_idx]
            
            # Fit Gaussian to elite sequences and resample
            action_sequences = self._update_and_resample(elite_seqs)
        
        # Return first action of best sequence
        best_seq = action_sequences[np.argmax(rewards)]
        return best_seq[0]
    
    def _sample_action_sequences(self, num: int) -> List[np.ndarray]:
        """Generate random action sequences."""
        sequences = []
        for _ in range(num):
            seq = np.random.uniform(
                self.action_space[0],
                self.action_space[1],
                (self.horizon, 2)  # 2 action dimensions
            )
            sequences.append(seq)
        return sequences
    
    def _rollout(self, state: torch.Tensor, actions: np.ndarray) -> List[torch.Tensor]:
        """
        Simulate trajectory using world model.
        
        Args:
            state: Initial state
            actions: Sequence of actions
            
        Returns:
            trajectory: List of states
        """
        trajectory = [state]
        current_state = state
        
        for action in actions:
            action_tensor = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
            
            # World model prediction: z_{t+1} = f(z_t, a_t)
            next_state = self.world_model(current_state, action_tensor)
            trajectory.append(next_state)
            current_state = next_state
        
        return trajectory
    
    def _update_and_resample(self, elite_seqs: List[np.ndarray]) -> List[np.ndarray]:
        """Fit Gaussian to elite sequences and resample."""
        # Stack elite sequences
        stacked = np.stack([seq for seq in elite_seqs], axis=0)  # (elite_num, horizon, action_dim)
        
        # Compute mean and std
        mean = np.mean(stacked, axis=0)
        std = np.std(stacked, axis=0) + 1e-6  # avoid division by zero
        
        # Resample new population
        new_sequences = []
        for _ in range(self.num_samples):
            noise = np.random.randn(self.horizon, 2)
            seq = mean + std * noise
            # Clip to action space
            seq = np.clip(seq, self.action_space[0], self.action_space[1])
            new_sequences.append(seq)
        
        return new_sequences


class SimpleDynamics(nn.Module):
    """Simple learned dynamics model: z_{t+1} = f(z_t, a_t)"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Predict next state.
        
        Args:
            state: Current state (batch, state_dim)
            action: Action (batch, action_dim)
            
        Returns:
            next_state: Predicted next state (batch, state_dim)
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
            
        x = torch.cat([state, action], dim=-1)
        return self.net(x)


# Demo
if __name__ == '__main__':
    # Simple 2D navigation task
    state_dim = 2  # x, y position
    action_dim = 2  # dx, dy
    
    # Create dynamics model
    dynamics = SimpleDynamics(state_dim, action_dim)
    
    # Create MPC controller
    mpc = MPCController(
        world_model=dynamics,
        action_space=(-1.0, 1.0),
        horizon=5,
        num_samples=50,
    )
    
    # Goal state
    goal = torch.tensor([5.0, 5.0])
    
    # Reward function: negative distance to goal
    def reward_fn(trajectory):
        final_state = trajectory[-1]
        return -torch.sum((final_state - goal) ** 2).item()
    
    # Run a few steps
    state = torch.tensor([0.0, 0.0])
    
    print("Running MPC controller...")
    for step in range(10):
        action = mpc.get_action(state, reward_fn)
        print(f"Step {step}: state={state.numpy()}, action={action}")
        
        # Apply action (in real scenario, use world model)
        state = state + torch.tensor(action) * 0.5
        state = torch.clamp(state, -10, 10)
        
        if torch.sum((state - goal) ** 2) < 0.1:
            print("Goal reached! 🎉")
            break
    
    print("Done! ✅")
