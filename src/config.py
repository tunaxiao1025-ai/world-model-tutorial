"""
Configuration for World Model training.
"""

# Model architecture
LATENT_DIM = 32        # Dimension of latent representation
ACTION_DIM = 4         # Dimension of action space (for MuJoCar/CarRacing)

# Encoder/Decoder
IMAGE_SIZE = 64         # Input image size (64x64)
CHANNELS = 3           # RGB channels

# Dynamics model
HIDDEN_DIM = 128       # Hidden dimension for GRU

# Training
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 100

# Loss weights
BETA = 1.0             # KL loss weight
GAMMA = 0.99           # Dynamics loss weight

# Data
DATASET = 'minatar'    # 'minatar', 'carla', 'memory'
FRAME_STACK = 4         # Number of frames to stack

# MPC Controller
MPC_HORIZON = 10       # Planning horizon
MPC_SAMPLES = 100       # Number of action sequences to sample
ELITE_FRAC = 0.1       # Fraction of elite sequences

# Environment
ENV_NAME = 'Breakout-v0'
MAX_STEPS = 1000       # Max steps per episode

# Hardware
DEVICE = 'cuda'        # 'cuda' or 'cpu'

# Logging
LOG_INTERVAL = 100     # Log every N steps
SAVE_INTERVAL = 1000   # Save every N steps
